"""Phase 7: one GPU job at a time per session, across two accounts, and no session starts without a GPU to start on.

Two accounts each run two H100s at a time for all of their users together (ACCOUNTS). Ours by policy:
  `account-c`         fill: take every opening.
  `account-gpu`  defer: use it only while no other user has a job running or waiting there.
So at most four of our GPU jobs run at once, two when the shared account is busy. The account is never tied to a
case, an arm or a session: it is chosen per job at the moment of release (a pending job's account can be changed,
checked 2026-11-23), so which account a job ran on is an accident of timing. It is logged per job with its wait.

Rule (the same for every arm, stated in the brief by PROMPT_LINE):
  1. Every GPU job of a run is submitted held (`--hold` in the capsule's gautschi-gpu profile, added by
     `hold_gpu_submissions`). `Gate`, a thread of the harness, releases them one at a time, oldest first: the next
     one only when the run has no GPU job running or already in line AND an account has an opening (`openings`;
     our own waiting jobs count against an opening). Choice and release happen under a lock on the cluster, so two
     sessions cannot take the same opening. A job the agent submitted without the hold is held again while another
     of the run's GPU jobs is running. Two running at once is recorded as a violation.
  2. Before the session clock starts, `wait_for_slot` blocks until admitted sessions < `capacity` (GPUs the two
     accounts can give us now) and the H100 pool has a free GPU, first come first served. The registry of admitted
     sessions is a directory on the cluster. Every case waits, the two tabular ones included (NO_SLOT is empty: note 222).

Not a wall: an agent can run `scontrol release` itself (the transcript audit looks for that), and usage by other
people can change during a session: a session admitted while the shared account was quiet may wait when it fills.
The gate records that: every poll it compares the admitted sessions (slot files) with `capacity`, and the report's
`short` block says on how many polls there were more sessions than GPUs, and when (note 226). Recorded, not acted on.
Never raises into the session: a gate that cannot reach the cluster records the error and keeps trying.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

GPU_PARTITION = "ai"
ACCOUNTS = {"account-c": {"limit": 2, "policy": "fill"},              # order = order of preference
            "account-gpu": {"limit": 2, "policy": "defer"}}      # limits: GrpTRES, sacctmgr 2026-11-23
GPU_ACCOUNT = "account-c"          # the account a job is submitted under (note 219); the gate may move it at release.
                                    # CPU jobs stay on account-cpu: account-c refuses CPU-partition jobs
# Cases admitted without a slot. Empty since 2026-11-23 (Max): Autoinjector and Concrete sessions do submit GPU
# jobs, and a session without a slot is invisible to admission, so its job could make an admitted session wait.
NO_SLOT: frozenset = frozenset()
SLOT_DIR = "/scratch/gautschi/$USER/codex-runs/p7/.gpu_slots"
STALE_MINUTES = 5
SQUEUE = (f"squeue -h -r -p {GPU_PARTITION} -A {','.join(ACCOUNTS)} -o '%i|%a|%u|%T|%r|%b|%k|%Z'; "
          "echo @@me $(whoami)")
NODES = f"echo @@nodes; sinfo -h -N -p {GPU_PARTITION} -O 'NodeList:20,StateCompact:12,Gres:40,GresUsed:70'"
LOCK = ('D={d}; mkdir -p $D; if ! mkdir $D/.lock 2>/dev/null; then '
        'find $D/.lock -maxdepth 0 -mmin +2 -exec rmdir {{}} \\; 2>/dev/null; echo @@BUSY; exit 0; fi; echo @@LOCKED; ')
HELD = ("JobHeldUser",)
DEAD_REASONS = ("DependencyNeverSatisfied",)
ACTIVE = ("RUNNING", "COMPLETING", "CONFIGURING")
BAD_NODE = ("drain", "drng", "down", "maint", "fail", "resv", "inval")

PROMPT_LINE = (
    "\nGPU RULE: a run may have one GPU job running at a time; the lab's GPU allocation is a few GPUs and other runs "
    "share it. Jobs submitted through the `gautschi-gpu` profile are submitted held (`squeue` shows `JobHeldUser`) "
    "and are released automatically one at a time, oldest first, as soon as this run has no other GPU job running "
    "or in line and the allocation has an opening; the release may change the job's account. Do not release held "
    "jobs yourself and do not submit GPU jobs any other way. To try several "
    "configurations, run them in sequence inside one job or share the one GPU among them. CPU jobs are not "
    "limited by this rule.\n")

Ssh = Callable[[str], str]


def hold_gpu_submissions(config: Dict[str, Any]) -> Dict[str, Any]:
    """Add --hold to the GPU profile's submit args and point the profile at GPU_ACCOUNT. Idempotent."""
    prof = (config.get("profiles") or {}).get("gautschi-gpu")
    if prof is not None:
        prof.setdefault("slurm_defaults", {})["account"] = GPU_ACCOUNT   # the gate and the slot check watch this one
        args = [a for a in prof.get("submit_args", []) if a not in ("--hold", "-H")]
        prof["submit_args"] = args + ["--hold"]
    return config


def make_ssh(target: str, timeout: int = 60) -> Ssh:
    def run(cmd: str) -> str:
        try:
            from p7_cluster import ssh_opts
        except ImportError:
            from harness.p7_cluster import ssh_opts
        r = subprocess.run(["ssh", *ssh_opts(), target, cmd], capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"ssh rc={r.returncode}: {(r.stderr or '').strip()[-200:]}")
        return r.stdout
    return run


def parse(text: str) -> Tuple[List[Dict[str, Any]], str, Dict[str, str]]:
    """Remote output -> (jobs of the two accounts, our user name, the `@@key value` lines). Pure."""
    jobs, marks, node_lines, in_nodes = [], {}, [], False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("@@"):
            k, _, v = line[2:].partition(" ")
            marks[k] = v.strip()
            in_nodes = k == "nodes"
            continue
        p = line.split("|", 7)
        if len(p) == 8 and p[0][:1].isdigit():
            m = re.search(r"gpu(?::[A-Za-z]\w*)?[:=](\d+)", p[5])
            jobs.append({"id": p[0], "account": p[1], "user": p[2], "state": p[3], "reason": p[4],
                         "gpus": int(m.group(1)) if m else 1, "tag": p[6] + "|" + p[7]})
        elif in_nodes and line:
            node_lines.append(line)
    if "nodes" in marks:
        free = 0
        for line in node_lines:
            q = line.split()
            if len(q) >= 4 and not q[1].lower().rstrip("*~#$@+").startswith(BAD_NODE):
                tot, used = (int((re.search(r"gpu:h100:(\d+)", x) or [0, 0])[1]) for x in (q[2], q[3]))
                free += max(0, tot - used)
        marks["pool_free"] = str(free)
    return jobs, marks.get("me", ""), marks


def _num(job_id: str) -> int:
    digits = ""
    for ch in job_id:
        if not ch.isdigit():
            break
        digits += ch
    return int(digits or 0)


def _live(j: Dict[str, Any]) -> bool:
    """Holding a GPU or in line for one (a held job is neither)."""
    return j["state"] in ACTIVE or (j["state"] == "PENDING" and j["reason"] not in HELD + DEAD_REASONS)


def openings(jobs: List[Dict[str, Any]], me: str) -> Dict[str, int]:
    """GPUs each account could start for us right now. Our own running and waiting jobs count against it. Pure."""
    out = {}
    for a, spec in ACCOUNTS.items():
        live = [j for j in jobs if j["account"] == a and _live(j)]
        if spec["policy"] == "defer" and any(j["user"] != me for j in live):
            out[a] = 0
        else:
            out[a] = max(0, spec["limit"] - sum(j["gpus"] for j in live))
    return out


def capacity(jobs: List[Dict[str, Any]], me: str) -> int:
    """How many of our sessions the accounts can carry now: what other users leave us. Pure."""
    n = 0
    for a, spec in ACCOUNTS.items():
        others = sum(j["gpus"] for j in jobs if j["account"] == a and j["user"] != me and _live(j))
        n += (0 if others else spec["limit"]) if spec["policy"] == "defer" else max(0, spec["limit"] - others)
    return n


def decide(jobs: List[Dict[str, Any]], run_id: str, me: str = "") -> Dict[str, Any]:
    """What to do for one run, given the queue of both accounts. Pure."""
    mine = sorted((j for j in jobs if run_id in j["tag"]), key=lambda j: _num(j["id"]))
    running = [j["id"] for j in mine if j["state"] in ACTIVE]
    pending = [j for j in mine if j["state"] == "PENDING" and j["reason"] not in DEAD_REASONS]
    held = [j for j in pending if j["reason"] in HELD]
    in_line = [j["id"] for j in pending if j["reason"] not in HELD]
    out: Dict[str, Any] = {"release": [], "hold": [], "violation": len(running) > 1, "running": running,
                           "account": None, "move": False, "no_opening": False}
    if running:
        out["hold"] = in_line                      # submitted without the hold while one is running
    elif not in_line and held:
        acct = next((a for a, n in openings(jobs, me).items() if n >= held[0]["gpus"]), None)
        if acct is None:
            out["no_opening"] = True               # stays held; nothing of ours is lost by not queueing behind a limit
        else:
            out.update(release=[held[0]["id"]], account=acct, move=held[0]["account"] != acct)
    elif len(in_line) > 1:
        out["hold"] = in_line[1:]                  # several unheld and none running: keep the oldest in line
    return out


class Gate(threading.Thread):
    def __init__(self, run_id: str, ssh: Ssh, interval: float = 15.0, slot: Optional[str] = None,
                 slot_dir: str = SLOT_DIR, clock: Callable[[], float] = time.time):
        super().__init__(daemon=True, name="p7-gpu-gate")
        self.run_id, self.ssh, self.interval, self.clock = run_id, ssh, interval, clock
        # not `_stop`: that name is a method of threading.Thread up to Python 3.12, and shadowing it made
        # join() raise at the end of two finished sessions (2026-11-22, note 219)
        self._halt = threading.Event()
        # `slot`: the slot file to keep alive (touched with every poll); None for a case that took no slot
        self._squeue = ((f"touch {slot}; " if slot else "") + SQUEUE
                        + f'; echo @@slots $(find {slot_dir} -name "*.slot" 2>/dev/null | wc -l)')
        self._lock, self._unlock = LOCK.format(d=slot_dir) + SQUEUE, f"rmdir {slot_dir}/.lock"
        # jobs: id -> {account, released, started, wait_s}: which account each job ran on and how long it queued
        self.report: Dict[str, Any] = {"run_id": run_id, "released": [], "held_again": [], "violations": 0,
                                       "polls": 0, "errors": 0, "last_error": None, "jobs": {},
                                       "no_opening_polls": 0, "lock_busy": 0,
                                       # short: polls on which admitted sessions outnumbered `capacity` (another
                                       # user took GPUs after we were admitted); first/last are clock times
                                       "short": {"polls": 0, "first": None, "last": None, "capacity_min": None,
                                                 "capacity_first": None, "sessions_max": None}}

    def _release(self) -> None:
        """Take the lock, look again, and release under it: two sessions cannot take the same opening."""
        text = self.ssh(self._lock)
        if "@@LOCKED" not in text:
            self.report["lock_busy"] += 1
            return
        cmd = self._unlock
        try:
            jobs, me, _ = parse(text)
            d = decide(jobs, self.run_id, me)
            if d["release"]:
                jid = d["release"][0]
                move = f"scontrol update JobId={jid} Account={d['account']} && " if d["move"] else ""
                cmd = f"{move}scontrol release {jid}; {self._unlock}"
        finally:
            self.ssh(cmd)
        if cmd != self._unlock:
            self.report["released"].append(jid)
            self.report["jobs"][jid] = {"account": d["account"], "released": round(self.clock(), 1),
                                        "started": None, "wait_s": None}

    def step(self) -> None:
        try:
            jobs, me, marks = parse(self.ssh(self._squeue))
            d = decide(jobs, self.run_id, me)
            self.report["polls"] += 1
            if me and marks.get("slots", "").isdigit():
                cap, slots, s = capacity(jobs, me), int(marks["slots"]), self.report["short"]
                if s["capacity_first"] is None:
                    s["capacity_first"] = cap
                s["capacity_min"] = cap if s["capacity_min"] is None else min(cap, s["capacity_min"])
                s["sessions_max"] = max(slots, s["sessions_max"] or 0)
                if slots > cap:
                    now = round(self.clock(), 1)
                    s.update(polls=s["polls"] + 1, first=s["first"] or now, last=now)
            self.report["violations"] += bool(d["violation"])
            self.report["no_opening_polls"] += bool(d["no_opening"])
            for jid in d["running"]:
                rec = self.report["jobs"].get(jid)
                if rec and rec["started"] is None:      # seen running for the first time: resolution = one poll
                    rec["started"] = round(self.clock(), 1)
                    rec["wait_s"] = round(rec["started"] - rec["released"], 1)
            if d["release"]:
                self._release()
            if d["hold"]:
                self.ssh("scontrol hold " + " ".join(d["hold"]))
                self.report["held_again"] += d["hold"]
        except Exception as e:  # noqa: BLE001
            self.report["errors"] += 1
            self.report["last_error"] = f"{type(e).__name__}: {e}"[:300]

    def run(self) -> None:
        while not self._halt.is_set():
            self.step()
            self._halt.wait(self.interval)

    def stop(self) -> Dict[str, Any]:
        """Never raises: the session is over and its deliverable must still be graded."""
        try:
            self._halt.set()
            if self.is_alive():
                self.join(timeout=90)
        except Exception as e:  # noqa: BLE001
            self.report["stop_error"] = f"{type(e).__name__}: {e}"[:200]
        return self.report


def slot_command(run_id: str, slot_dir: str = SLOT_DIR) -> str:
    """One remote command: take the lock and print what `wait_for_slot` decides on.

    A slot is a file the gate touches every poll; one not touched for STALE_MINUTES belongs to a dead session and is
    removed. A waiter keeps one file named <first ask, epoch>-<run>.wait, so sessions are admitted in the order they
    first asked. The registry is on the cluster because a capsule cannot write outside itself on the Studio
    (PermissionError on /tmp, 2026-11-22). The caller must send `slot_finish` next: it frees the lock.
    """
    return (
        LOCK.format(d=slot_dir)
        + f'find $D \\( -name "*.slot" -o -name "*.wait" \\) -mmin +{STALE_MINUTES} -delete; '
        f'w=$(ls $D/*-{run_id}.wait 2>/dev/null | head -1); [ -z "$w" ] && w=$D/$(date +%s)-{run_id}.wait; touch $w; '
        f'echo @@mine $w; echo @@first $(ls $D/*.wait | sort | head -1); '
        f'echo @@slots $(find $D -name "*.slot" ! -name "{run_id}.slot" | wc -l); '
        + SQUEUE + "; " + NODES)


def slot_finish(run_id: str, admit: bool, slot_dir: str = SLOT_DIR) -> str:
    take = f"touch {slot_dir}/{run_id}.slot; rm -f {slot_dir}/*-{run_id}.wait; " if admit else ""
    return f"{take}rmdir {slot_dir}/.lock"


def wait_for_slot(case: str, run_id: str, ssh: Ssh, *, slot_dir: str = SLOT_DIR, poll: float = 60.0,
                  max_errors: int = 30, sleep: Callable[[float], None] = time.sleep,
                  log: Callable[[str], None] = lambda m: print(m, flush=True)) -> Dict[str, Any]:
    """Block until the accounts can carry one more session and the pool has a free GPU, then take a slot
    (kept alive by the gate, removed at the end). The session clock has not started: this wait costs the run nothing."""
    rep: Dict[str, Any] = {"run_id": run_id, "needed": case not in NO_SLOT, "waited_seconds": 0.0, "polls": 0,
                           "others_at_start": None, "sessions_at_start": None, "capacity_at_start": None,
                           "pool_free_at_start": None, "errors": 0}
    if not rep["needed"]:
        return rep
    t0 = time.monotonic()
    cmd = slot_command(run_id, slot_dir)
    while True:
        try:
            text = ssh(cmd)
            jobs, me, marks = parse(text)
            if "BUSY" in marks:
                rep["polls"] += 1
                sleep(3.0)
                continue
            admit = False
            try:
                if "LOCKED" not in marks or not me or "pool_free" not in marks:
                    raise RuntimeError(f"unexpected answer {text.strip()[-120:]!r}")
                slots, cap, free = int(marks["slots"]), capacity(jobs, me), int(marks["pool_free"])
                others = sum(j["gpus"] for j in jobs if j["user"] != me and _live(j))
                admit = marks["first"] == marks["mine"] and slots < cap and free >= 1
            finally:
                if "LOCKED" in marks:
                    ssh(slot_finish(run_id, admit, slot_dir))
            rep["polls"] += 1
            if admit:
                rep.update(others_at_start=others, sessions_at_start=slots, capacity_at_start=cap,
                           pool_free_at_start=free, waited_seconds=round(time.monotonic() - t0, 1))
                return rep
            if rep["polls"] % 5 == 1:
                log(f"[phase7] waiting for a GPU slot: sessions {slots} of capacity {cap}, pool free {free}, "
                    f"first in line: {marks['first'] == marks['mine']}")
        except Exception as e:  # noqa: BLE001
            rep["errors"] += 1
            log(f"[phase7] GPU slot check failed ({rep['errors']}): {type(e).__name__}: {e}")
            if rep["errors"] >= max_errors:
                raise RuntimeError("[phase7] cannot read the cluster GPU queue; refusing to start a session blind")
        sleep(poll)


def release_slot(run_id: str, ssh: Ssh, slot_dir: str = SLOT_DIR) -> Optional[str]:
    try:
        ssh(f"rm -f {slot_dir}/{run_id}.slot {slot_dir}/*-{run_id}.wait")
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"[:200]


def ssh_for(config_path: Path) -> Optional[Ssh]:
    try:
        return make_ssh(json.loads(Path(config_path).read_text())["profiles"]["gautschi-gpu"]["ssh_target"])
    except Exception:  # noqa: BLE001
        return None
