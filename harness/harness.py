#!/usr/bin/env python3
"""Agent harness: wraps agent execution with enforced evaluation.

End-to-end pipeline (no agent involvement in evaluation):
    1. Set up isolated workspace (copy simulator, data scripts)
    2. Launch a Claude Code agent via `claude -p` (blocking)
    3. Agent saves predictions.npy and exits
    4. Harness runs evaluation/evaluate.py (cannot be bypassed)
    5. Writes benchmark_summary.json with agent stats + metrics + pass/fail

Usage (CLI, fully automatic):
    python harness/harness.py \\
        --case cases/branin-surrogate \\
        --workspace /tmp/bench-branin-123 \\
        --skill regression

Usage (library):
    from harness.harness import run_benchmark
    summary = run_benchmark(
        case_dir=Path("cases/branin-surrogate"),
        workspace=Path("/tmp/bench-branin-123"),
        skill="regression",
    )
    assert summary["passed"]

Requires `claude` CLI on PATH (Claude Code installed).
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))
from harness.deliverable_contract import contract_prompt_block
from harness.arm_prompts import ARMS, arm_instructions

# Nominal wall-clock bound on evaluate.py (it executes agent-authored model.py,
# which can hang or background work — see run_evaluation). Named so the number
# in the code, the log message, and any analysis of eval timeouts agree.
EVAL_TIMEOUT_SECONDS = 1800


def resolve_session_limit(case_dir: Path, cli_timeout: Optional[int],
                          default_timeout: int = 3600) -> "tuple[int, str]":
    """Effective agent-session limit + provenance.

    Precedence (session-budget design, 2026-08-05):
        --timeout (explicit CLI)  >  budget.yaml session.max_seconds  >  default.
    Returns (seconds, source) with source in {"cli", "budget", "default"} — the
    source is recorded in run_context.json so it is always auditable which input won.
    """
    if cli_timeout is not None:
        return int(cli_timeout), "cli"
    bpath = Path(case_dir) / "budget.yaml"
    if bpath.exists():
        try:
            raw = yaml.safe_load(bpath.read_text()) or {}
            b = raw.get("budget", raw) if isinstance(raw, dict) else {}
            sec = ((b.get("session", {}) or {})).get("max_seconds")
            if sec is not None:
                return int(sec), "budget"
        except Exception:
            pass   # unparseable declaration -> default; the ENFORCED value is still emitted
    return int(default_timeout), "default"


def write_run_context(workspace: Path, session_max_seconds: int, source: str) -> Dict[str, Any]:
    """Emit <workspace>/run_context.json — the ENFORCED session limit, not the declaration.

    Written before every agent launch (and re-written per retry attempt, since each
    attempt gets a fresh full timeout). Preflight and the orchestrators read this file,
    never budget.yaml, so a stale declaration cannot mislead the agent. deadline_utc is
    the checkable field: "do I have time to start a 40-minute training?"
    """
    started = datetime.now(timezone.utc).replace(microsecond=0)
    ctx = {
        "session_max_seconds": int(session_max_seconds),
        "started_at": started.isoformat().replace("+00:00", "Z"),
        "deadline_utc": (started + timedelta(seconds=int(session_max_seconds)))
                        .isoformat().replace("+00:00", "Z"),
        "source": source,
    }
    (Path(workspace) / "run_context.json").write_text(json.dumps(ctx, indent=2))
    return ctx


def _procs_snapshot() -> "Dict[int, tuple[int, int, str, str]]":
    """One `ps` call -> {pid: (ppid, pgid, stat, command)}. Empty dict on failure.

    `stat` (process state, e.g. "S", "R", "Z", "Z+") is included specifically so
    callers can recognize zombies: a zombie still answers `os.kill(pid, 0)`
    successfully (its PID slot is still in the process table, just unreaped by
    its real parent), so a pure kill-probe would call a genuinely-terminated
    process "alive" forever. `ps` is the only cheap way to see process state
    without being that process's own parent.

    `command` (full argv as one string) is only consumed by the phase-5 orphan
    sweep (`_kill_agent_tree` with a workspace marker, `_sweep_stray_processes`);
    the default enforcement path ignores it, so carrying it changes nothing for
    phase-4 behavior.
    """
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,stat=,command="],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return {}
    procs: Dict[int, "tuple[int, int, str, str]"] = {}
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        try:
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        procs[pid] = (ppid, pgid, parts[3], parts[4] if len(parts) > 4 else "")
    return procs


def _ppid_tree(root_pid: int, procs: "Optional[Dict[int, tuple]]" = None) -> "set[int]":
    """Pure transitive ppid-tree descendants of root_pid. No process-group fallback —
    this alone is what's safe to use while the leader (root_pid) is still alive."""
    procs = procs if procs is not None else _procs_snapshot()
    children: "Dict[int, list[int]]" = {}
    for pid, (ppid, _pgid, _stat, _cmd) in procs.items():
        children.setdefault(ppid, []).append(pid)
    result: "set[int]" = set()
    stack = [root_pid]
    while stack:
        p = stack.pop()
        for c in children.get(p, []):
            if c not in result:
                result.add(c)
                stack.append(c)
    return result


def _list_descendants(root_pid: int) -> "list[int]":
    """PIDs of root_pid's transitive children right now, via the pure ppid tree.

    Safe to call at any time (e.g. while polling a still-running leader), because
    it can only ever return processes actually parented (transitively) by
    root_pid — it never widens to "anything sharing a process group", which is
    what a same-group-of-bystanders kill would require. See `_kill_agent_tree`
    for the narrow, separately-gated orphan sweep used at kill time.
    """
    return list(_ppid_tree(root_pid))


def _ancestor_chain(procs: "Dict[int, tuple]") -> "set[int]":
    """Our own ancestor chain (this harness process up to pid 1) — NEVER a kill
    target, even if something in it happens to share our process group (it always
    does: pytest, its parent shell, launchd, ...)."""
    ancestors: "set[int]" = set()
    p = os.getpid()
    seen: "set[int]" = set()
    while p in procs and p not in seen:
        seen.add(p)
        ancestors.add(p)
        p = procs[p][0]
    ancestors.add(p)  # final hop (pid 1, or wherever the chain stopped)
    return ancestors


def _alive(pid: int, proc: Optional[subprocess.Popen], procs: "Dict[int, tuple]") -> bool:
    """True if pid is still alive, per a `_procs_snapshot()` reading. `proc.pid` is
    reaped via `.poll()` instead of trusting the snapshot (we're its real parent;
    `ps` may still show it as a zombie for one tick after it has effectively died,
    and poll() is what actually clears that). Any other pid whose `ps` state starts
    with 'Z' is treated as dead — it has already been signaled/terminated; only its
    real parent still needs to reap it, which is not our job and not our problem."""
    if proc is not None and pid == proc.pid:
        return proc.poll() is None
    entry = procs.get(pid)
    if entry is None:
        return False
    return not entry[2].startswith("Z")


def _kill_agent_tree(proc: subprocess.Popen, term_grace_seconds: int = 10, *,
                     known_descendants: "Optional[set[int]]" = None,
                     pre_launch: "Optional[set[int]]" = None,
                     root_pgid: "Optional[int]" = None,
                     phase5: "Optional[Dict[str, Any]]" = None,
                     stats_out: "Optional[Dict[str, Any]]" = None) -> str:
    """Terminate the agent process AND everything it spawned; NEVER block unbounded;
    NEVER touch a process this harness did not spawn.

    Returns an enforcement label:
      "clean_exit"  — proc was already dead and no descendants were alive to kill
      "killed"      — signals delivered; tree confirmed dead
      "kill_denied" — the sandbox denied the signals (seatbelt `(target self)`);
                      the tree may still be running. The caller records this and
                      proceeds: the run is graded NOW, at the deadline — the
                      lingering process cannot extend its own session.

    Target set, per round, is the union of:
      1. proc.pid itself.
      2. The pure ppid tree of proc.pid RIGHT NOW (catches anything still
         parented to a still-alive leader).
      3. `known_descendants` — pids the caller already positively identified as
         proc.pid's descendants at some earlier point while the leader was
         alive (see `_run_agent_process`'s sliced wait). These stay targets even
         after they're reparented away from proc.pid, BUT only if, in the
         current snapshot, they're still present AND (when `root_pgid` is
         known) still share our process group — a `known_descendants` pid whose
         group no longer matches is treated as pid-reuse (the original process
         died and the OS handed that number to something unrelated) and is
         dropped, never signaled. `_run_agent_process` also prunes this set to
         "currently alive" once per poll slice specifically to keep this
         reuse window as short as one slice.
      4. A NARROW orphan sweep, gated by ALL of: same process group as the
         agent (root_pgid), ppid == 1 (i.e. ACTUALLY reparented — see the
         platform note below), not present in `pre_launch` (existed in our
         group before we even started this agent — so it cannot be something
         the agent spawned), and not in our own ancestor chain. Fail-safe:
         this sweep can only ever MISS an orphan (if none of these signals
         catch it in time) — it is deliberately never allowed to be broad
         enough to hit a bystander. `root_pgid=None` (the default) disables
         it entirely.

    Platform note: `ppid == 1` is the macOS/launchd reparent test. On a Linux
    box with a process subreaper installed (`PR_SET_CHILD_SUBREAPER`),
    orphans reparent to the subreaper, not to pid 1 — the sweep would then
    MISS those orphans. That is the fail-safe direction (a miss, never a
    bystander hit), consistent with this function's overall bias.

    Failure-mode note: `_procs_snapshot()` returns `{}` if `ps` itself fails
    (rare, but possible under resource pressure or an even stricter sandbox).
    Every pid then reads as "not alive" (`_alive` treats "absent from the
    snapshot" as dead), which can make a still-living tree get reported
    "killed"/"clean_exit" instead of "kill_denied". This is the same
    fail-safe bias as everywhere else in this function — the failure mode is
    "we might miss/mislabel," never "we might hit a bystander."

    Signal failures (PermissionError inside the capsule, ProcessLookupError races)
    are per-pid tolerated. Every wait here is bounded: if a signal round sends
    nothing successfully (fully denied), we do NOT burn the full grace waiting
    for an effect that can't happen — we poll briefly (0.1s) and move to the
    next, harder signal (SIGTERM -> SIGKILL), then give up bounded.

    PHASE 5 (default OFF; `phase5=None` reproduces phase-4 behavior exactly).
    The phase-4 corpus showed three escape shapes this per-pid design misses:
    nohup'd children surviving via ps-snapshot races, setsid'd descendants
    dropped by the pgid-reuse guard the moment they left our group, and
    double-fork daemons never observed in any ppid tree. `phase5` is a dict
    {"desc_pgids": {pid: last_seen_pgid}, "pre_launch_all": set[pid],
    "marker": str|None, "agent_pgid": int|None} that widens the target set:
      5a. a `known_descendants` pid whose CURRENT pgid equals the pgid we last
          positively observed it in is kept as a target even after it setsid'd
          out of our group (the guard above only drops it when its group
          changed AGAIN — the actual pid-reuse signature);
      5b. any process whose command string contains `marker` (this run's
          workspace path) and that did not exist pre-launch, is not us, and is
          not in our ancestor chain — catches daemonized trainers launched as
          `nohup python <workspace>/.../train.py`;
      5c. process-GROUP kills (killpg) of the agent's own group
          (`agent_pgid`, real when the caller used start_new_session) and of
          every group we positively observed a descendant leading/joining —
          excluding our own group and any group currently containing an
          ancestor or pre-launch process. Groups created by a descendant's
          setsid can only contain that descendant's own tree, so this cannot
          hit a bystander under those exclusions.
    Residual (documented) gap: a daemon that double-forks within one poll
    slice, setsid's, AND carries no workspace path in its argv is still
    invisible — cwd is not observable via ps. `stats_out`, when given, is
    filled with orphans_killed / orphans_survived / survivor_pids so the
    extract shows exactly what enforcement saw and did.
    """
    known_descendants = set(known_descendants or ())
    pre_launch = set(pre_launch or ())
    desc_pgids: "Dict[int, int]" = dict((phase5 or {}).get("desc_pgids") or {})
    pre_launch_all = set((phase5 or {}).get("pre_launch_all") or ())
    marker = (phase5 or {}).get("marker")
    agent_pgid = (phase5 or {}).get("agent_pgid")

    def compute_targets():
        procs = _procs_snapshot()
        targets = {proc.pid} | _ppid_tree(proc.pid, procs)
        for pid in known_descendants:
            entry = procs.get(pid)
            if entry is None:
                continue  # already gone; nothing to signal
            if root_pgid is not None and entry[1] != root_pgid:
                # pid-reuse guard: no longer in our group -> not ours. Phase 5
                # (5a): unless it sits exactly where we last SAW it go (a
                # setsid'd descendant keeps its new pgid; a reused pid does not).
                if not (phase5 is not None and desc_pgids.get(pid) == entry[1]):
                    continue
            targets.add(pid)
        if root_pgid is not None:
            ancestors = _ancestor_chain(procs)
            for pid, (ppid, pgid, _stat, _cmd) in procs.items():
                if (pgid == root_pgid and ppid == 1
                        and pid not in pre_launch and pid not in ancestors
                        and pid != proc.pid):
                    targets.add(pid)
        if phase5 is not None and marker:
            # 5b: command-line sweep — anything referencing THIS run's fresh
            # workspace path that did not pre-exist the launch is the agent's.
            ancestors = _ancestor_chain(procs)
            for pid, (_ppid, _pgid, _stat, cmd) in procs.items():
                if (marker in cmd and pid not in pre_launch_all
                        and pid not in ancestors and pid != os.getpid()):
                    targets.add(pid)
        return procs, targets

    def _protected_pgids(procs):
        """Groups we must never killpg: our own, and any group that currently
        contains an ancestor or a pre-launch process."""
        protected = {os.getpgrp()}
        keep = _ancestor_chain(procs) | pre_launch_all | pre_launch
        for pid in keep:
            entry = procs.get(pid)
            if entry is not None:
                protected.add(entry[1])
        return protected

    procs, targets = compute_targets()
    already_dead = proc.poll() is not None
    # had_extra must reflect what's actually ALIVE right now, not raw
    # target-set size: `known_descendants` can retain pids of children that
    # already exited naturally mid-session (e.g. a short-lived subprocess the
    # agent spawned and outlived) — counting those would mislabel every clean
    # multi-slice completion as "killed" even though no signal was ever sent.
    had_extra = any(pid != proc.pid and _alive(pid, proc, procs) for pid in targets)
    orphans_seen: "set[int]" = {pid for pid in targets
                                if pid != proc.pid and _alive(pid, proc, procs)}

    for sig, grace in ((signal.SIGTERM, term_grace_seconds), (signal.SIGKILL, 5)):
        live = [pid for pid in targets if _alive(pid, proc, procs)]
        if not live:
            break
        any_sent = False
        for pid in live:
            try:
                os.kill(pid, sig)
                any_sent = True
            except ProcessLookupError:
                pass
            except (PermissionError, OSError):
                pass  # denial recorded implicitly: pid will still show as a survivor below
        if phase5 is not None:
            # 5c: group kills, belt-and-braces over the per-pid signals — they
            # also reach group members a ps-snapshot race hid from us.
            protected = _protected_pgids(procs)
            group_candidates = set(desc_pgids.values())
            if agent_pgid is not None:
                group_candidates.add(agent_pgid)
            for pid in live:
                entry = procs.get(pid)
                if entry is not None:
                    group_candidates.add(entry[1])
            for pgid in group_candidates - protected:
                try:
                    os.killpg(pgid, sig)
                    any_sent = True
                except (ProcessLookupError, PermissionError, OSError):
                    pass
        wait_budget = grace if any_sent else 0.1
        deadline = time.monotonic() + wait_budget
        while True:
            procs = _procs_snapshot()
            if not any(_alive(pid, proc, procs) for pid in targets):
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        # Refresh for the next round: new orphans may have appeared meanwhile.
        procs, targets = compute_targets()
        orphans_seen |= {pid for pid in targets
                         if pid != proc.pid and _alive(pid, proc, procs)}

    survivors = [pid for pid in targets if _alive(pid, proc, procs)]
    if stats_out is not None:
        surviving_orphans = [pid for pid in survivors if pid != proc.pid]
        stats_out["orphans_killed"] = len(orphans_seen - set(survivors))
        stats_out["orphans_survived"] = len(surviving_orphans)
        stats_out["survivor_pids"] = sorted(survivors)
    if survivors:
        return "kill_denied"  # covers both denied-and-alive, and (near-impossible) alive-undenied
    if already_dead and not had_extra:
        return "clean_exit"
    return "killed"


def _run_agent_process(cmd, *, cwd, stdout_fh, stderr_fh, timeout,
                       term_grace_seconds: int = 10,
                       env: "Optional[Dict[str, str]]" = None,
                       phase5_kill: bool = False,
                       workspace_marker: "Optional[str]" = None,
                       stats_out: "Optional[Dict[str, Any]]" = None,
                       ) -> "tuple[Optional[int], bool, str]":
    """Run the agent with a hard, BOUNDED session limit; reap its tree on exit.

    Replaces subprocess.run: never uses the Popen context manager (its __exit__
    calls an unbounded wait — the exact mechanism that turned a denied kill into
    a 6.75h overrun), never uses PIPEs (streams go to files), and tolerates a
    sandbox that refuses to let us kill (returns at the deadline regardless).

    While the leader is alive, the wait is done in bounded slices (<=5s each);
    at the end of each slice we snapshot the leader's pure ppid tree into
    `known_descendants`, so a grandchild that later gets orphaned (its original
    parent inside the tree exits before the leader does) is still recognized as
    "ours" by positive identification, not by broad process-group guessing.
    Each slice ALSO prunes `known_descendants` down to whatever is still alive
    in that slice's snapshot before adding the fresh tree — a pid that died
    since we last saw it is dropped immediately rather than retained forever.
    This matters because pids get reused on a shared box: an unpruned,
    long-retained pid could eventually get reassigned to an unrelated
    process, and blindly signaling it at the deadline would hit that
    bystander (the same failure class C1 fixed, made merely probabilistic
    instead of certain). Pruning shrinks that reuse window to a single slice
    (<=5s), and `_kill_agent_tree` independently re-checks pgid membership on
    every `known_descendants` pid at kill time as a second guard.
    `pre_launch` — everything already sharing our process group BEFORE this
    agent's Popen call — is snapshotted first specifically so the kill-time
    orphan sweep in `_kill_agent_tree` can never mistake a pre-existing,
    unrelated same-group process for something this agent spawned.

    PHASE 5 (`phase5_kill=True`, default OFF): launches the agent as the leader
    of its OWN process group (start_new_session=True) and arms
    `_kill_agent_tree`'s widened phase-5 target set — killpg of the agent's
    group and of every group a descendant was observed in, retention of
    setsid'd descendants, and a command-line sweep on `workspace_marker`. This
    is only real under a capsule profile that permits signaling beyond our own
    pgroup (`(allow signal (target same-sandbox))` — see the phase-5 branch
    note); under the phase-4 `(target self)/(target pgrp)` profile it degrades
    to enforcement="kill_denied", recorded, graded at the deadline regardless —
    which is exactly why this is flag-gated rather than default. `stats_out`
    receives the orphan counts. The default path is bit-identical to phase 4:
    no new session, no marker sweep, no extra fields.

    Returns (returncode_or_None, timed_out, enforcement).
    """
    my_pgid = os.getpgrp()
    procs0 = _procs_snapshot()
    pre_launch = {pid for pid, (_ppid, pgid, _stat, _cmd) in procs0.items()
                 if pgid == my_pgid}
    pre_launch_all = set(procs0) if phase5_kill else set()

    proc = subprocess.Popen(cmd, cwd=cwd, stdout=stdout_fh, stderr=stderr_fh, text=True,
                            env=env, start_new_session=phase5_kill)

    # pid -> pgid where we last positively observed it (a live descendant of the
    # leader). The default path only ever consumes the KEYS (the phase-4 set
    # semantics); the pgid values feed phase 5's setsid retention + group kills.
    known_descendants: "Dict[int, int]" = {}
    timed_out = False
    deadline = time.monotonic() + timeout
    _SLICE = 5.0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = proc.poll() is None
            break
        try:
            proc.wait(timeout=min(_SLICE, remaining))
            break  # exited within this slice
        except subprocess.TimeoutExpired:
            procs = _procs_snapshot()
            # Prune first (drop anything that died since our last snapshot),
            # THEN add whatever the leader's tree looks like right now.
            known_descendants = {pid: pgid for pid, pgid in known_descendants.items()
                                 if pid in procs and not procs[pid][2].startswith("Z")}
            for pid in _ppid_tree(proc.pid, procs):
                entry = procs.get(pid)
                if entry is not None:
                    known_descendants[pid] = entry[1]
            continue

    phase5_ctx = None
    if phase5_kill:
        phase5_ctx = {
            "desc_pgids": dict(known_descendants),
            "pre_launch_all": pre_launch_all,
            "marker": workspace_marker,
            "agent_pgid": proc.pid,   # leader of its own fresh group
        }
    enforcement = _kill_agent_tree(proc, term_grace_seconds,
                                   known_descendants=set(known_descendants),
                                   pre_launch=pre_launch,
                                   root_pgid=(proc.pid if phase5_kill else my_pgid),
                                   phase5=phase5_ctx, stats_out=stats_out)
    if not timed_out and enforcement == "kill_denied":
        # The agent itself exited cleanly; what we couldn't touch is a
        # lingering descendant, not the agent's own session overrunning.
        enforcement = "orphans_denied"
    return (None if timed_out else proc.returncode), timed_out, enforcement


def _sweep_stray_processes(marker: str, term_grace_seconds: int = 5) -> Dict[str, Any]:
    """Phase-5 pre-evaluation gate: find-and-kill anything still referencing
    this run's workspace path, and report what happened.

    Called AFTER `_kill_agent_tree` has already run — this is the independent
    settle-then-verify pass: re-scan by command-line marker, escalate
    SIGTERM -> SIGKILL with bounded waits, re-scan again. Anything that still
    survives (sandbox denial) is RECORDED so grading contamination is visible
    in benchmark_summary — evaluation proceeds regardless, at the deadline,
    exactly like the kill_denied semantics. Exclusions mirror the phase-5
    marker sweep: never ourselves, never our own ancestor chain (the harness
    and the iar wrapper both carry the workspace path in their argv). The
    marker is this run's freshly-created workspace path, so nothing unrelated
    can match it. Only ever called with the phase-5 flag on.
    """
    result: Dict[str, Any] = {"marker": marker, "found": [], "killed": [],
                              "survived": []}

    def candidates(procs):
        ancestors = _ancestor_chain(procs)
        return {pid for pid, (_ppid, _pgid, stat, cmd) in procs.items()
                if marker in cmd and pid not in ancestors
                and pid != os.getpid() and not stat.startswith("Z")}

    found = candidates(_procs_snapshot())
    result["found"] = sorted(found)
    if not found:
        return result
    remaining = found
    for sig, grace in ((signal.SIGTERM, term_grace_seconds), (signal.SIGKILL, 5)):
        any_sent = False
        for pid in remaining:
            try:
                os.kill(pid, sig)
                any_sent = True
            except (ProcessLookupError, PermissionError, OSError):
                pass
        deadline = time.monotonic() + (grace if any_sent else 0.1)
        while True:
            remaining = candidates(_procs_snapshot()) & found
            if not remaining or time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        if not remaining:
            break
    result["survived"] = sorted(remaining)
    result["killed"] = sorted(found - remaining)
    return result


# Agent-facing sandbox facts, written as <workspace>/environment_notes.md when
# the phase-5 env flag is on. ENVIRONMENT, NOT TREATMENT: it is emitted
# identically for every arm (bare/skills/full), like run_context.json and the
# workspace itself, and states only facts about the capsule — no task advice.
# Every claim below was root-caused and reproduced under a capsule-like
# seatbelt profile (see notes/180-phase5-harness-and-pilots.md).
ENVIRONMENT_NOTES = """\
# Environment notes (sandbox facts)

Facts about this run's execution environment. They are identical for every run;
nothing here is guidance about the task itself.

- This session runs inside a macOS seatbelt sandbox (`sandbox-exec`). The
  filesystem is read-mostly: your workspace and `$TMPDIR` are writable; `/tmp`
  and most system paths are not.
- Process OBSERVATION tools do not work: `ps` and `top` are setuid binaries and
  the sandbox refuses to exec setuid programs ("operation not permitted" at
  exec, regardless of arguments). There is no way to list running processes.
- Process SIGNALING is restricted: `kill` can fail with "operation not
  permitted" for any process outside the current command's own process group.
  Each shell command runs in its own process group, so a process started by an
  earlier command generally cannot be signaled by a later one; do not rely on
  being able to kill across commands. `timeout` may be unavailable or unable
  to kill its child for the same reason.
- Backgrounding with `&` may print "nice(5) failed: operation not permitted":
  zsh renices background jobs by default (BGNICE) and setpriority is denied.
  The job still starts; the message is harmless noise.
- zsh heredocs (`<<EOF`) create a temp file under `$TMPPREFIX` (NOT `$TMPDIR`).
  TMPPREFIX is set to a writable path in this environment, so heredocs work; a
  subprocess that scrubs its environment loses that and heredocs then fail
  with "can't create temp file for here document".
- POSIX named semaphores are denied, so `multiprocessing.Pool` (and anything
  else that calls `sem_open`) fails with PermissionError. Use serial code,
  threads, or explicit `subprocess` workers instead of fork-based pools.
- Raw `ssh`/`scp` resolve `~` through the passwd database (the machine's real
  home directory), whose `~/.ssh/known_hosts` this sandbox cannot read — host
  key verification then fails. Pass
  `-o UserKnownHostsFile=$HOME/.ssh/known_hosts` explicitly; the cluster-slurm
  skill's transport already does this for you.
- Net effect: a background process you spawn cannot later be observed or
  signaled from another shell command. If you run long work in the background,
  have the SAME command that starts it record what you will need (pid file,
  log file, exit-status file) and monitor by reading those files (e.g. tail
  the log), or use the Bash tool's run_in_background and read its output.
"""


def study_run_id(workspace: Path) -> str:
    """`<experiment>-<run>` from a capsule path .../experiments/<exp>/capsules/<run>/workspace/bench.
    Outside a capsule: `local-<pid>`. Always matches [A-Za-z0-9][A-Za-z0-9_-]{0,63}."""
    import re as _re
    parts = Path(workspace).resolve().parts
    if "experiments" in parts and "capsules" in parts:
        i, j = parts.index("experiments"), parts.index("capsules")
        if j == i + 2 and j + 1 < len(parts):
            rid = _re.sub(r"[^A-Za-z0-9_-]", "-", f"{parts[i + 1]}-{parts[j + 1]}").lstrip("-_")
            if rid:
                return rid[-64:].lstrip("-_")
    return f"local-{os.getpid()}"


def _phase5_agent_env(workspace: Path) -> "Optional[Dict[str, str]]":
    """Agent-process environment for the phase-5 env flag: the TMPPREFIX fix.

    zsh creates heredoc temp files under $TMPPREFIX (default /tmp/zsh) — a
    DIFFERENT knob than $TMPDIR, which iar already redirects into the capsule.
    The capsule seatbelt profile denies writes to /tmp, so every heredoc fails
    with "can't create temp file for here document" (152/180 phase-4 runs, 566
    occurrences — root-caused and reproduced under sandbox-exec, see
    harness/tests/test_harness_phase5_env.py). Point TMPPREFIX at the capsule
    TMPDIR (workspace as fallback). Returns None — inherit unchanged — when
    TMPPREFIX is already set: an explicit override is respected.
    """
    if "TMPPREFIX" in os.environ:
        return None
    env = os.environ.copy()
    tmp_base = env.get("TMPDIR") or str(workspace)
    env["TMPPREFIX"] = str(Path(tmp_base) / "zsh")
    return env


# Phase-6 "wait" fix: capsule agents could not run anything longer than the
# Claude Code Bash default (120 s, max 600 s) inline, so 49/144 cheap-stratum
# runs waited by sleep-polling (autoinjector agents spent 50–78 min of a 60-min
# session inside `sleep N`). Raise the per-call ceiling so training can run
# synchronously; tell agents about it and about iar-bg in the env notes.
PHASE6_WAIT_ENV = {"BASH_DEFAULT_TIMEOUT_MS": "300000", "BASH_MAX_TIMEOUT_MS": "1800000"}
PHASE6_WAIT_NOTES = """\
- Long-running commands: in this capsule the Bash tool's per-call timeout is
  5 minutes by default and can be raised to 30 minutes by passing `timeout`
  explicitly, so a training run of that length can simply be run in the
  foreground. For anything longer, `iar-bg <command>` (on PATH) starts it
  detached and prints its pid and log path (under `$IAR_OUTPUT/bg-*.log`);
  read that log to check progress instead of sleeping in the foreground.
"""


def _phase6_wait_env(base: "Optional[Dict[str, str]]") -> "Dict[str, str]":
    """Layer the raised Bash timeouts onto the agent env (explicit values already
    in the environment are respected)."""
    env = dict(base) if base is not None else os.environ.copy()
    for k, v in PHASE6_WAIT_ENV.items():
        env.setdefault(k, v)
    return env


def write_environment_notes(workspace: Path, phase6_wait: bool = False) -> Path:
    """Emit <workspace>/environment_notes.md (phase-5 env flag only).

    Placed alongside run_context.json — the same environment-not-treatment
    precedent: present for every arm, discoverable by any agent, and pointed at
    by one arm-neutral prompt line (see run_benchmark).
    """
    path = Path(workspace) / "environment_notes.md"
    path.write_text(ENVIRONMENT_NOTES + (PHASE6_WAIT_NOTES if phase6_wait else ""))
    return path


def setup_workspace(case_dir: Path, workspace: Path) -> None:
    """Set up isolated workspace for agent.

    Copies simulator and data generation scripts from case to workspace.

    Args:
        case_dir: Path to case directory (e.g., cases/branin-surrogate)
        workspace: Path to isolated workspace (e.g., /tmp/bench-branin-123)
    """
    workspace.mkdir(parents=True, exist_ok=True)

    # Copy workspace files if they exist
    case_workspace = case_dir / "workspace"
    if case_workspace.exists():
        target = workspace / "workspace"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(case_workspace, target)

    # Copy data generation scripts if they exist
    for script in ["sample_data.py", "gen_data.py", "generate_data.py"]:
        src = case_dir / script
        if src.exists():
            shutil.copy(src, workspace / script)

    # Copy finalize_results.py if it exists (for old-style evaluation)
    finalize = case_dir / "finalize_results.py"
    if finalize.exists():
        shutil.copy(finalize, workspace / "finalize_results.py")

    print(f"✓ Workspace set up at {workspace}")


def load_prompt(case_dir: Path) -> str:
    """Load agent prompt (PROMPT.md) from case directory."""
    prompt_file = case_dir / "PROMPT.md"
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt not found: {prompt_file}")
    return prompt_file.read_text()


def run_evaluation(workspace: Path, case_dir: Path,
                  config_file: str = "expected.yaml",
                  python_bin: Optional[str] = None,
                  unbuffered: bool = False) -> Dict[str, Any]:
    """Run evaluation/evaluate.py on agent's predictions.

    This is the enforcement point: agent cannot bypass this.

    Args:
        workspace: Agent workspace
        case_dir: Case directory (for config)
        config_file: Config filename (default: expected.yaml)
        python_bin: Interpreter to run evaluate.py with (default: this one).
            Lets replay tools evaluate under a rebuilt/pinned environment.
        unbuffered: Run evaluate.py with `python -u` (phase-5 hardening).
            Phase 4's starved-evaluator hangs left ZERO bytes in
            evaluation.stdout.log because the crash/kill outran block
            buffering; -u makes a hang leave partial output for diagnosis.
            Default off so a phase-4 rerun launches the evaluator with a
            byte-identical command line.

    Returns:
        Parsed results.json as dictionary

    Raises:
        subprocess.CalledProcessError if evaluation fails
    """
    # Find project root (where evaluation/ directory lives)
    project_root = Path(__file__).parent.parent

    config_path = case_dir / config_file

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    # Call evaluate.py
    cmd = [
        python_bin or sys.executable,
        *(["-u"] if unbuffered else []),
        str(project_root / "evaluation" / "evaluate.py"),
        "--workspace", str(workspace),
        "--config", str(config_path),
    ]

    print(f"\n{'='*60}")
    print("RUNNING ENFORCED EVALUATION")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")

    # Delete any stale results.json so a crashed evaluator cannot masquerade
    # as success by leaving the previous run's results in place.
    results_file = workspace / "results.json"
    if results_file.exists():
        results_file.unlink()

    # Guarantee the EVALUATOR's own runtime deps before running it. The agent normally
    # installs numpy/jax during its run, but if it died early (e.g. a transient API/stream
    # drop before it got that far) evaluate.py would crash on `import numpy` and write NO
    # results row at all. Install them here (best-effort, no-op if already present) so a
    # dead-early run still produces a recorded (failed) row instead of a harness crash.
    _eval_deps = "uv pip install -q numpy jax pyyaml >/dev/null 2>&1 || pip install -q numpy jax pyyaml >/dev/null 2>&1 || true"
    try:
        subprocess.run(_eval_deps, shell=True, timeout=600)
    except Exception:  # noqa: BLE001 — if this fails, evaluate.py's own import error surfaces as a failed row
        pass

    # No PIPEs, and a nominal bound: evaluate.py executes agent-authored
    # model.py, which could itself background a process (same failure class
    # as the agent launch — see harness/tests/test_harness_process_group.py).
    # stdout/stderr go to files, and the call carries timeout=EVAL_TIMEOUT_SECONDS.
    # HONEST LIMIT of this fix (unlike launch_claude_cli's _run_agent_process,
    # this still calls plain subprocess.run): under a `(target self)`-ONLY
    # sandbox profile, subprocess.run's own TimeoutExpired -> process.kill()
    # -> PermissionError path still triggers Popen.__exit__'s UNBOUNDED
    # wait() *inside* subprocess.run, before our except clause below ever
    # gets control — the exact mechanism this whole task exists to fix is
    # NOT closed here. What this fix DOES close is the PIPE-inheritance
    # gating class (Addendum B) and gives evaluate.py an explicit nominal
    # budget/label. We accept the residual gap because the DEPLOYED iar
    # capsule profile permits `(allow signal (target pgrp))` — under that
    # profile process.kill() on evaluate.py (our own child, same pgrp)
    # succeeds and this bound is real. Full protection under a stricter
    # self-only profile would require reusing `_run_agent_process`'s bounded
    # Popen-loop pattern here too; not done in this pass. Either way, no
    # results.json means a recorded failed row, not a crash.
    eval_stdout_path = workspace / "evaluation.stdout.log"
    eval_stderr_path = workspace / "evaluation.stderr.log"
    returncode = None
    try:
        with open(eval_stdout_path, "w") as out_fh, open(eval_stderr_path, "w") as err_fh:
            result = subprocess.run(cmd, stdout=out_fh, stderr=err_fh, text=True,
                                    check=False, timeout=EVAL_TIMEOUT_SECONDS)
        returncode = result.returncode
    except subprocess.TimeoutExpired:
        print(f"\n✗ evaluate.py did not exit within {EVAL_TIMEOUT_SECONDS}s; treating "
              f"as evaluator failure.", file=sys.stderr)
    except (PermissionError, OSError) as e:
        print(f"\n✗ evaluate.py launch/cleanup failed ({type(e).__name__}); "
              f"treating as evaluator failure.", file=sys.stderr)

    if eval_stdout_path.exists():
        print(eval_stdout_path.read_text())
    if eval_stderr_path.exists() and eval_stderr_path.stat().st_size:
        print("--- evaluator stderr (last 50 lines) ---", file=sys.stderr)
        for line in eval_stderr_path.read_text().splitlines()[-50:]:
            print(line, file=sys.stderr)

    # evaluate.py exits 1 on `passed=False` — that's a legitimate case failure,
    # not an evaluator crash. Discriminate by results.json: if it exists, the
    # evaluator ran to completion and the exit code just reflects the gate.
    if not results_file.exists():
        raise RuntimeError(
            f"evaluate.py exited with code {returncode} and produced no "
            f"results.json at {results_file}. See stderr above."
        )

    with open(results_file) as f:
        results = json.load(f)

    print(f"{'='*60}\n")

    return results


def launch_claude_cli(
    case_dir: Path,
    workspace: Path,
    prompt_text: str,
    model: str = "sonnet",
    permission_mode: str = "bypassPermissions",
    timeout: int = 3600,
    log_file: Optional[Path] = None,
    phase5_kill: bool = False,
    phase5_env: bool = False,
    phase6_wait: bool = False,
    phase7: bool = False,
) -> Dict[str, Any]:
    """Launch a Claude Code agent session via the `claude` CLI.

    Uses `claude -p` (non-interactive print mode) to run an agent that:
    - Has tool access scoped to the workspace and project root
    - Operates autonomously (no human approval prompts)
    - Returns when the agent completes the task

    Args:
        case_dir: Path to case directory (needed for skills and references)
        workspace: Isolated workspace where agent works
        prompt_text: Full prompt text for the agent
        model: Claude model alias or full name (default: "sonnet")
        permission_mode: Permission mode for the session (default: "bypassPermissions")
        timeout: Wall-clock timeout in seconds
        log_file: Optional file to capture the agent's full stream-json transcript
        phase5_kill: Phase-5 enforcement (default OFF): agent leads its own
            process group, widened kill-time sweep (setsid retention, killpg,
            workspace-marker match), orphan counts recorded under
            "enforcement_stats". See _run_agent_process.
        phase5_env: Phase-5 environment fix (default OFF): export TMPPREFIX
            into the agent's environment pointing at writable space, so zsh
            heredocs work under the capsule seatbelt profile (zsh ignores
            TMPDIR for heredoc temp files; its TMPPREFIX defaults to /tmp/zsh,
            which the profile denies — 152/180 phase-4 runs hit this).

    Returns:
        Dictionary with:
            - returncode: Process exit code (None if timed out)
            - duration_sec: Wall-clock duration
            - cost_usd: Total cost reported by claude (if available)
            - num_turns: Number of conversation turns (if available)
            - stdout_path: Path to captured stdout log
            - stderr_path: Path to captured stderr log
            - enforcement: how the agent's process tree ended — one of
              "clean_exit", "killed", "kill_denied", "orphans_denied",
              "launch_failed". A HARD session limit is enforced regardless
              of this value: the run is graded at the deadline either way
              (see _run_agent_process).

    Raises:
        RuntimeError: If `claude` CLI is not found
    """
    # Verify claude CLI is available
    # Version preflight: tolerant of a briefly loaded box (2026-08-14: a 5s single
    # try timed out right after a 5h rep and aborted the launch — recorded as a
    # false bare-arm failure; and the retry fix correctly no longer treats
    # "timed out" as transient, so nothing re-ran it). 30s x 2 attempts.
    for _attempt in (1, 2):
        try:
            check = subprocess.run(["claude", "--version"],
                                   capture_output=True, timeout=30)
            if check.returncode != 0:
                raise RuntimeError("`claude` CLI returned non-zero on --version")
            break
        except subprocess.TimeoutExpired:
            if _attempt == 2:
                raise RuntimeError("`claude` CLI unresponsive on --version (2x30s)")
        except FileNotFoundError:
            raise RuntimeError(
                "`claude` CLI not found on PATH. Install Claude Code, then retry."
            )

    project_root = Path(__file__).parent.parent.resolve()
    workspace = workspace.resolve()
    case_dir = case_dir.resolve()

    # Phase 7: one model, one effort, one Claude Code version (harness/p7_pins.json). Refuse to
    # start a session that would differ; PinMismatch is a RuntimeError, not a transient error.
    p7_flags: list = []
    if phase7:
        import p7_pins
        p7_pins.preflight(model)
        p7_flags = p7_pins.agent_flags()

    # Build claude command. Use --print for non-interactive mode.
    # stream-json output lets us extract final cost/turns from the "result" message.
    # --dangerously-skip-permissions: the workspace is isolated and we want full autonomy.
    cmd = [
        "claude",
        "-p",
        "--model", model,
        *p7_flags,
        "--dangerously-skip-permissions",
        "--add-dir", str(workspace),
        "--add-dir", str(project_root),
        "--output-format", "stream-json",
        "--verbose",
        prompt_text,
    ]

    print(f"\n{'='*60}")
    print("LAUNCHING CLAUDE CLI AGENT")
    print(f"{'='*60}")
    print(f"Model: {model}")
    print(f"Permission mode: {permission_mode}")
    print(f"Workspace: {workspace}")
    print(f"Timeout: {timeout}s")
    if log_file:
        print(f"Log file: {log_file}")
    print(f"{'='*60}\n")

    start_time = time.time()

    # stdout -> log_file if given, else workspace/agent.stdout.log; stderr always
    # goes to its own file next to it. No PIPEs anywhere: a PIPE the agent's
    # grandchildren can inherit is exactly what gates an unbounded reap.
    stdout_path = log_file if log_file else (workspace / "agent.stdout.log")
    stderr_path = (log_file.parent if log_file else workspace) / "agent.stderr.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)

    # Phase-5 env: point zsh's heredoc temp prefix (TMPPREFIX — a different knob
    # than TMPDIR, which iar already redirects) at writable space.
    agent_env = _phase5_agent_env(workspace) if phase5_env else None
    if phase6_wait:
        agent_env = _phase6_wait_env(agent_env)
    if phase7:
        agent_env = p7_pins.agent_env(agent_env)

    enforcement_stats: Optional[Dict[str, Any]] = {} if phase5_kill else None

    # Run from the workspace as cwd so the agent's relative paths work naturally
    try:
        with open(stdout_path, "w") as stdout_fh, open(stderr_path, "w") as stderr_fh:
            returncode, timed_out, enforcement = _run_agent_process(
                cmd,
                cwd=str(workspace),
                stdout_fh=stdout_fh,
                stderr_fh=stderr_fh,
                timeout=timeout,
                env=agent_env,
                phase5_kill=phase5_kill,
                workspace_marker=str(workspace) if phase5_kill else None,
                stats_out=enforcement_stats,
            )
        stdout_text = stdout_path.read_text() if stdout_path.exists() else ""
    except (PermissionError, OSError) as e:
        # Defense in depth: even launching the Popen (or opening the log files)
        # can hit a sandbox-denied syscall. Do NOT crash the run — the agent's
        # deliverable (if any) is on disk regardless of how launch went, and the
        # harness MUST still evaluate + record it.
        duration = time.time() - start_time
        print(f"\n✗ Agent launch failed after {duration:.1f}s "
              f"({type(e).__name__}); evaluating on-disk deliverables.", file=sys.stderr)
        stdout_text = stdout_path.read_text() if stdout_path.exists() else ""
        result = {
            "returncode": None,
            "timed_out": True,
            "duration_sec": duration,
            "cost_usd": None,
            "num_turns": None,
            "final_text": None,
            "api_error": None,
            "stdout_path": str(stdout_path),
            "stderr_path": str(stderr_path),
            "enforcement": "launch_failed",
        }
        if enforcement_stats is not None:
            result["enforcement_stats"] = enforcement_stats
        return result

    duration = time.time() - start_time

    if timed_out:
        # Agent exceeded the wall clock. `enforcement` records whether we
        # actually reaped its process tree ("killed") or the sandbox denied
        # our signals ("kill_denied") — in which case the process may still
        # be running, but the run is graded NOW, at the deadline: a lingering
        # process cannot extend its own session.
        print(f"\n✗ Agent did not exit within {timeout}s (enforcement={enforcement}); "
              f"evaluating on-disk deliverables.", file=sys.stderr)
        result = {
            "returncode": None,
            "timed_out": True,
            "duration_sec": duration,
            "cost_usd": None,
            "num_turns": None,
            "final_text": None,
            "stdout_path": str(stdout_path),
            "enforcement": enforcement,
            "stderr_path": str(stderr_path),
        }
        if enforcement_stats is not None:
            result["enforcement_stats"] = enforcement_stats
        return result

    # Parse stream-json output to extract final stats from the "result" message
    cost_usd = None
    num_turns = None
    final_text = None
    api_error = None
    try:
        for line in stdout_text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            obj = json.loads(line)
            if obj.get("type") == "result":
                cost_usd = obj.get("total_cost_usd") or obj.get("cost_usd")
                num_turns = obj.get("num_turns")
                final_text = obj.get("result")
                # Capture a transient API/stream failure so run_benchmark can retry it.
                if obj.get("is_error"):
                    api_error = obj.get("result") or obj.get("error") or "unknown API error"
    except (json.JSONDecodeError, Exception):
        pass

    print(f"\n{'='*60}")
    print(f"AGENT COMPLETED in {duration:.1f}s (exit={returncode}, enforcement={enforcement})")
    if cost_usd is not None:
        print(f"Cost: ${cost_usd:.4f}")
    if num_turns is not None:
        print(f"Turns: {num_turns}")
    print(f"{'='*60}\n")

    if stderr_path.exists() and stderr_path.stat().st_size:
        # Surface stderr — but keep the bulk of the stream-json transcript out of stdout.
        print("--- agent stderr (last 50 lines) ---", file=sys.stderr)
        for line in stderr_path.read_text().splitlines()[-50:]:
            print(line, file=sys.stderr)

    result = {
        "returncode": returncode,
        "duration_sec": duration,
        "cost_usd": cost_usd,
        "num_turns": num_turns,
        "final_text": final_text,
        "api_error": api_error,
        "stdout_path": str(stdout_path),
        "enforcement": enforcement,
        "stderr_path": str(stderr_path),
    }
    if enforcement_stats is not None:
        result["enforcement_stats"] = enforcement_stats
    return result


def run_benchmark(
    case_dir: Path,
    workspace: Path,
    skill: Optional[str] = None,
    agent_name: str = "Agent",
    model: str = "sonnet",
    timeout: Optional[int] = None,
    arm: Optional[str] = None,
    sim_budget: Optional[int] = None,
    phase5_kill: bool = False,
    phase5_env: bool = False,
    phase6_wait: bool = False,
    phase5_contract: bool = False,
    phase6_contract: bool = False,
    phase7: bool = False,
) -> Dict[str, Any]:
    """End-to-end benchmark: setup → launch agent → run evaluation.

    This is the full enforcement pipeline. The agent never touches the
    evaluator — this function automatically runs evaluate.py after the
    agent completes and the predictions.npy is saved.

    Args:
        case_dir: Path to case directory
        workspace: Path to isolated workspace
        skill: Skill hint to put in the prompt (e.g. "regression")
        agent_name: Display name for logging
        model: Claude model
        timeout: Agent wall-clock timeout in seconds. `None` (default) means
            resolve the effective limit via `resolve_session_limit`: the case's
            budget.yaml `session.max_seconds`, else 3600. An int is CLI-explicit
            and always wins (recorded as source="cli"). Either way the resolved
            value + provenance is written to `<workspace>/run_context.json`
            before the agent launches (and re-written on each retry attempt).
        arm: Tiering-study arm ("bare"|"skills"|"full"). When set, the arm's
            method-policy block (harness/arm_prompts.py) is injected instead of the
            skill hint — this is how the study expresses its treatment. Overrides
            `skill`.
        phase5_kill / phase5_env / phase5_contract: Phase-5 harness fixes, ALL
            default OFF — with none set, prompt text, launch mechanics, and
            benchmark_summary.json are bit-identical to phase 4. See
            notes/180-phase5-harness-and-pilots.md.
            kill: own-process-group launch + widened orphan reaping + pre-eval
                sweep + unbuffered evaluator.
            env: environment_notes.md + one arm-neutral prompt pointer line +
                TMPPREFIX heredoc fix.
            contract: non-destructive reproduce.py wording (cold replay runs it
                in a fresh copy; agents told not to validate in place).

    Returns:
        Dictionary with:
            - agent: stats from launch_claude_cli
            - evaluation: results from run_evaluation
            - passed: overall pass/fail
            - case, workspace, agent_name, skill

    Side effects:
        - Sets up workspace
        - Writes agent transcript to workspace/agent.log.jsonl
        - Writes results.json from evaluation
        - Writes benchmark_summary.json with end-to-end stats
    """
    # Setup workspace
    setup_workspace(case_dir, workspace)

    # Resolve the ENFORCED session limit (cli > budget.yaml > default) and emit
    # run_context.json BEFORE the agent ever launches — it is environment, not a
    # report. Re-stamped per retry attempt below (fresh deadline each attempt).
    timeout, timeout_source = resolve_session_limit(case_dir, timeout)
    run_context = write_run_context(workspace, timeout, timeout_source)

    # Phase-5 env: sandbox facts, emitted for EVERY arm (environment, not
    # treatment — the run_context.json precedent). Default off.
    env_notes_path = write_environment_notes(workspace, phase6_wait=phase6_wait) if phase5_env else None

    # Load prompt + add workspace context
    prompt = load_prompt(case_dir)
    project_root = Path(__file__).parent.parent.resolve()
    cluster_skill_path = project_root / "skills" / "cluster-slurm" / "SKILL.md"
    cluster_aux_line = ""
    if cluster_skill_path.exists():
        cluster_aux_line = (
            f"\nAuxiliary skill (always available): cluster-slurm. "
            f"Read {cluster_skill_path} when local CPU is insufficient — "
            f"use it to dispatch data generation or model training to a SLURM cluster."
        )

    # Arm (tiering study) takes precedence over a bare skill hint: it IS the
    # treatment, and its text (single-sourced in harness/arm_prompts.py) decides
    # whether/how skills are used. Falls back to the legacy skill-hint behavior.
    if arm:
        skill_line = arm_instructions(arm, project_root, cluster_aux_line)
    elif skill:
        skill_line = (
            f"Skill to use: {skill}. Read the skill at "
            f"{project_root / 'skills' / skill / 'SKILL.md'} and follow its instructions."
            f"{cluster_aux_line}"
        )
    else:
        skill_line = (
            "Choose an appropriate skill from "
            f"{project_root / 'skills'}/ (each subdirectory contains a SKILL.md)."
            f"{cluster_aux_line}"
        )

    # Threshold is a FLOOR, not a target: the run must clear it to be usable, but
    # the agent should push for the best accuracy the budget affords. Resolves the
    # accuracy gate from BOTH forms of expected.yaml: the legacy `nrmse_threshold`
    # AND the `metrics:` list (autoinjector, PDEBench) — so every case's agent is
    # told its floor uniformly (previously metrics:-list cases got nothing).
    threshold_line = ""
    expected_path = case_dir / "expected.yaml"
    _GATE_METRICS = ("nrmse", "nrmse_per_output", "nrmse_per_field",
                     "pdebench_nrmse", "median_field_rmse", "mape")
    if expected_path.exists():
        try:
            with open(expected_path) as f:
                expected = yaml.safe_load(f) or {}
            metric_name, thr = None, None
            if expected.get("nrmse_threshold") is not None:
                metric_name, thr = "NRMSE", float(expected["nrmse_threshold"])
            else:
                for m in (expected.get("metrics") or []):
                    if m.get("name") in _GATE_METRICS and m.get("threshold") is not None:
                        metric_name, thr = str(m["name"]), float(m["threshold"])
                        break
            if thr is not None:
                # Phase 7 (note 213 rule 2): the grader passes on a STRICT `<`, so the
                # prompt says `<` too. Earlier phases keep `<=` byte-identically.
                _op = "<" if phase7 else "<="
                threshold_line = (
                    f"\nACCURACY FLOOR: the run is only usable if test {metric_name} {_op} {thr} "
                    f"on the held-out test set — but treat this as a floor, not a target. "
                    f"Push for the best accuracy you reasonably can within your budget; a "
                    f"result well below the floor is better. Validate end-to-end before "
                    f"declaring done, and iterate (better model/features, or more data within "
                    f"budget) rather than submit something that only just clears the floor.\n"
                )
        except Exception:
            pass

    # Phase 7 cluster scoping: one cluster, per-run job tag, cancel at session end
    # (harness/p7_cluster.py). Active only when the capsule has a cluster config.
    p7_cluster_cfg = None
    if phase7 and os.environ.get("CLUSTER_SLURM_CONFIG"):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import p7_cluster
            _cfg = Path(os.environ["CLUSTER_SLURM_CONFIG"])
            _rid = os.environ.get("STUDY_RUN_ID") or study_run_id(workspace)
            p7_cluster.scope_config_to_run(_cfg, _rid)
            p7_cluster_cfg = (_cfg, _rid)
            threshold_line += p7_cluster.PROMPT_LINE
            # One GPU job at a time per run (harness/p7_gpu.py): GPU submissions are held, a gate thread releases them.
            import p7_gpu
            _cfg.write_text(json.dumps(p7_gpu.hold_gpu_submissions(json.loads(_cfg.read_text())), indent=2))
            threshold_line += p7_gpu.PROMPT_LINE
        except Exception as e:  # noqa: BLE001
            print(f"[phase7] cluster scoping failed: {type(e).__name__}: {e}", file=sys.stderr)

    # Phase 7: the capsule venv was provisioned from harness/p7_env/<case>.txt by the launcher. Verify it (a mismatch
    # raises: no session on an environment that differs from every other run's) and tell the agent what it has.
    p7_env_report = None
    if phase7:
        import p7_env
        if case_dir.name in p7_env.CASES:
            p7_env_report = p7_env.preflight(case_dir.name)
            threshold_line += p7_env.prompt_block(case_dir.name, cluster=p7_cluster_cfg is not None)

    # Simulation budget — injected for EVERY arm (a case property, not a full-arm
    # secret). Priority: explicit sim_budget override, else the case's budget.yaml
    # max_calls. Embodies the agreed objective: ceiling not target, stop at
    # diminishing returns.
    budget_line = ""
    sim_cap = sim_budget
    if sim_cap is None:
        bpath = case_dir / "budget.yaml"
        if bpath.exists():
            try:
                b = yaml.safe_load(bpath.read_text()) or {}
                sim_cap = ((b.get("budget", {}) or {}).get("simulation", {}) or {}).get("max_calls")
            except Exception:
                sim_cap = None
    if sim_cap is not None:
        sim_cap = int(sim_cap)
        budget_line = (
            f"\nSIMULATION BUDGET: you may call the simulator at most {sim_cap} times in "
            f"total (training + validation + any test set you generate from it). This budget "
            f"is a CEILING, not a target — build the most accurate surrogate you can within "
            f"it, and STOP when more simulator data will not meaningfully improve accuracy. "
            f"Report how many simulator calls you used.\n"
        )

    # Inject the project's CLAUDE.md as durable instructions — cwd is /tmp/ so
    # Claude Code's normal CLAUDE.md ancestor-walk won't pick it up.
    project_claude_md = project_root / "harness" / "agent_rules.md"
    project_rules_block = ""
    if project_claude_md.exists():
        try:
            project_rules_block = (
                f"\nProject conventions (from {project_claude_md}):\n"
                f"<project_rules>\n{project_claude_md.read_text()}\n</project_rules>\n"
            )
        except Exception:
            pass

    # Deliverable contract is the single source of truth (harness/deliverable_contract.py):
    # the same block is injected for every arm so bare/skills/full see identical mechanics.
    contract_block = contract_prompt_block(workspace, phase5=phase5_contract, phase6=phase6_contract)

    # Phase-5 env: one arm-neutral pointer at the sandbox-facts file, injected
    # identically for every arm (spliced into the budget_line slot so the
    # default rendering stays byte-identical when the flag is off).
    env_notes_line = ""
    if phase5_env:
        env_notes_line = (
            f"\nEnvironment notes (sandbox facts that affect shell and process "
            f"usage): {workspace}/environment_notes.md\n"
        )

    prompt_with_context = f"""You are running in benchmark mode.

Case: {case_dir.name}
Workspace: {workspace} (your working directory; the case files are in {workspace}/workspace/)
Project root: {project_root}
{project_rules_block}
{skill_line}
{threshold_line}
{budget_line}{env_notes_line}
{prompt}

{contract_block}
"""

    log_file = workspace / "agent.log.jsonl"

    # Launch agent via claude CLI (blocking call), with retry on a TRANSIENT provider
    # error. The Azure Foundry proxy intermittently drops long-lived streaming sessions
    # ("stream idle timeout", "stalled mid-stream", "connection closed mid-response"),
    # which killed ~half of an un-retried PDE pilot. If the agent dies to a transient
    # error AND left no usable deliverable, re-run it (fresh) up to _MAX_ATTEMPTS. We do
    # NOT retry when a model.py exists (evaluate what's there) or on a clean/non-transient
    # end (a real agent failure is a real failure). Defense in depth: any unexpected
    # launch error still falls through to evaluation + a recorded summary.
    # NOTE: "timed out" is deliberately NOT a transient marker — Python's TimeoutExpired
    # renders as "Command '…' timed out after N seconds", so listing it made a genuine
    # session-limit overrun retry as provider flakiness (3x the budget for an agent that
    # produced NOTHING, while one that produced a poor model got a single chance).
    # True provider timeouts carry their own markers below.
    _TRANSIENT = ("stream idle timeout", "stalled mid-stream", "connection closed mid-response",
                  "connection lost mid-response",   # Foundry phrasing (seen 2026-08-16)
                  "can't reach the api server", "enotfound",   # local network/DNS drop (2026-08-17)
                  "econnreset", "connection dropped",   # "API Error: Connection dropped (ECONNRESET)" after the CLI's own
                  # ten retries; not listed until 2026-11-23, so two phase 7 sessions that died with no model were graded as fails
                  "no chunks received", "overloaded", "rate limit",
                  " 500", " 502", " 503", " 529")
    _MAX_ATTEMPTS = 3
    model_py = workspace / "workspace" / "model.py"
    # Phase 7: wait for a free GPU on the account BEFORE the session clock starts, then start the release gate.
    # A failure here raises: no session starts blind to the queue (harness/p7_gpu.py).
    p7_gpu_gate = p7_gpu_slot = None
    if p7_cluster_cfg is not None:
        import p7_gpu
        _ssh = p7_gpu.ssh_for(p7_cluster_cfg[0])
        if _ssh is None:
            raise RuntimeError("[phase7] no gautschi-gpu ssh_target in the capsule cluster config")
        _mark = workspace / "p7_slot.json"       # read by harness/p7_ledger.py; says nothing an agent can use
        _stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())  # noqa: E731
        _asked = _stamp()

        def _note_slot(**kw):                    # bookkeeping only: never stops a session from starting
            try:
                _mark.write_text(json.dumps({"asked_at": _asked, **kw}) + "\n")
            except OSError as e:
                print(f"[phase7] could not write {_mark.name}: {e}", flush=True)
        _note_slot(state="waiting")
        p7_gpu_slot = p7_gpu.wait_for_slot(case_dir.name, p7_cluster_cfg[1], _ssh)
        _note_slot(state="admitted", admitted_at=_stamp())
        print(f"[phase7] GPU slot: {p7_gpu_slot}")
        run_context = write_run_context(workspace, timeout, timeout_source)   # the wait is not session time
        p7_gpu_gate = p7_gpu.Gate(p7_cluster_cfg[1], _ssh, slot=(f"{p7_gpu.SLOT_DIR}/{p7_cluster_cfg[1]}.slot"
                                                              if p7_gpu_slot["needed"] else None))
        p7_gpu_gate.start()
    agent_stats = {}
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if attempt > 1:
            # Fresh full timeout per retry attempt -> the deadline must be re-stamped.
            run_context = write_run_context(workspace, timeout, timeout_source)
        try:
            # Phase-5 kwargs are only passed when set: with the flags off the
            # call is positionally and semantically identical to phase 4.
            _p5_launch_kwargs = {}
            if phase5_kill:
                _p5_launch_kwargs["phase5_kill"] = True
            if phase5_env:
                _p5_launch_kwargs["phase5_env"] = True
            if phase6_wait:
                _p5_launch_kwargs["phase6_wait"] = True
            if phase7:
                _p5_launch_kwargs["phase7"] = True
            agent_stats = launch_claude_cli(
                case_dir=case_dir,
                workspace=workspace,
                prompt_text=prompt_with_context,
                model=model,
                timeout=timeout,
                log_file=log_file,
                **_p5_launch_kwargs
            )
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "PinMismatch":
                raise   # wrong model/effort/CLI version: abort, never a graded row (harness/p7_pins.py)
            agent_stats = {
                "returncode": None,
                "error": f"agent launch failed: {type(e).__name__}: {e}",
                "duration_sec": None, "cost_usd": None, "num_turns": None,
            }
        err = (agent_stats.get("api_error") or agent_stats.get("error") or "").lower()
        transient = any(marker in err for marker in _TRANSIENT)
        if transient and not model_py.exists() and attempt < _MAX_ATTEMPTS:
            agent_stats["retried_after"] = agent_stats.get("api_error") or agent_stats.get("error")
            print(f"\n⟳ Transient provider error (attempt {attempt}/{_MAX_ATTEMPTS}, no deliverable): "
                  f"{err[:70]} — retrying.", file=sys.stderr)
            continue
        agent_stats["attempts"] = attempt
        break

    # Phase-5 pre-evaluation gate: evaluation must not start while anything the
    # agent spawned still references this workspace. One more bounded
    # find-kill-verify pass; whatever survives (sandbox denial) is recorded so
    # grading contamination is at least VISIBLE in the extract — then we grade
    # anyway, at the deadline, per the kill_denied semantics.
    pre_eval_sweep = None
    if phase5_kill:
        pre_eval_sweep = _sweep_stray_processes(str(workspace))
        if pre_eval_sweep["survived"]:
            print(f"\n⚠ pre-eval sweep: {len(pre_eval_sweep['survived'])} process(es) "
                  f"still referencing the workspace could not be killed "
                  f"(pids {pre_eval_sweep['survived']}); evaluation may be "
                  f"contaminated — recorded in benchmark_summary.", file=sys.stderr)

    # Hard enforcement: run evaluation regardless of how agent ended. Record any
    # failure (missing deliverable, agent auth error, evaluator crash) as a failed
    # run instead of aborting — a study batch must never die on one bad run.
    # Phase 7: the session is over; cancel what this run left on the cluster.
    p7_cancel = None
    p7_gpu_report = None
    if p7_gpu_gate is not None:
        try:
            import p7_gpu
            p7_gpu_report = {"slot": p7_gpu_slot, "gate": p7_gpu_gate.stop()}
            p7_gpu_report["slot_release_error"] = p7_gpu.release_slot(p7_cluster_cfg[1], p7_gpu_gate.ssh)
        except Exception as e:  # noqa: BLE001  (never lose a finished session to the bookkeeping)
            p7_gpu_report = {"slot": p7_gpu_slot, "error": f"{type(e).__name__}: {e}"}
        print(f"[phase7] GPU gate: {p7_gpu_report}", flush=True)
    if p7_cluster_cfg is not None:
        import p7_cluster
        _target = p7_cluster.ssh_target_of(p7_cluster_cfg[0])
        p7_cancel = (p7_cluster.cancel_run_jobs(p7_cluster_cfg[1], _target) if _target
                     else {"run_id": p7_cluster_cfg[1], "cancelled": [], "error": "no ssh_target in config"})
        print(f"[phase7] end-of-session job cancel: {p7_cancel}")
        try:
            (workspace / "p7_cluster_cancel.json").write_text(json.dumps(p7_cancel, indent=2))
        except OSError:
            pass

    try:
        _p5_eval_kwargs = {"unbuffered": True} if phase5_kill else {}
        eval_results = run_evaluation(workspace, case_dir, **_p5_eval_kwargs)
    except Exception as e:  # noqa: BLE001
        eval_results = {"passed": False, "error": str(e)}

    # Late-write detection: did the deliverable get (re)written AFTER the
    # enforced deadline? A lingering, un-killable process (enforcement=
    # kill_denied/orphans_denied) could still be writing model.py after we've
    # already graded the run at the deadline — this is the audit trail for
    # that. A True value does not retroactively invalidate the graded result
    # (grading happened at the deadline regardless); pilots audit it.
    model_py = workspace / "workspace" / "model.py"   # (already defined above, for the retry gate)
    late_write = None
    try:
        if model_py.exists() and run_context.get("deadline_utc"):
            mtime = datetime.fromtimestamp(model_py.stat().st_mtime, tz=timezone.utc)
            deadline = datetime.fromisoformat(run_context["deadline_utc"].replace("Z", "+00:00"))
            late_write = mtime > deadline
    except Exception:
        late_write = None

    summary = {
        "case": case_dir.name,
        "workspace": str(workspace),
        "agent_name": agent_name,
        "skill": skill,
        "arm": arm,
        "sim_budget": sim_cap,
        "model": model,
        "agent": agent_stats,
        "evaluation": eval_results,
        "passed": bool(eval_results.get("passed", False)),
        "session": run_context,
        "late_write": late_write,
    }

    # Phase-5 provenance: recorded ONLY when a phase-5 flag is on, so a default
    # (phase-4) run's benchmark_summary.json is bit-identical to before.
    if phase5_kill or phase5_env or phase5_contract:
        summary["phase5"] = {
            "kill": phase5_kill,
            "env": phase5_env,
            "contract": phase5_contract,
            "pre_eval_sweep": pre_eval_sweep,
            "environment_notes": str(env_notes_path) if env_notes_path else None,
        }

    if phase7:
        import p7_pins
        summary["pins"] = p7_pins.audit_log(log_file)
        if not summary["pins"]["ok"]:
            print(f"[phase7] PIN AUDIT FAILED: {summary['pins']['problems']}", file=sys.stderr)
        summary["environment"] = p7_env_report
        summary["gpu"] = p7_gpu_report
        import p7_external_data
        summary["external_data"] = p7_external_data.audit_log(log_file, case_dir.name)
        if not summary["external_data"]["ok"]:
            print(f"[phase7] EXTERNAL DATA AUDIT: {len(summary['external_data']['hits'])} hit(s) to review", file=sys.stderr)

    # Persist end-to-end summary
    summary_path = workspace / "benchmark_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main():
    """CLI entry point for standalone harness execution."""
    parser = argparse.ArgumentParser(
        description="Agent harness with enforced evaluation"
    )
    parser.add_argument("--case", type=Path, required=True,
                       help="Case directory (e.g., cases/branin-surrogate)")
    parser.add_argument("--workspace", type=Path, required=True,
                       help="Isolated workspace directory")
    parser.add_argument("--skill", type=str, default=None,
                       help="Skill to use (regression, surrogate-policy, etc.)")
    parser.add_argument("--arm", type=str, default=None, choices=sorted(ARMS),
                       help="Tiering-study arm: bare | skills | full. Injects the "
                            "arm's method-policy block (harness/arm_prompts.py) as the "
                            "treatment; overrides --skill.")
    parser.add_argument("--sim-budget", type=int, default=None,
                       help="Override the simulator-call budget injected into every "
                            "arm's prompt (default: the case's budget.yaml max_calls). "
                            "Used for budget calibration sweeps.")
    parser.add_argument("--agent-name", type=str, default="Agent",
                       help="Name for the agent")
    parser.add_argument("--timeout", type=int, default=None,
                       help="Agent session limit in seconds. Default: the case's "
                            "budget.yaml session.max_seconds, else 3600. An explicit "
                            "value here always wins (recorded as source=cli).")
    parser.add_argument("--evaluate-only", action="store_true",
                       help="Skip agent launch, only run evaluation on existing workspace")
    parser.add_argument("--model", type=str, default="sonnet",
                       help="Claude model to use (default: sonnet)")
    parser.add_argument("--phase5", action="store_true",
                       help="Enable ALL phase-5 harness fixes (equivalent to "
                            "--phase5-kill --phase5-env --phase5-contract). "
                            "Default off: a run without phase-5 flags is "
                            "bit-identical to phase 4.")
    parser.add_argument("--phase6", action="store_true",
                        help="Phase-6 contract wording: X_test/Y_test are a self-check "
                             "(the harness grades host-side on a sequestered golden set) "
                             "and load_model() must fail loudly. Default off: byte-identical "
                             "prompt to phase 5. Sequestering + host grading are done by "
                             "harness/study_run.py --phase6, not here.")
    parser.add_argument("--phase7", action="store_true",
                        help="Phase-7 prompt consistency: the accuracy-floor line states the "
                             "grader's strict '<'. Default off: byte-identical to phase 6. "
                             "Capsule excludes, comment stripping and the golden-set guard "
                             "are done by harness/study_run.py --phase7, not here.")
    parser.add_argument("--phase6-wait", action="store_true",
                        help="Phase-6 wait fix (apparatus, arm-neutral): raise the agent's "
                             "Bash tool timeout (default 5 min, max 30 min) so training can "
                             "run inline, and add an environment-notes bullet about the "
                             "timeout and iar-bg. Default off: byte-identical to the phase-6 "
                             "cheap stratum, which ran without it.")
    parser.add_argument("--phase5-kill", action="store_true",
                       help="Phase-5 enforcement only: own-process-group agent "
                            "launch, widened orphan reaping (setsid/killpg/"
                            "workspace-marker sweep), pre-evaluation stray sweep, "
                            "unbuffered evaluator. Needs the phase-5 capsule "
                            "profile ((allow signal (target same-sandbox))) to "
                            "be fully effective inside a capsule.")
    parser.add_argument("--phase5-env", action="store_true",
                       help="Phase-5 environment only: environment_notes.md + "
                            "prompt pointer (all arms) and the TMPPREFIX zsh-"
                            "heredoc fix.")
    parser.add_argument("--phase5-contract", action="store_true",
                       help="Phase-5 contract wording only: reproduce.py is "
                            "described as run-from-a-copy; agents are told not "
                            "to validate it in place.")

    args = parser.parse_args()

    if args.phase7:
        # Host-chosen run id (the harness, not the agent, picks it): used by cluster-side
        # meters such as Mechanical MNIST's fine-solve ledger, and by the audit afterwards.
        os.environ.setdefault("STUDY_RUN_ID", study_run_id(Path(args.workspace)))
        os.environ.setdefault("MM_RUN_ID", os.environ["STUDY_RUN_ID"])

    case_dir = args.case.resolve()
    workspace = args.workspace.resolve()

    if not case_dir.exists():
        print(f"Error: Case directory not found: {case_dir}")
        sys.exit(1)

    # Evaluate-only mode: just run evaluation on existing workspace
    if args.evaluate_only:
        if not workspace.exists():
            print(f"Error: Workspace not found: {workspace}")
            sys.exit(1)

        print(f"Running evaluation on existing workspace: {workspace}")
        results = run_evaluation(workspace, case_dir)

        print(f"\nFinal result: {'PASSED ✓' if results.get('passed') else 'FAILED ✗'}")
        sys.exit(0 if results.get("passed") else 1)

    # Full harness pipeline: setup → launch agent → enforce evaluation
    print("="*60)
    print("AGENT HARNESS — FULL PIPELINE")
    print("="*60)
    print(f"Case:        {case_dir.name}")
    print(f"Workspace:   {workspace}")
    print(f"Arm:         {args.arm or '(none)'}")
    print(f"Skill:       {args.skill or '(agent chooses)'}")
    print(f"Model:       {args.model}")
    print("Timeout:     " + (f"{args.timeout}s" if args.timeout is not None
                              else "(resolve from budget.yaml)"))
    if args.phase5 or args.phase5_kill or args.phase5_env or args.phase5_contract:
        print(f"Phase-5:     kill={args.phase5 or args.phase5_kill} "
              f"env={args.phase5 or args.phase5_env} "
              f"contract={args.phase5 or args.phase5_contract}")
    print("="*60 + "\n")

    summary = run_benchmark(
        case_dir=case_dir,
        workspace=workspace,
        skill=args.skill,
        agent_name=args.agent_name,
        model=args.model,
        timeout=args.timeout,
        arm=args.arm,
        sim_budget=args.sim_budget,
        phase5_kill=args.phase5 or args.phase5_kill,
        phase5_env=args.phase5 or args.phase5_env,
        phase5_contract=args.phase5 or args.phase5_contract,
        phase6_contract=args.phase6,
        phase6_wait=args.phase6_wait,
        phase7=args.phase7,
    )

    # Print final summary
    print("\n" + "="*60)
    print("BENCHMARK SUMMARY")
    print("="*60)
    agent = summary.get("agent", {})
    evaln = summary.get("evaluation", {})
    print(f"Agent duration:  {agent.get('duration_sec', 0):.1f}s")
    if agent.get("cost_usd") is not None:
        print(f"Agent cost:      ${agent['cost_usd']:.4f}")
    if agent.get("num_turns") is not None:
        print(f"Agent turns:     {agent['num_turns']}")
    print(f"Evaluation:")
    for key, value in evaln.items():
        if key.startswith("autodiff_grad_per"):
            continue
        print(f"  {key}: {value}")
    print(f"\nOverall: {'PASSED ✓' if summary['passed'] else 'FAILED ✗'}")
    print(f"Summary written to: {workspace / 'benchmark_summary.json'}")
    print("="*60)

    sys.exit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
