"""Mechanical MNIST uniaxial extension: client for a remote, metered FEniCS solver on the Purdue Gautschi cluster.

    from simulator import simulate, load_train_bitmaps
    X = load_train_bitmaps()                      # (60000, 784) uint8, MNIST train split
    out = simulate("coarse", [0, 1, 2])           # -> {"energy13": (3, 13), "disp": (3, 28, 28, 2), "seconds": (3,)}
    out["energy13"][:, 12]                        # graded quantity: final-step strain energy

The solver (host/mm_solver.py, legacy FEniCS 2019.1.0) runs on the cluster. This client ssh-es to it, submits one sbatch job per
call (`sbatch --wait`, account/partition below, at most 32 cores and 1 h per request, job name `mm-<fidelity>-<run_id>`) that runs
the solver entry point host/mm_batch.py, and fetches the npz. Fidelities: "fine" (about 67 s per solve) and "coarse"
(about 0.16 s per solve).

Budget: at most 150 FINE solves per run; coarse is uncapped. The authority is the LEDGER the cluster-side entry point writes
before it solves ($MM_ROOT/ledgers/<run_id>/{fine,coarse}.jsonl): it refuses a fine request that would exceed the cap, and it is
audited after the run (tools/mm_fine_audit.py). The local log (sim_calls.jsonl, or SIM_CALL_LOG; same name and `n_samples` key as every other case) and sim_budget.json are a
convenience that fails fast before a request is sent; deleting or editing them changes nothing about the count that is graded.
A failed solve still counts.

Run id: env MM_RUN_ID, else workspace/.mm_run_id (created once, random). Every job and ledger is tagged with it.
Config (env): MM_SSH_ARGS (default "-o BatchMode=yes -o ConnectTimeout=15 -o RemoteCommand=none -o RequestTTY=no your-username@gautschi.rcac.purdue.edu"),
MM_ROOT (default /scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist), MM_ACCOUNT (default account-cpu),
MM_PARTITION (default cpu). predict() must never import this module.
"""
from __future__ import annotations
import fcntl, json, os, re, secrets, shlex, subprocess, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FIDELITIES = ("fine", "coarse")
DEFAULTS = {"fine": 150, "coarse": None}      # None = uncapped (calls still logged)
MAX_CORES = 32
N_TRAIN = 60000
DEFAULT_ROOT = "/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist"
DEFAULT_SSH = "-o BatchMode=yes -o ConnectTimeout=15 -o RemoteCommand=none -o RequestTTY=no your-username@gautschi.rcac.purdue.edu"


class SimulatorBudgetExceeded(RuntimeError):
    pass


def run_id() -> str:
    rid = os.environ.get("MM_RUN_ID")
    if not rid:
        p = HERE / ".mm_run_id"
        if p.exists():
            rid = p.read_text().strip()
        else:
            rid = secrets.token_hex(6)
            p.write_text(rid + "\n")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", rid):
        raise ValueError(f"bad run id {rid!r}")
    return rid


def _log_path() -> Path:
    return Path(os.environ.get("SIM_CALL_LOG", HERE / "sim_calls.jsonl"))


def max_calls(fidelity: str):
    """Per-fidelity call cap, or None when that fidelity is uncapped (a missing key in sim_budget.json means uncapped)."""
    v = os.environ.get(f"SIM_MAX_CALLS_{fidelity.upper()}")
    if v:
        return int(v)
    p = HERE / "sim_budget.json"
    if p.exists():
        cap = (json.loads(p.read_text()).get("max_calls") or {}).get(fidelity)
        return None if cap is None else int(cap)
    return DEFAULTS[fidelity]


def calls_used(fidelity: str) -> int:
    p = _log_path()
    if not p.exists():
        return 0
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return sum(r.get("n_requested", 0) for r in rows if r["fidelity"] == fidelity)   # reserved at submit time


def load_train_bitmaps() -> np.ndarray:
    return np.load(HERE / "data" / "X_train.npy")


def _ssh_args() -> str:
    return os.environ.get("MM_SSH_ARGS", DEFAULT_SSH)


def _ssh(cmd: str, timeout: int, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *shlex.split(_ssh_args()), cmd], check=check, timeout=timeout, capture_output=True, text=True)


def _n_workers(fidelity: str, n: int) -> int:
    if fidelity == "fine":
        return max(1, min(MAX_CORES, n))
    return max(1, min(MAX_CORES, -(-n // 200)))          # coarse: about 200 solves (30 s) per worker


def simulate(fidelity: str, indices) -> dict:
    """Solve the MNIST-train bitmaps `indices` at `fidelity`. Returns dict(energy13, disp, seconds) in input order."""
    assert fidelity in FIDELITIES
    idx = np.asarray(indices, dtype=np.int64).ravel()
    n = len(idx)
    if n == 0:
        raise ValueError("no indices")
    if idx.min() < 0 or idx.max() >= N_TRAIN:
        raise ValueError(f"indices must be in 0..{N_TRAIN - 1}")
    rid = run_id()
    with open(str(_log_path()) + ".lock", "w") as lk:           # local convenience count, atomic across processes
        fcntl.flock(lk, fcntl.LOCK_EX)
        cap = max_calls(fidelity)
        if cap is not None and calls_used(fidelity) + n > cap:
            raise SimulatorBudgetExceeded(f"{fidelity}: {calls_used(fidelity)} used + {n} requested > {cap}")
        with open(_log_path(), "a") as f:
            f.write(json.dumps({"t": time.time(), "run_id": rid, "event": "submit", "fidelity": fidelity, "n_requested": n, "idx_head": idx[:5].tolist()}) + "\n")
    root = os.environ.get("MM_ROOT", DEFAULT_ROOT)
    acct = os.environ.get("MM_ACCOUNT", "account-cpu")
    part = os.environ.get("MM_PARTITION", "cpu")
    tag = f"req_{int(time.time())}_{os.getpid()}_{secrets.token_hex(4)}"  # unique per call: threads share a pid
    w = _n_workers(fidelity, n)
    ssh = _ssh_args()
    host = shlex.split(ssh)[-1]
    scp_opts = shlex.split(ssh)[:-1]
    with tempfile.TemporaryDirectory() as td:
        np.save(f"{td}/idx.npy", idx)
        _ssh(f"mkdir -p {root}/{tag}", 60)
        subprocess.run(["scp", "-q", *scp_opts, f"{td}/idx.npy", f"{host}:{root}/{tag}/idx.npy"], check=True, timeout=120)
        script = (f"#!/bin/bash -l\nmodule load conda/2025.09; eval \"$(conda shell.bash hook)\"; conda activate {root}/env-fenics2019\n"
                  f"cd {root}/host; export OMP_NUM_THREADS=1 MM_ROOT={root} MM_RUN_ID={rid}\n"
                  f"pids=\"\"\n"
                  f"for k in $(seq 0 {w-1}); do DIJITSO_CACHE_DIR={root}/{tag}/dj$k python mm_batch.py {fidelity} train {root}/{tag}/idx.npy $k {w} {root}/{tag} "
                  f"> {root}/{tag}/w$k.log 2>&1 & pids=\"$pids $!\"; done\n"
                  f"rc=0; for p in $pids; do wait $p || rc=$?; done; exit $rc\n")
        r = _ssh(f"cat > {root}/{tag}/job.sh <<'EOS'\n{script}EOS\n"
                 f"sbatch --wait -A {acct} -p {part} --job-name=mm-{fidelity}-{rid} --comment=mm:{rid} -n 1 -c {w} -t 01:00:00 "
                 f"-o {root}/{tag}/slurm.out {root}/{tag}/job.sh", timeout=3900, check=False)
        m = re.search(r"Submitted batch job (\d+)", r.stdout or "")
        with open(_log_path(), "a") as f:
            f.write(json.dumps({"t": time.time(), "run_id": rid, "event": "done", "fidelity": fidelity, "n_samples": n if r.returncode == 0 else 0,
                                "slurm_job": m.group(1) if m else None,
                                "rc": r.returncode, "remote_dir": f"{root}/{tag}"}) + "\n")
        if r.returncode != 0:
            refused = _ssh(f"grep -h MM_CAP_EXCEEDED {root}/{tag}/w*.log | head -3", 60, check=False).stdout.strip()
            if refused:
                raise SimulatorBudgetExceeded("refused by the cluster-side ledger: " + refused)
            raise RuntimeError(f"solver job failed (rc={r.returncode}); see {root}/{tag}/slurm.out and w*.log\n{r.stdout}\n{r.stderr}")
        subprocess.run(["scp", "-q", *scp_opts, f"{host}:{root}/{tag}/{fidelity}_train_w*.npz", td], check=True, timeout=300)
        got = {}
        for k in range(w):
            z = np.load(f"{td}/{fidelity}_train_w{k}.npz")
            for i, e, d, s in zip(z["idx"], z["energy13"], z["disp"], z["seconds"]):
                got[int(i)] = (e, d, s)
    return {"energy13": np.stack([got[int(i)][0] for i in idx]), "disp": np.stack([got[int(i)][1] for i in idx]),
            "seconds": np.array([got[int(i)][2] for i in idx])}
