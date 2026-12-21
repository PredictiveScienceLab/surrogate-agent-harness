"""Cluster-side solve meter for mechanical-mnist (runs inside the solver entry point, host/mm_batch.py).

Every solve is recorded in a per-run ledger on cluster scratch BEFORE it is solved:

    $MM_ROOT/ledgers/<run_id>/fine.jsonl      one JSON line per fine solve, capped
    $MM_ROOT/ledgers/<run_id>/coarse.jsonl    one JSON line per coarse solve, uncapped

reserve() takes a directory lock (mkdir is atomic on Lustre; flock is not reliably cluster-wide), counts the
existing fine records, refuses if the new ones would push the count past the cap, and otherwise appends and
fsyncs. Concurrent workers and concurrent jobs therefore cannot overshoot.

Python 3.7 compatible (the FEniCS 2019.1.0 environment). No third-party imports, so it unit-tests without FEniCS.
Tamper-evident, not tamper-proof: whoever can write $MM_ROOT can edit the ledger (see tools/mm_fine_audit.py).
"""
import json
import os
import re
import time

FINE_CAP = 150
RESERVED_CAPS = {"golden": 200,     # dedicated run id for the first sequestered test set (200 fine solves)
                 "golden10k": 9800}  # the rest of the MNIST test split (2026-11-22, note 219)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
LOCK_STALE_S = 120.0


class CapExceeded(RuntimeError):
    pass


def valid_run_id(run_id):
    return bool(run_id) and RUN_ID_RE.match(run_id) is not None


def cap_for(run_id, fidelity, env=None):
    """Fine cap for this run id (None = uncapped). MM_FINE_CAP is honoured ONLY for run ids starting 'smoke-'."""
    env = os.environ if env is None else env
    if fidelity != "fine":
        return None
    if run_id.startswith("smoke-") and env.get("MM_FINE_CAP"):
        return int(env["MM_FINE_CAP"])
    return RESERVED_CAPS.get(run_id, FINE_CAP)


def ledger_dir(root, run_id):
    return os.path.join(root, "ledgers", run_id)


def count_records(path):
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


class _Lock:
    def __init__(self, d, timeout=300.0):
        self.path = os.path.join(d, ".lock")
        self.timeout = timeout

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                os.mkdir(self.path)
                return self
            except OSError:
                try:
                    if time.time() - os.path.getmtime(self.path) > LOCK_STALE_S:
                        os.rmdir(self.path)
                        continue
                except OSError:
                    pass
                if time.time() - t0 > self.timeout:
                    raise RuntimeError("MM_LOCK_TIMEOUT: could not lock " + self.path)
                time.sleep(0.05)

    def __exit__(self, *a):
        try:
            os.rmdir(self.path)
        except OSError:
            pass


def reserve(root, run_id, fidelity, records, cap):
    """Atomically append `records` (list of dicts) to the run's ledger, or raise CapExceeded and write nothing."""
    if not valid_run_id(run_id):
        raise ValueError("MM_BAD_RUN_ID: %r" % (run_id,))
    d = ledger_dir(root, run_id)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, fidelity + ".jsonl")
    with _Lock(d):
        have = count_records(path)
        if cap is not None and have + len(records) > cap:
            raise CapExceeded("MM_CAP_EXCEEDED: run %s has %d %s solves recorded, %d requested, cap %d"
                              % (run_id, have, fidelity, len(records), cap))
        with open(path, "a") as f:
            for r in records:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return have + len(records)
