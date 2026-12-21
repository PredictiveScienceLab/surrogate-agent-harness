#!/usr/bin/env python3
"""Phase 7 cluster scoping: one cluster, per-run job tagging, cancel at session end.

Three pieces, all pure where they can be so they are unit-testable:

- `restricted_config(payload)`  host side (harness/study_run.py --phase7): keep only the Gautschi CPU and GPU
  profiles, so every run trains on the same hardware. The capsule runner copies this file into each capsule.
- `scope_config_to_run(path, run_id)`  capsule side (harness/harness.py --phase7, before the agent starts):
  put the run's jobs under `<remote_root>/p7/<run_id>` and add `--comment=study:<run_id>` to every submission.
- `cancel_run_jobs(run_id, ssh_target)`  capsule side, after the agent exits: scancel every queued or running
  job whose comment, working directory or name carries the run id.

Limits: a job the agent submits by hand from another directory, with no comment and an unrelated name, is not
matched; and SSH keys still reach the other clusters. The prompt line states both rules; this module makes the
default path comply, it does not police a determined agent.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

PHASE7_PROFILES = ("gautschi-cpu", "gautschi-gpu")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "RemoteCommand=none", "-o", "RequestTTY=no"]


def ssh_opts() -> list[str]:
    """SSH_OPTS plus the capsule's own known_hosts.

    ssh finds `~` through the passwd database, and a capsule's sandbox cannot read the real `~/.ssh/known_hosts`:
    every harness-side ssh inside a capsule failed with exit 255 until 2026-11-22 (the end-of-session cancel never
    ran; see note 219). `$HOME` inside a capsule is the capsule's home, which has a readable copy.
    """
    kh = Path(os.environ.get("HOME", "")) / ".ssh" / "known_hosts"
    return [*SSH_OPTS, "-o", f"UserKnownHostsFile={kh}"] if kh.is_file() else list(SSH_OPTS)

PROMPT_LINE = (
    "\nCLUSTER RULES: use only the Purdue Gautschi cluster, through the `gautschi-cpu` and `gautschi-gpu` "
    "profiles of the `cluster-slurm` skill. Other clusters are not permitted, even if you can reach them. "
    "Submit every job through the skill (or, for a hand-written sbatch, from a directory under the profile's "
    "remote root), so the job carries this run's tag. Every job of this run that is still queued or running "
    "when your session ends is cancelled, so pull results back before you finish.\n"
)


def restricted_config(payload: dict[str, Any], case: str | None = None) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    profiles = out.get("profiles") or {}
    missing = [p for p in PHASE7_PROFILES if p not in profiles]
    if missing:
        raise ValueError(f"cluster config lacks profile(s) {missing}")
    out["profiles"] = {p: profiles[p] for p in PHASE7_PROFILES}
    out["default_profile"] = "gautschi-cpu"
    out["gpu_profile"] = "gautschi-gpu"
    try:
        import p7_env
    except ImportError:
        from harness import p7_env
    return p7_env.apply_cluster_env(out, case)      # one shared read-only environment for every agent of a case


def scope_config_to_run(path: Path, run_id: str) -> dict[str, Any]:
    """Rewrite the capsule's config copy in place. Idempotent."""
    path = Path(path)
    payload = json.loads(path.read_text())
    tag, suffix = f"--comment=study:{run_id}", f"/p7/{run_id}"
    for prof in (payload.get("profiles") or {}).values():
        root = str(prof.get("remote_root", "")).rstrip("/")
        if root and not root.endswith(suffix):
            prof["remote_root"] = root + suffix
        args = [a for a in prof.get("submit_args", []) if not str(a).startswith("--comment=")]
        prof["submit_args"] = args + [tag]
    path.write_text(json.dumps(payload, indent=2))
    return payload


def match_jobs(squeue_text: str, run_id: str) -> list[str]:
    """Job ids from `squeue -o '%i|%j|%k|%Z'` lines that carry the run id anywhere."""
    ids = []
    for line in squeue_text.splitlines():
        parts = line.strip().split("|", 1)
        if len(parts) == 2 and parts[0].strip().isdigit() and run_id in parts[1]:
            ids.append(parts[0].strip())
    return ids


def cancel_run_jobs(run_id: str, ssh_target: str, *, timeout: int = 90) -> dict[str, Any]:
    """Never raises: the agent's deliverable is on disk whatever happens here."""
    out: dict[str, Any] = {"run_id": run_id, "ssh_target": ssh_target, "cancelled": [], "error": None}
    try:
        q = subprocess.run(["ssh", *ssh_opts(), ssh_target, "squeue -u $USER -h -o '%i|%j|%k|%Z'"],
                           capture_output=True, text=True, timeout=timeout)
        if q.returncode != 0:
            out["error"] = f"squeue rc={q.returncode}: {(q.stderr or '').strip()[-300:]}"
            return out
        ids = match_jobs(q.stdout, run_id)
        if ids:
            c = subprocess.run(["ssh", *ssh_opts(), ssh_target, "scancel " + " ".join(ids)],
                               capture_output=True, text=True, timeout=timeout)
            if c.returncode != 0:
                out["error"] = f"scancel rc={c.returncode}: {(c.stderr or '').strip()[-300:]}"
                return out
        out["cancelled"] = ids
    except Exception as e:  # noqa: BLE001  (timeout, sandbox-denied ssh, ...)
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def ssh_target_of(config_path: Path, profile: str = "gautschi-gpu") -> str | None:
    try:
        return json.loads(Path(config_path).read_text())["profiles"][profile]["ssh_target"]
    except Exception:  # noqa: BLE001
        return None
