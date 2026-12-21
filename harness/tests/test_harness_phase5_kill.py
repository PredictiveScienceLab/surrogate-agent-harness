#!/usr/bin/env python3
"""Phase-5 enforcement: the widened kill/reap actually closes the phase-4 escapes.

Phase-4 corpus evidence (post-mortem 2026-08-20): agent-spawned background jobs
survived the session-ceiling kill and kept running through the grading window —
p4-autoinjector-bare-b04/run-0002 (nohup'd train.py overwrote
artifacts 3m20s AFTER grading), skills-b01/run-0002 and skills-b02/run-0002
(detached rebuild + stray trainer starved the evaluator for the full 1800s /
rewrote the deliverable 15 min post-timeout). The escape shape shared by all
three: a descendant that left the harness's process group (setsid/new-session)
and whose intermediate parent exited (reparent to launchd) — invisible to the
phase-4 per-pid kill design: its pid-reuse guard drops exactly those pids, and
its orphan sweep requires SAME pgid.

These tests pin, with real detached process trees:
  1. the phase-4 gap itself (default mode: the escapee SURVIVES) — which is
     simultaneously the proof that phase-5 behavior is genuinely default-off;
  2. phase-5 closing it via the workspace-marker sweep (5b);
  3. phase-5 closing it via setsid-retention of positively-observed
     descendants (5a) with NO marker in the command line;
  4. the voluntary-exit path reaping a marker orphan;
  5. `_sweep_stray_processes` (the pre-evaluation gate) find/kill/verify;
  6. bystander safety under phase 5 (same-pgid stranger with no marker, and a
     PRE-EXISTING marker-carrying process, both survive).

Test-scaffolding notes (learned the hard way): the marker must live in the
argv of a process that does NOT exec-replace itself — `bash -c 'sleep 60' M`
loses M because bash execs the single command — so the holder is
`python3 -c "import time; time.sleep(60)" M`; and the detached spawner is a
real script file, not an inline -c one-liner, to avoid shell-quoting traps.

Every spawned tree is killed in finally blocks — nothing may outlive the test.

Run standalone: .venv/bin/python -m pytest harness/tests/test_harness_phase5_kill.py -v
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness  # noqa: E402

_HOLDER = 'import time; time.sleep(60)'


def _open_pair(tmp_path: Path):
    stdout_fh = open(tmp_path / "stdout.log", "w")
    stderr_fh = open(tmp_path / "stderr.log", "w")
    return stdout_fh, stderr_fh


def _write_spawner(tmp_path: Path, pid_file: Path, marker: str = "",
                   linger_s: float = 0.0) -> Path:
    """A script that spawns a NEW-SESSION 60s holder (optionally carrying
    `marker` as a trailing argv token so ps shows it), records its pid, then
    exits after `linger_s` — once it exits, the holder reparents to launchd
    and is outside our process group: the exact phase-4 escape shape."""
    argv = [sys.executable, "-c", _HOLDER] + ([marker] if marker else [])
    script = tmp_path / "spawner.py"
    script.write_text(
        "import subprocess, time\n"
        f"p = subprocess.Popen({argv!r}, start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        + (f"time.sleep({linger_s})\n" if linger_s else "")
    )
    return script


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _reap(pid) -> None:
    """Best-effort cleanup of a stray test process (and its session group)."""
    if pid is None:
        return
    try:
        os.killpg(int(pid), 9)
    except Exception:
        pass
    try:
        os.kill(int(pid), 9)
    except Exception:
        pass


def _wait_dead(pid: int, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _read_pid(pid_file: Path):
    return int(pid_file.read_text().strip()) if pid_file.exists() else None


# ---------------------------------------------------------------------------
# Test 1 (the phase-4 gap, pinned — and the default-off proof): a detached
# new-session grandchild whose parent exited survives the DEFAULT kill.
# ---------------------------------------------------------------------------
def test_default_mode_detached_escapee_survives(tmp_path):
    pid_file = tmp_path / "detached.pid"
    spawner = _write_spawner(tmp_path, pid_file, marker=str(tmp_path))
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    escapee = None
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f"{sys.executable} {spawner}; sleep 30"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=1, term_grace_seconds=1,
        )
        escapee = _read_pid(pid_file)
        assert escapee is not None, "spawner never ran"
        assert (rc, timed_out, enforcement) == (None, True, "killed"), (
            rc, timed_out, enforcement)
        # The leader's tree is dead, but the detached grandchild ESCAPED —
        # this is phase-4 behavior, deliberately unchanged by default. If this
        # assertion ever fails, phase-5 semantics leaked into the default path.
        assert _pid_alive(escapee), (
            "detached escapee died under DEFAULT mode — phase-5 behavior is "
            "no longer default-off")
    finally:
        stdout_fh.close()
        stderr_fh.close()
        _reap(escapee if escapee is not None else _read_pid(pid_file))


# ---------------------------------------------------------------------------
# Test 2 (5b): phase 5 kills the same escapee via the workspace-marker sweep.
# ---------------------------------------------------------------------------
def test_phase5_marker_sweep_kills_detached_escapee(tmp_path):
    pid_file = tmp_path / "detached.pid"
    spawner = _write_spawner(tmp_path, pid_file, marker=str(tmp_path))
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    escapee = None
    stats = {}
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f"{sys.executable} {spawner}; sleep 30"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=1, term_grace_seconds=1,
            phase5_kill=True, workspace_marker=str(tmp_path), stats_out=stats,
        )
        wall = time.monotonic() - t0
        escapee = _read_pid(pid_file)
        assert escapee is not None, "spawner never ran"
        assert (rc, timed_out, enforcement) == (None, True, "killed"), (
            rc, timed_out, enforcement)
        assert wall < 10, f"wall={wall:.2f}s"
        assert _wait_dead(escapee), "marker-carrying escapee survived phase-5 kill"
        assert stats["orphans_survived"] == 0, stats
        assert stats["orphans_killed"] >= 1, stats
        assert stats["survivor_pids"] == [], stats
    finally:
        stdout_fh.close()
        stderr_fh.close()
        _reap(escapee if escapee is not None else _read_pid(pid_file))


# ---------------------------------------------------------------------------
# Test 3 (5a): phase 5 kills a MARKERLESS setsid'd descendant by positive
# observation: it was seen in the leader's ppid tree (with its new pgid)
# during a poll slice, its parent then exited — retention keeps it a target.
# ---------------------------------------------------------------------------
def test_phase5_setsid_retention_kills_markerless_escapee(tmp_path):
    pid_file = tmp_path / "detached.pid"
    # Spawner stays alive past the first 5s poll slice (so the markerless
    # holder is positively observed as a descendant with its own pgid), then
    # exits at t=7 — the holder reparents to launchd before the 9s deadline.
    spawner = _write_spawner(tmp_path, pid_file, marker="", linger_s=7)
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    escapee = None
    stats = {}
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f"{sys.executable} {spawner}; sleep 30"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=9, term_grace_seconds=1,
            phase5_kill=True, workspace_marker=str(tmp_path), stats_out=stats,
        )
        escapee = _read_pid(pid_file)
        assert escapee is not None, "spawner never ran"
        assert (rc, timed_out, enforcement) == (None, True, "killed"), (
            rc, timed_out, enforcement)
        assert _wait_dead(escapee), (
            "setsid'd markerless escapee survived — 5a retention regressed")
        assert stats["orphans_survived"] == 0, stats
    finally:
        stdout_fh.close()
        stderr_fh.close()
        _reap(escapee if escapee is not None else _read_pid(pid_file))


# ---------------------------------------------------------------------------
# Test 4: voluntary exit under phase 5 still reaps a marker orphan promptly
# (the "detached reproduce.py rebuild kept writing during grading" shape).
# ---------------------------------------------------------------------------
def test_phase5_voluntary_exit_reaps_marker_orphan(tmp_path):
    pid_file = tmp_path / "detached.pid"
    spawner = _write_spawner(tmp_path, pid_file, marker=str(tmp_path))
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    escapee = None
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f"{sys.executable} {spawner}; exit 0"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=30, term_grace_seconds=1,
            phase5_kill=True, workspace_marker=str(tmp_path),
        )
        wall = time.monotonic() - t0
        escapee = _read_pid(pid_file)
        assert escapee is not None, "spawner never ran"
        assert (rc, timed_out) == (0, False), (rc, timed_out, enforcement)
        assert enforcement == "killed", enforcement  # an orphan WAS reaped
        assert wall < 10, f"wall={wall:.2f}s"
        assert _wait_dead(escapee), "orphan survived a voluntary exit under phase 5"
    finally:
        stdout_fh.close()
        stderr_fh.close()
        _reap(escapee if escapee is not None else _read_pid(pid_file))


# ---------------------------------------------------------------------------
# Test 5: the pre-evaluation gate — _sweep_stray_processes finds, kills,
# verifies, and reports; a second sweep confirms the workspace is quiet.
# ---------------------------------------------------------------------------
def test_sweep_stray_processes_kills_and_reports(tmp_path):
    marker = str(tmp_path)
    stray = subprocess.Popen([sys.executable, "-c", _HOLDER, marker],
                             start_new_session=True)
    try:
        time.sleep(0.3)
        result = harness._sweep_stray_processes(marker, term_grace_seconds=1)
        assert stray.pid in result["found"], result
        assert stray.pid in result["killed"], result
        assert result["survived"] == [], result
        # The stray is OUR child: it zombifies until we reap it (os.kill(pid,0)
        # still succeeds on a zombie), so confirm death via wait(), not kill(0).
        try:
            stray.wait(timeout=3)
        except subprocess.TimeoutExpired:
            raise AssertionError("stray still running after the sweep")
        # Idempotent: a re-scan of a quiet workspace reports nothing.
        again = harness._sweep_stray_processes(marker, term_grace_seconds=1)
        assert again["found"] == [] and again["killed"] == [], again
    finally:
        _reap(stray.pid)


# ---------------------------------------------------------------------------
# Test 6: bystander safety under phase 5 — (a) a same-pgid stranger with no
# marker, and (b) a PRE-EXISTING process that carries the marker, both survive.
# ---------------------------------------------------------------------------
def test_phase5_bystanders_survive(tmp_path):
    marker = str(tmp_path)
    # (b) exists BEFORE the agent launches -> pre_launch_all excludes it.
    preexisting = subprocess.Popen([sys.executable, "-c", _HOLDER, marker],
                                   start_new_session=True)
    # (a) same pgid as us, unrelated, no marker.
    same_group = subprocess.Popen(["bash", "-c", "sleep 60"])
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    try:
        time.sleep(0.3)
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", "sleep 30"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=1, term_grace_seconds=1,
            phase5_kill=True, workspace_marker=marker,
        )
        assert (rc, timed_out, enforcement) == (None, True, "killed"), (
            rc, timed_out, enforcement)
        assert preexisting.poll() is None, (
            "pre-existing marker-carrying process was killed — pre_launch_all "
            "guard regressed")
        assert same_group.poll() is None, (
            "same-pgid bystander was killed under phase 5 — C1 class regression")
    finally:
        stdout_fh.close()
        stderr_fh.close()
        harness._kill_agent_tree(same_group, term_grace_seconds=2)
        _reap(preexisting.pid)


# ---------------------------------------------------------------------------
# Tests 7/8 (sandbox-gated): the phase-5 profile dependency, pinned in both
# directions. phase5_kill launches the agent in its OWN session, so the
# deployed phase-4 profile ((target self)+(target pgrp)) DENIES the kill —
# bounded, recorded as kill_denied — while the phase-5 profile line
# `(allow signal (target same-sandbox))` makes it real. This is the exact
# out-of-repo iar diff the branch note asks Max to deploy.
# ---------------------------------------------------------------------------
import shutil  # noqa: E402

_SANDBOX_GATE = pytest.mark.skipif(
    shutil.which("sandbox-exec") is None or sys.platform != "darwin",
    reason="needs macOS sandbox-exec",
)

_PGRP_PROFILE = (
    "(version 1)\n(allow default)\n(deny signal)\n"
    "(allow signal (target self))\n(allow signal (target pgrp))\n"
)
_SAME_SANDBOX_PROFILE = (
    "(version 1)\n(allow default)\n(deny signal)\n"
    "(allow signal (target self))\n(allow signal (target pgrp))\n"
    "(allow signal (target same-sandbox))\n"
)


def _run_phase5_under_profile(tmp_path: Path, profile_text: str) -> str:
    profile = tmp_path / "profile.sb"
    profile.write_text(profile_text)
    inner = tmp_path / "inner.py"
    inner.write_text(
        "import sys, time\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "import harness.harness as harness\n"
        f"stdout_fh = open({str(tmp_path / 'agent.stdout.log')!r}, 'w')\n"
        f"stderr_fh = open({str(tmp_path / 'agent.stderr.log')!r}, 'w')\n"
        "t0 = time.monotonic()\n"
        "result = harness._run_agent_process(\n"
        "    ['bash', '-c', 'sleep 8'],\n"
        f"    cwd={str(tmp_path)!r}, stdout_fh=stdout_fh, stderr_fh=stderr_fh,\n"
        "    timeout=1, term_grace_seconds=1,\n"
        f"    phase5_kill=True, workspace_marker={str(tmp_path)!r},\n"
        ")\n"
        "print('RESULT', result)\n"
        "print('elapsed', time.monotonic() - t0)\n"
    )
    r = subprocess.run(
        ["sandbox-exec", "-f", str(profile), sys.executable, str(inner)],
        capture_output=True, text=True, timeout=30,
    )
    out = r.stdout
    elapsed = None
    for line in out.splitlines():
        if line.startswith("elapsed "):
            elapsed = float(line.split()[1])
    assert elapsed is not None and elapsed < 8, (
        f"phase-5 enforcement not bounded: elapsed={elapsed}, "
        f"stdout={out!r} stderr={r.stderr!r}")
    return out


@_SANDBOX_GATE
def test_phase5_under_phase4_profile_degrades_to_bounded_kill_denied(tmp_path):
    out = _run_phase5_under_profile(tmp_path, _PGRP_PROFILE)
    assert "RESULT (None, True, 'kill_denied')" in out, out


@_SANDBOX_GATE
def test_phase5_under_same_sandbox_profile_kills_for_real(tmp_path):
    out = _run_phase5_under_profile(tmp_path, _SAME_SANDBOX_PROFILE)
    assert "RESULT (None, True, 'killed')" in out, out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
