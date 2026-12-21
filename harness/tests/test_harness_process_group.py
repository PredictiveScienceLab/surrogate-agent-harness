#!/usr/bin/env python3
"""Session enforcement must be BOUNDED even when the sandbox denies kill signals.

Proven root cause (2026-08-05, burgers run: 6.75h under --timeout 3600, artifact +
sandboxed repro): subprocess.run(timeout=3600) raised TimeoutExpired ON TIME, but
its internal cleanup calls process.kill() — inside the iar seatbelt sandbox
(profile: `(allow signal (target self))`, i.e. signals to self ONLY) that kill
raised PermissionError, which REPLACED the TimeoutExpired exception. That
PermissionError propagated out of `with Popen(...) as process:`, whose __exit__
calls an UNBOUNDED `self.wait()` — so the harness blocked until the agent exited
on its own, 24282s later. Reproduced in miniature below: under `sandbox-exec`
with that profile, `subprocess.run(["bash","-c","sleep 8"], stderr=PIPE,
timeout=1)` returns PermissionError after the full 8.0s, not after 1s.

The fix (harness/harness.py): `_run_agent_process` never uses subprocess.run's
built-in timeout-kill; it does its own bounded `proc.wait(timeout=...)`, then
`_kill_agent_tree` — a per-pid kill (never killpg/start_new_session, since the
sandbox profile only allows signals within our OWN process group, so the agent
must stay in it) with every wait explicitly bounded. When the sandbox denies the
kill, enforcement is recorded as "kill_denied" and the function returns anyway,
on time — the caller grades the run AT THE DEADLINE regardless of whether the
underlying process could actually be killed.

These tests pin that bounded replacement. Tests 1 and 4/5 require macOS
`sandbox-exec` (gated via skipif) since they exercise the actual denied-signal
mechanism; tests 2/3/6 run anywhere and exercise the kill-tree logic directly.

2026-08-05 review fix (C1): an earlier version of `_kill_agent_tree`'s orphan
fallback matched on process-group membership alone (pgid == the agent's pgid,
minus only our own ancestor chain). Since the agent shares the HARNESS's own
process group by construction, that fallback could kill bystanders sharing the
same group — proven empirically: with the agent leader still alive, it swept
up an unrelated sibling tree and SIGTERMed it. Concretely, this could be
observed by piping the test run through another process and watching that
process die collaterally:
    .venv/bin/python -m pytest harness/tests/test_harness_process_group.py -q | cat; echo EXIT=$?
which used to print a nonzero exit (the sweep killed `cat`, part of the same
pgid) instead of EXIT=0. The fix narrows the orphan sweep to require ALL of:
same pgid, ppid==1 (actually reparented, not just "some live-parented sibling
in our group"), not present in a `pre_launch` snapshot taken before the agent
was even started, and not in our ancestor chain — see `_kill_agent_tree`'s
docstring in harness/harness.py. This module's tests are re-run through that
exact `| cat; echo EXIT=$?` pipeline as part of the standard verification for
this file (see notes in the task's report); EXIT=0 is required.

2026-08-05 review fix round 2 (NEW-1, NEW-2): the C1 fix above introduced two
further defects, both fixed in the same pass and pinned by tests below.
NEW-1: `had_extra` was derived from raw target-set SIZE, which counts
`known_descendants` pids retained from earlier poll slices even after they
died naturally mid-session — every real multi-slice clean exit was being
mislabeled "killed" (no signal ever sent). Fixed by deriving `had_extra` from
targets that are actually ALIVE at `_kill_agent_tree` entry.
NEW-2: `known_descendants` was never pruned, so a long-dead pid's number
could get reused by an unrelated process on this shared box and be signaled
blindly at the deadline (C1's bystander-kill class, now merely
probabilistic). Fixed by pruning to "alive in this slice's snapshot" once per
poll slice in `_run_agent_process`, plus an independent pgid re-check on
every `known_descendants` pid inside `_kill_agent_tree` at kill time.

Run standalone: .venv/bin/python -m pytest harness/tests/test_harness_process_group.py -v
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness  # noqa: E402

_SANDBOX_GATE = pytest.mark.skipif(
    shutil.which("sandbox-exec") is None or sys.platform != "darwin",
    reason="needs macOS sandbox-exec",
)

_DENY_PROFILE = "(version 1)\n(allow default)\n(deny signal)\n(allow signal (target self))\n"
_PGRP_PROFILE = (
    "(version 1)\n(allow default)\n(deny signal)\n"
    "(allow signal (target self))\n(allow signal (target pgrp))\n"
)


def _write_profile(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "deny.sb"
    p.write_text(text)
    return p


def _open_pair(tmp_path: Path):
    stdout_fh = open(tmp_path / "stdout.log", "w")
    stderr_fh = open(tmp_path / "stderr.log", "w")
    return stdout_fh, stderr_fh


# ---------------------------------------------------------------------------
# Test 1: the TRUE repro — documents WHY the harness must not use
# subprocess.run's own timeout+kill under this sandbox profile.
# ---------------------------------------------------------------------------
@_SANDBOX_GATE
def test_repro_sandboxed_kill_denial_overruns_subprocess_run(tmp_path):
    profile = _write_profile(tmp_path, _DENY_PROFILE)
    inner = (
        "import subprocess, time, sys\n"
        "t0 = time.monotonic()\n"
        "try:\n"
        "    subprocess.run(['bash', '-c', 'sleep 8'], stderr=subprocess.PIPE, timeout=1)\n"
        "    print('NO_EXCEPTION')\n"
        "except Exception as e:\n"
        "    print(type(e).__name__)\n"
        "print('elapsed', time.monotonic() - t0)\n"
    )
    result = subprocess.run(
        ["sandbox-exec", "-f", str(profile), "python3", "-c", inner],
        capture_output=True, text=True, timeout=30,
    )
    out = result.stdout
    assert "PermissionError" in out, f"stdout={out!r} stderr={result.stderr!r}"
    elapsed = None
    for line in out.splitlines():
        if line.startswith("elapsed "):
            elapsed = float(line.split()[1])
    assert elapsed is not None and elapsed >= 7, (
        f"expected subprocess.run's masked-timeout kill to overrun to ~8s, got "
        f"elapsed={elapsed}, stdout={out!r}")


# ---------------------------------------------------------------------------
# Test 2: unsandboxed — a background-holder tree is bounded by the timeout.
# ---------------------------------------------------------------------------
def test_group_kill_bounds_the_timeout(tmp_path):
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", "sleep 8 & sleep 30"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=1, term_grace_seconds=1,
        )
    finally:
        stdout_fh.close()
        stderr_fh.close()
    wall = time.monotonic() - t0
    assert (rc, timed_out, enforcement) == (None, True, "killed"), (rc, timed_out, enforcement)
    assert wall < 5, f"wall={wall:.2f}s"


# ---------------------------------------------------------------------------
# Test 2b (C1 regression): a bystander sharing our process group — the exact
# shape of pytest's own worker, or a `cat` in a piped invocation — must
# survive the kill even though the agent we DO want dead shares that pgid.
# ---------------------------------------------------------------------------
def test_bystander_in_same_pgid_survives_the_kill(tmp_path):
    bystander_pid_file = tmp_path / "bystander.pid"
    bystander = subprocess.Popen(
        ["bash", "-c", f"echo $$ > {bystander_pid_file}; sleep 30"])
    try:
        time.sleep(0.3)
        bystander_pid = int(bystander_pid_file.read_text().strip())
        assert bystander_pid == bystander.pid

        stdout_fh, stderr_fh = _open_pair(tmp_path)
        try:
            rc, timed_out, enforcement = harness._run_agent_process(
                ["bash", "-c", "sleep 8 & sleep 30"],
                cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
                timeout=1, term_grace_seconds=1,
            )
        finally:
            stdout_fh.close()
            stderr_fh.close()
        assert (rc, timed_out, enforcement) == (None, True, "killed"), (
            rc, timed_out, enforcement)

        # The bystander pre-existed the agent (same pgid, unrelated process
        # tree) and must be untouched.
        assert bystander.poll() is None, "bystander was killed — C1 regression"
        os.kill(bystander_pid, 0)  # raises ProcessLookupError if it was killed
    finally:
        # bash may have forked (rather than exec'd) for the trailing `sleep
        # 30`, so bystander.kill() alone can leave that grandchild orphaned;
        # use the real kill-tree (safe here — the ppid tree still resolves it
        # since `bystander` hasn't exited yet) to actually clean up.
        harness._kill_agent_tree(bystander, term_grace_seconds=2)


# ---------------------------------------------------------------------------
# Test 2c (NEW-1 regression): a clean multi-slice exit must be labeled
# honestly — no signal was ever sent, so it must NOT read "killed".
# ---------------------------------------------------------------------------
def test_clean_multislice_exit_is_not_mislabeled_killed(tmp_path):
    """bash runs `sleep 6; exit 0` under timeout=60 with 5s poll slices: the
    leader survives past one slice boundary (so `known_descendants` gets
    populated with the `sleep 6` child from that slice's snapshot), then
    exits cleanly on its own with no signal ever sent. Before the NEW-1 fix,
    `had_extra` was derived from raw target-set size (which still contained
    the now-dead `sleep 6` pid retained in `known_descendants`), so this was
    mislabeled "killed". It must be "clean_exit" (or at minimum NOT "killed",
    since the label is what's asserted against — "clean_exit" is the exact,
    honest answer here)."""
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", "sleep 6; exit 0"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=60,
        )
    finally:
        stdout_fh.close()
        stderr_fh.close()
    wall = time.monotonic() - t0
    assert (rc, timed_out, enforcement) == (0, False, "clean_exit"), (
        rc, timed_out, enforcement)
    assert wall < 10, f"wall={wall:.2f}s"


# ---------------------------------------------------------------------------
# Test 2d (NEW-2 regression): a short-lived child that dies naturally mid-
# session must be pruned, not retained and blindly signaled at the deadline.
# ---------------------------------------------------------------------------
def test_dead_child_is_pruned_not_retained(tmp_path):
    """A background child dies at ~1s while the leader keeps running past a
    5s slice boundary (`sleep 6` in the foreground), then the leader exits
    cleanly. `known_descendants` picks up both pids from the mid-flight
    snapshot; by the time `_kill_agent_tree` runs, the leader has already
    reaped both children on its own. The dead child's pid must not still be
    "known" at kill time (no signal needed, nothing to hit even if that pid
    got reused) — asserted indirectly via the enforcement label, per the
    task's own note that direct assertion of the pruning is impractical."""
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", "sleep 1 & sleep 6; exit 0"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=60,
        )
    finally:
        stdout_fh.close()
        stderr_fh.close()
    wall = time.monotonic() - t0
    assert (rc, timed_out, enforcement) == (0, False, "clean_exit"), (
        rc, timed_out, enforcement)
    assert wall < 10, f"wall={wall:.2f}s"


# ---------------------------------------------------------------------------
# Test 3: voluntary exit still reaps a backgrounded orphan promptly.
# ---------------------------------------------------------------------------
def test_voluntary_exit_reaps_orphans_promptly(tmp_path):
    gc_pid_file = tmp_path / "gc.pid"
    stdout_fh, stderr_fh = _open_pair(tmp_path)
    t0 = time.monotonic()
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f"sleep 60 & echo $! > {gc_pid_file}; exit 0"],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=30,
        )
    finally:
        stdout_fh.close()
        stderr_fh.close()
    wall = time.monotonic() - t0
    assert (rc, timed_out, enforcement) == (0, False, "killed"), (rc, timed_out, enforcement)
    assert wall < 5, f"wall={wall:.2f}s"

    gc_pid = int(gc_pid_file.read_text().strip())
    deadline = time.monotonic() + 0.5
    dead = False
    while time.monotonic() < deadline:
        try:
            os.kill(gc_pid, 0)
        except ProcessLookupError:
            dead = True
            break
        time.sleep(0.02)
    assert dead, f"grandchild pid {gc_pid} was not reaped within 0.5s"


# ---------------------------------------------------------------------------
# Test 4 (KEY regression test): sandboxed kill denial is still bounded.
# ---------------------------------------------------------------------------
@_SANDBOX_GATE
def test_sandboxed_kill_denied_is_still_bounded(tmp_path):
    profile = _write_profile(tmp_path, _DENY_PROFILE)
    inner_path = tmp_path / "inner_denied.py"
    inner_path.write_text(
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
        ")\n"
        "elapsed = time.monotonic() - t0\n"
        "print('RESULT', result)\n"
        "print('elapsed', elapsed)\n"
    )
    result = subprocess.run(
        ["sandbox-exec", "-f", str(profile), sys.executable, str(inner_path)],
        capture_output=True, text=True, timeout=30,
    )
    out = result.stdout
    assert "RESULT (None, True, 'kill_denied')" in out, f"stdout={out!r} stderr={result.stderr!r}"
    elapsed = None
    for line in out.splitlines():
        if line.startswith("elapsed "):
            elapsed = float(line.split()[1])
    assert elapsed is not None and elapsed < 5, f"elapsed={elapsed}, stdout={out!r}"


# ---------------------------------------------------------------------------
# Test 5: pins the recommended iar profile change — `(allow signal (target
# pgrp))` makes the kill real.
# ---------------------------------------------------------------------------
@_SANDBOX_GATE
def test_sandboxed_pgrp_profile_allows_real_kill(tmp_path):
    profile = _write_profile(tmp_path, _PGRP_PROFILE)
    inner_path = tmp_path / "inner_pgrp.py"
    inner_path.write_text(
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
        ")\n"
        "elapsed = time.monotonic() - t0\n"
        "print('RESULT', result)\n"
        "print('elapsed', elapsed)\n"
    )
    result = subprocess.run(
        ["sandbox-exec", "-f", str(profile), sys.executable, str(inner_path)],
        capture_output=True, text=True, timeout=30,
    )
    out = result.stdout
    assert "RESULT (None, True, 'killed')" in out, f"stdout={out!r} stderr={result.stderr!r}"
    elapsed = None
    for line in out.splitlines():
        if line.startswith("elapsed "):
            elapsed = float(line.split()[1])
    assert elapsed is not None and elapsed < 5, f"elapsed={elapsed}, stdout={out!r}"


# ---------------------------------------------------------------------------
# Test 6: _list_descendants finds grandchildren.
# ---------------------------------------------------------------------------
def test_list_descendants_finds_grandchildren(tmp_path):
    """Pins the ppid-tree walk against the SPECIFIC child pids bash reports,
    not just "something non-empty" — so a bug that returns unrelated pids
    (e.g. an over-broad process-group sweep, see the C1 fix note above) would
    be caught here even though it happens to be non-empty."""
    bg_pid_file = tmp_path / "bg.pid"
    fg_pid_file = tmp_path / "fg.pid"
    p = subprocess.Popen(
        ["bash", "-c",
         f"sleep 30 & echo $! > {bg_pid_file}; sleep 30 & echo $! > {fg_pid_file}; wait"])
    try:
        time.sleep(0.3)
        descendants = set(harness._list_descendants(p.pid))
        bg_pid = int(bg_pid_file.read_text().strip())
        fg_pid = int(fg_pid_file.read_text().strip())
        assert bg_pid in descendants, (bg_pid, descendants)
        assert fg_pid in descendants, (fg_pid, descendants)
    finally:
        harness._kill_agent_tree(p, term_grace_seconds=2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
