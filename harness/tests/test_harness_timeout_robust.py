#!/usr/bin/env python3
"""Harness must not lose a run when the agent subprocess times out or can't be killed.

Root cause (2026-07-14, autoinjector bare#7 / skills#3): the agent produced a complete,
valid deliverable, but subprocess.run's timeout fired and its internal process.kill() hit
`PermissionError: Operation not permitted` inside the iar sandbox. That masked the
TimeoutExpired, escaped launch_claude_cli uncaught, and crashed run_benchmark before any
results.json / benchmark_summary.json was written — silently discarding a passing model.

Original fix: launch_claude_cli absorbed TimeoutExpired AND the kill-failure
PermissionError/OSError, returning partial stats (timed_out=True) so run_benchmark still
evaluates the on-disk deliverable.

2026-08-05 rework (Task 7): that fix was necessary but not sufficient — it stopped the
crash, but subprocess.run's own timeout-kill was STILL what got denied, and its
process.__exit__ still did an unbounded wait() elsewhere (see the burgers 6.75h overrun,
proven root cause in harness/tests/test_harness_process_group.py). launch_claude_cli no
longer calls subprocess.run for the agent launch at all; it calls the new bounded
`_run_agent_process` (per-pid kill-tree, every wait bounded, tolerates sandbox denial).
These tests now pin THAT seam: they patch `harness._run_agent_process` directly instead
of `subprocess.run`, and assert the `enforcement` label launch_claude_cli now returns.

Run standalone: ./.venv/bin/python -m pytest harness/tests/test_harness_timeout_robust.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness


class _FakeCompleted:
    def __init__(self, rc=0, stdout="", stderr=""):
        self.returncode = rc
        self.stdout = stdout
        self.stderr = stderr


def _patched_version_check(cmd, *a, **k):
    """Fake subprocess.run for just the `claude --version` preflight check."""
    if cmd[:2] == ["claude", "--version"]:
        return _FakeCompleted(rc=0)
    raise AssertionError(f"unexpected subprocess.run call in this test: {cmd}")


def _call(agent_process_effect):
    """Run launch_claude_cli with `claude --version` faked and _run_agent_process
    replaced by `agent_process_effect` (a callable or an exception instance to raise)."""
    ws = Path(tempfile.mkdtemp(prefix="harness-timeout-"))
    orig_run = subprocess.run
    orig_rap = harness._run_agent_process
    harness.subprocess.run = _patched_version_check

    if isinstance(agent_process_effect, BaseException):
        def fake_rap(*a, **k):
            raise agent_process_effect
    else:
        fake_rap = agent_process_effect
    harness._run_agent_process = fake_rap
    try:
        return harness.launch_claude_cli(
            case_dir=PROJECT_ROOT / "cases" / "concrete",
            workspace=ws,
            prompt_text="noop",
            model="sonnet",
            timeout=1,
            log_file=ws / "agent.log.jsonl",
        )
    finally:
        harness.subprocess.run = orig_run
        harness._run_agent_process = orig_rap


def test_kill_denied_timeout_does_not_raise():
    """_run_agent_process reports a bounded timeout it could not enforce a kill for."""
    stats = _call(lambda *a, **k: (None, True, "kill_denied"))
    assert stats["timed_out"] is True, stats
    assert stats["returncode"] is None, stats
    assert stats["enforcement"] == "kill_denied", stats


def test_launch_permissionerror_does_not_raise():
    # Defense in depth: even opening the log files / Popen itself could hit a
    # sandbox-denied syscall before _run_agent_process gets a chance to bound anything.
    stats = _call(PermissionError(1, "Operation not permitted"))
    assert stats["timed_out"] is True, stats
    assert stats["enforcement"] == "launch_failed", stats


def test_launch_oserror_does_not_raise():
    stats = _call(OSError("launch failed"))
    assert stats["timed_out"] is True, stats
    assert stats["enforcement"] == "launch_failed", stats


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
