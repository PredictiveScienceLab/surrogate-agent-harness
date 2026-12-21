#!/usr/bin/env python3
"""Phase-5 environment fixes: the TMPPREFIX heredoc fix + environment_notes.md.

Root cause, proven by reproduction (2026-08-20, this branch): zsh creates its
heredoc temp file under $TMPPREFIX (default `/tmp/zsh`) — NOT under $TMPDIR,
which iar redirects into the capsule. The capsule seatbelt profile denies
writes to /tmp, so every heredoc fails with "can't create temp file for here
document: operation not permitted" (152/180 phase-4 runs, 566 occurrences).
Exporting TMPPREFIX to a writable path fixes it; the sandbox-gated test below
pins BOTH directions of that reproduction so the root-cause claim stays
checkable.

environment_notes.md is environment, not treatment (the run_context.json
precedent): emitted identically for every arm, facts only.

Run standalone: .venv/bin/python -m pytest harness/tests/test_harness_phase5_env.py -v
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness  # noqa: E402

_SANDBOX_GATE = pytest.mark.skipif(
    shutil.which("sandbox-exec") is None or shutil.which("zsh") is None
    or sys.platform != "darwin",
    reason="needs macOS sandbox-exec + zsh",
)


# ---------------------------------------------------------------------------
# _phase5_agent_env: TMPPREFIX derivation.
# ---------------------------------------------------------------------------
def test_agent_env_points_tmpprefix_at_tmpdir(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path / "captmp"))
    monkeypatch.delenv("TMPPREFIX", raising=False)
    env = harness._phase5_agent_env(tmp_path / "ws")
    assert env is not None
    assert env["TMPPREFIX"] == str(tmp_path / "captmp" / "zsh")
    # everything else inherited
    assert env["TMPDIR"] == str(tmp_path / "captmp")


def test_agent_env_falls_back_to_workspace_without_tmpdir(tmp_path, monkeypatch):
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("TMPPREFIX", raising=False)
    env = harness._phase5_agent_env(tmp_path / "ws")
    assert env is not None
    assert env["TMPPREFIX"] == str(tmp_path / "ws" / "zsh")


def test_agent_env_respects_explicit_tmpprefix(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPPREFIX", "/somewhere/zsh")
    assert harness._phase5_agent_env(tmp_path / "ws") is None  # inherit as-is


# ---------------------------------------------------------------------------
# The env actually reaches the agent process.
# ---------------------------------------------------------------------------
def test_run_agent_process_passes_env_through(tmp_path):
    out = tmp_path / "tmpprefix.txt"
    env = os.environ.copy()
    env["TMPPREFIX"] = str(tmp_path / "zsh")
    stdout_fh = open(tmp_path / "stdout.log", "w")
    stderr_fh = open(tmp_path / "stderr.log", "w")
    try:
        rc, timed_out, enforcement = harness._run_agent_process(
            ["bash", "-c", f'printf %s "$TMPPREFIX" > {out}'],
            cwd=str(tmp_path), stdout_fh=stdout_fh, stderr_fh=stderr_fh,
            timeout=30, env=env,
        )
    finally:
        stdout_fh.close()
        stderr_fh.close()
    assert (rc, timed_out) == (0, False), (rc, timed_out, enforcement)
    assert out.read_text() == str(tmp_path / "zsh")


# ---------------------------------------------------------------------------
# Root-cause reproduction, pinned (sandbox-gated): heredocs fail under a
# profile that denies /tmp writes, and the TMPPREFIX export fixes them.
# ---------------------------------------------------------------------------
_DENY_TMP_PROFILE = """\
(version 1)
(allow default)
(deny file-write* (subpath "/tmp") (subpath "/private/tmp"))
"""

_HEREDOC = "cat <<EOF\nhello-from-heredoc\nEOF\n"


@_SANDBOX_GATE
def test_zsh_heredoc_denied_without_tmpprefix_fix(tmp_path):
    profile = tmp_path / "denytmp.sb"
    profile.write_text(_DENY_TMP_PROFILE)
    env = os.environ.copy()
    env.pop("TMPPREFIX", None)   # zsh default: /tmp/zsh -> denied
    r = subprocess.run(["sandbox-exec", "-f", str(profile), "zsh", "-c", _HEREDOC],
                       capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode != 0
    assert "can't create temp file for here document" in r.stderr, r.stderr


@_SANDBOX_GATE
def test_zsh_heredoc_works_with_tmpprefix_fix(tmp_path):
    profile = tmp_path / "denytmp.sb"
    profile.write_text(_DENY_TMP_PROFILE)
    # tmp_path lives under /private/var/folders (writable in this profile) —
    # the same shape as the capsule fix: TMPPREFIX -> writable capsule TMPDIR.
    env = os.environ.copy()
    env["TMPPREFIX"] = str(tmp_path / "zsh")
    r = subprocess.run(["sandbox-exec", "-f", str(profile), "zsh", "-c", _HEREDOC],
                       capture_output=True, text=True, timeout=30, env=env)
    assert r.returncode == 0, r.stderr
    assert "hello-from-heredoc" in r.stdout


# ---------------------------------------------------------------------------
# environment_notes.md: written on demand, facts only, arm-neutral.
# ---------------------------------------------------------------------------
def test_write_environment_notes(tmp_path):
    path = harness.write_environment_notes(tmp_path)
    assert path == tmp_path / "environment_notes.md"
    assert path.read_text() == harness.ENVIRONMENT_NOTES


def test_environment_notes_content_is_factual_and_arm_neutral():
    text = harness.ENVIRONMENT_NOTES
    # The facts the phase-4 corpus showed agents burning time on:
    for fact in ("ps", "top", "kill", "TMPPREFIX",
                 "can't create temp file for here document",
                 "nice(5) failed", "run_in_background"):
        assert fact in text, f"missing environment fact: {fact!r}"
    # Arm-neutrality: no arm names, no skill references, no task advice hooks.
    lowered = text.lower()
    for forbidden in ("bare arm", "skills arm", "full arm", "surrogate",
                      "model.py", "reproduce.py", "accuracy", "budget.yaml"):
        assert forbidden not in lowered, f"treatment leak in notes: {forbidden!r}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
