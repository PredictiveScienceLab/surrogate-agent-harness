#!/usr/bin/env python3
"""run_benchmark retries the agent on a TRANSIENT provider error with no deliverable.

The Azure Foundry proxy intermittently drops long streaming sessions ("stream idle
timeout" etc.), which killed ~half of an un-retried PDE pilot. run_benchmark must re-run
a transient-failed agent (up to 3 attempts) — but NOT retry a clean end, a non-transient
failure, or a drop that still left a model.py.

Run standalone: ./.venv/bin/python harness/tests/test_harness_retry.py
"""
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness


def _run(results, *, write_model_on_attempt=None):
    """Run run_benchmark with launch_claude_cli + run_evaluation stubbed. Saves the real
    functions FIRST and restores them in finally, so no stub leaks into other tests."""
    orig_l, orig_e = harness.launch_claude_cli, harness.run_evaluation
    calls = {"n": 0}

    def fake_launch(*, case_dir, workspace, prompt_text, model, timeout, log_file):
        calls["n"] += 1
        if write_model_on_attempt and calls["n"] == write_model_on_attempt:
            (workspace / "workspace").mkdir(parents=True, exist_ok=True)
            (workspace / "workspace" / "model.py").write_text("# model\n")
        return results[min(calls["n"] - 1, len(results) - 1)]

    ws = Path(tempfile.mkdtemp(prefix="retry-test-"))
    (ws / "workspace").mkdir(parents=True, exist_ok=True)
    harness.launch_claude_cli = fake_launch
    harness.run_evaluation = lambda ws_, cd, **k: {"passed": False, "stub_eval": True}
    try:
        summary = harness.run_benchmark(
            case_dir=PROJECT_ROOT / "cases" / "concrete",
            workspace=ws, arm="bare", model="sonnet", timeout=5)
    finally:
        harness.launch_claude_cli, harness.run_evaluation = orig_l, orig_e
    return calls["n"], summary


def test_retries_on_transient_then_gives_up():
    n, _ = _run([{"api_error": "API Error: Stream idle timeout - no chunks received"}])
    assert n == 3, f"expected 3 attempts (2 retries), got {n}"


def test_no_retry_on_clean_end():
    n, _ = _run([{"api_error": None, "num_turns": 20}])
    assert n == 1, f"clean end must not retry, got {n} attempts"


def test_no_retry_when_model_produced():
    # transient error but a model.py was left → evaluate it, don't retry
    n, _ = _run([{"api_error": "connection closed mid-response"}], write_model_on_attempt=1)
    assert n == 1, f"deliverable present → no retry, got {n}"


def test_stops_retrying_once_a_later_attempt_succeeds():
    n, _ = _run([{"api_error": "stalled mid-stream"}, {"api_error": None, "num_turns": 12}])
    assert n == 2, f"should stop after the clean attempt 2, got {n}"


def test_no_retry_on_wall_clock_timeout():
    # Python's TimeoutExpired renders as "…timed out after N seconds". A run that
    # exceeded its session limit is a REAL failure, not provider flakiness — retrying
    # it grants up to 3x the nominal budget (design addendum A, 2026-08-05).
    n, _ = _run([{"error": "agent launch failed: TimeoutExpired: "
                           "Command 'claude' timed out after 3600 seconds"}])
    assert n == 1, f"wall-clock timeout must not retry, got {n} attempts"


def test_still_retries_on_provider_stream_timeout():
    # Provider timeouts are detected by their OWN markers, which must keep retrying.
    n, _ = _run([{"api_error": "stream idle timeout"}])
    assert n == 3, f"provider stream timeout should retry, got {n}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")


def test_retries_on_connection_reset():
    # Phase 7 (2026-11-23): the CLI gives up after ten connection-level retries with this message.
    n, _ = _run([{"api_error": "API Error: Connection dropped (ECONNRESET)"}, {"api_error": None, "num_turns": 9}])
    assert n == 2, f"a dropped connection with no model must retry, got {n}"
    n, _ = _run([{"api_error": "API Error: Connection dropped (ECONNRESET)"}], write_model_on_attempt=1)
    assert n == 1, f"a dropped connection after a model was written is graded as it stands, got {n}"
