#!/usr/bin/env python3
"""Phase-5 flags are provably DEFAULT-OFF at every seam a phase-4 rerun touches.

The phase-5 branch's hard constraint: with no phase-5 flag, prompt text, launch
mechanics, emitted artifacts, and benchmark_summary.json must be bit-identical
to phase 4 — `main` reruns must not change. These tests pin that at the
run_benchmark level (stubbed launch/eval, borrowed from test_harness_retry),
at the deliverable-contract level (golden text), and at the study_run
command-rendering level.

Run standalone: .venv/bin/python -m pytest harness/tests/test_harness_phase5_defaults.py -v
"""
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.harness as harness  # noqa: E402
import harness.study_run as study_run  # noqa: E402
from harness.deliverable_contract import contract_prompt_block  # noqa: E402


def _run_benchmark_stubbed(**phase5_flags):
    """run_benchmark with launch_claude_cli + run_evaluation stubbed; captures
    the prompt the agent would have received. Restores the real functions in
    finally so no stub leaks into other tests."""
    orig_l, orig_e = harness.launch_claude_cli, harness.run_evaluation
    seen = {}

    def fake_launch(*, case_dir, workspace, prompt_text, model, timeout,
                    log_file, **kw):
        seen["prompt"] = prompt_text
        seen["launch_kwargs"] = kw
        return {"returncode": 0, "duration_sec": 0.1, "cost_usd": None,
                "num_turns": 1, "api_error": None}

    def fake_eval(ws, cd, **kw):
        seen["eval_kwargs"] = kw
        return {"passed": True, "stub_eval": True}

    ws = Path(tempfile.mkdtemp(prefix="phase5-defaults-"))
    (ws / "workspace").mkdir(parents=True, exist_ok=True)
    harness.launch_claude_cli = fake_launch
    harness.run_evaluation = fake_eval
    try:
        summary = harness.run_benchmark(
            case_dir=PROJECT_ROOT / "cases" / "concrete",
            workspace=ws, arm="bare", model="sonnet", timeout=5, **phase5_flags)
    finally:
        harness.launch_claude_cli, harness.run_evaluation = orig_l, orig_e
    return ws, summary, seen


# ---------------------------------------------------------------------------
# Default path: NOTHING phase-5 appears anywhere.
# ---------------------------------------------------------------------------
def test_default_run_emits_no_phase5_artifacts():
    ws, summary, seen = _run_benchmark_stubbed()
    assert "phase5" not in summary, sorted(summary)
    assert set(summary) == {"case", "workspace", "agent_name", "skill", "arm",
                            "sim_budget", "model", "agent", "evaluation",
                            "passed", "session", "late_write"}, sorted(summary)
    assert not (ws / "environment_notes.md").exists()
    assert seen["launch_kwargs"] == {}, seen["launch_kwargs"]  # no phase5 kwargs
    assert seen["eval_kwargs"] == {}, seen["eval_kwargs"]      # no unbuffered=
    assert "Environment notes" not in seen["prompt"]
    # phase-4 contract wording, not the phase-5 one
    assert "Cold-replay grades the run by executing this and re-checking the gate" \
        in seen["prompt"]
    assert "FRESH COPY" not in seen["prompt"]


def test_all_phase5_flags_flow_through():
    ws, summary, seen = _run_benchmark_stubbed(
        phase5_kill=True, phase5_env=True, phase5_contract=True)
    p5 = summary["phase5"]
    assert p5["kill"] and p5["env"] and p5["contract"]
    # pre-eval sweep ran and found nothing referencing this fresh workspace
    assert p5["pre_eval_sweep"]["found"] == [], p5["pre_eval_sweep"]
    assert p5["pre_eval_sweep"]["survived"] == [], p5["pre_eval_sweep"]
    assert (ws / "environment_notes.md").read_text() == harness.ENVIRONMENT_NOTES
    assert p5["environment_notes"] == str(ws / "environment_notes.md")
    assert seen["launch_kwargs"] == {"phase5_kill": True, "phase5_env": True}
    assert seen["eval_kwargs"] == {"unbuffered": True}
    assert f"{ws}/environment_notes.md" in seen["prompt"]
    assert "FRESH COPY" in seen["prompt"]
    assert "Do NOT execute reproduce.py" in seen["prompt"]


def test_env_flag_alone_does_not_arm_kill_or_contract():
    ws, summary, seen = _run_benchmark_stubbed(phase5_env=True)
    p5 = summary["phase5"]
    assert (p5["kill"], p5["env"], p5["contract"]) == (False, True, False)
    assert p5["pre_eval_sweep"] is None
    assert seen["launch_kwargs"] == {"phase5_env": True}
    assert seen["eval_kwargs"] == {}
    assert "FRESH COPY" not in seen["prompt"]
    assert (ws / "environment_notes.md").exists()


# ---------------------------------------------------------------------------
# Contract text: default is byte-identical to the phase-4 golden wording; the
# phase-5 variant changes ONLY the reproduce.py bullet.
# ---------------------------------------------------------------------------
_GOLDEN_P4_REPRODUCE_BULLET = """\
- Write `reproduce.py` at /tmp/wsX/workspace/reproduce.py — a from-scratch rebuild entrypoint.
  Run as `python reproduce.py` (NO arguments) with cwd /tmp/wsX/workspace/, it MUST: (1) regenerate
  or reload the training data, respecting the case's simulation budget; (2) retrain the model
  from scratch; (3) rewrite exactly the artifacts that load_model() reads, so a subsequent
  load_model()+predict() reflects the freshly retrained model. It must NOT rely on the
  already-trained model files (it rebuilds them), and must NOT call the simulator from
  model.py/predict at evaluation time. This is your own build wrapped as a runnable script —
  whatever data-collection and training code you wrote, `reproduce.py` reruns it end to end.
  Cold-replay grades the run by executing this and re-checking the gate; fresh training
  randomness is fine (no bit-identical retrain required)."""


def test_contract_default_matches_phase4_golden_bullet():
    block = contract_prompt_block("/tmp/wsX")
    assert _GOLDEN_P4_REPRODUCE_BULLET in block, (
        "default contract text drifted from the phase-4 golden wording — a "
        "phase-4 rerun would no longer emit byte-identical prompts")


def test_contract_phase5_changes_only_the_reproduce_bullet():
    default = contract_prompt_block("/tmp/wsX")
    p5 = contract_prompt_block("/tmp/wsX", phase5=True)
    anchor = "- Write `reproduce.py`"
    tail_anchor = "- Do NOT compute metrics"
    d_pre, d_rest = default.split(anchor, 1)
    p_pre, p_rest = p5.split(anchor, 1)
    assert d_pre == p_pre, "phase-5 contract altered text BEFORE the reproduce bullet"
    d_tail = d_rest.split(tail_anchor, 1)[1]
    p_tail = p_rest.split(tail_anchor, 1)[1]
    assert d_tail == p_tail, "phase-5 contract altered text AFTER the reproduce bullet"
    assert "FRESH COPY" in p5 and "FRESH COPY" not in default


# ---------------------------------------------------------------------------
# study_run: the rendered agent command only ever changes when asked to.
# ---------------------------------------------------------------------------
def test_build_agent_command_default_omits_phase5():
    cmd = study_run.build_agent_command("branin-surrogate", "bare", "sonnet", None)
    assert "--phase5" not in cmd, cmd


def test_build_agent_command_phase5_appends_flag():
    cmd = study_run.build_agent_command("branin-surrogate", "bare", "sonnet", None,
                                        phase5=True)
    assert cmd.endswith(" --phase5"), cmd


def test_build_iar_command_passes_phase5_through():
    for phase5, expect in ((False, False), (True, True)):
        cmd, _ = study_run.build_iar_command(
            "branin-surrogate", "bare", 1, "sonnet", None, "test-experiment",
            phase5=phase5)
        agent_cmd = cmd[cmd.index("--agent-command") + 1]
        assert ("--phase5" in agent_cmd) is expect, agent_cmd


# ---------------------------------------------------------------------------
# The evaluator timeout is the same named number phase 4 enforced.
# ---------------------------------------------------------------------------
def test_eval_timeout_constant_pinned():
    assert harness.EVAL_TIMEOUT_SECONDS == 1800


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
