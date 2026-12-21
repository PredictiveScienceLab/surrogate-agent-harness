#!/usr/bin/env python3
"""Pin the study-safety-critical --timeout omission seam in harness/study_run.py.

Session-budget design (notes/131-session-budget-design.md,
"Compatibility and study safety"): study_run.py --timeout now defaults to None, so
the flag is OMITTED from the rendered harness command and harness/harness.py's own
resolve_session_limit() resolves the per-case budget.yaml session.max_seconds
(source="budget"). An explicit --timeout N must still win (source="cli") and render
literally, reproducing the old uniform behavior exactly. This is the seam that
determines whether default study invocations get per-case budgets (deliberate,
2026-08-05) or a uniform hour (the old, now-stale premise) — a regression here
silently reverts the whole design's practical effect. Pin it directly.

Run standalone: .venv/bin/python harness/tests/test_study_run_timeout.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import harness.study_run as study_run   # import-only; must not execute main()


def test_build_agent_command_timeout_none_omits_flag():
    cmd = study_run.build_agent_command("branin-surrogate", "bare", "sonnet", None)
    assert "--timeout" not in cmd, cmd


def test_build_agent_command_timeout_int_renders_flag():
    cmd = study_run.build_agent_command("branin-surrogate", "bare", "sonnet", 1800)
    assert "--timeout 1800" in cmd, cmd


def test_build_agent_command_shape_preserved():
    """Other numeric formatting (--sim-budget) and the builder's basic shape stay intact."""
    cmd = study_run.build_agent_command("branin-surrogate", "full", "sonnet", 1800,
                                        sim_budget=500)
    assert "--case" in cmd
    assert "--arm" in cmd
    assert "--sim-budget 500" in cmd
    assert "--timeout 1800" in cmd


def test_build_agent_command_sim_budget_none_omits_flag():
    cmd = study_run.build_agent_command("branin-surrogate", "bare", "sonnet", None,
                                        sim_budget=None)
    assert "--sim-budget" not in cmd, cmd


def test_build_iar_command_timeout_none_omits_flag_in_rendered_agent_command():
    cmd, _excludes = study_run.build_iar_command(
        "branin-surrogate", "bare", 1, "sonnet", None, "test-experiment")
    idx = cmd.index("--agent-command")
    agent_cmd = cmd[idx + 1]
    assert "--timeout" not in agent_cmd, agent_cmd
    assert "--case" in agent_cmd
    assert "--arm" in agent_cmd


def test_build_iar_command_timeout_int_renders_flag_in_rendered_agent_command():
    cmd, _excludes = study_run.build_iar_command(
        "branin-surrogate", "bare", 1, "sonnet", 1800, "test-experiment")
    idx = cmd.index("--agent-command")
    agent_cmd = cmd[idx + 1]
    assert "--timeout 1800" in agent_cmd, agent_cmd


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")


# --- resolve_auth: uncapped worst-case estimate (2026-08-05) -------------------

def _auth(mode, runs, timeout, *, remaining, foundry):
    import harness.study_run as sr
    orig_rem, orig_fc = sr._subscription_token_remaining_s, sr._foundry_configured
    orig_fm = sr._foundry_mode
    sr._subscription_token_remaining_s = lambda: remaining
    sr._foundry_configured = lambda: foundry
    sr._foundry_mode = lambda: False
    try:
        return sr.resolve_auth(mode, runs, timeout, verbose=False)
    finally:
        sr._subscription_token_remaining_s = orig_rem
        sr._foundry_configured = orig_fc
        sr._foundry_mode = orig_fm


def test_auto_need_uses_full_timeout_not_900_cap():
    # 7h cell vs 1h of token: with the old min(timeout,900) cap need was ~25min
    # and subscription would be (fatally) chosen. Now it must STOP (no foundry).
    import pytest
    with pytest.raises(SystemExit) as e:
        _auth("auto", 1, 25200, remaining=3600, foundry=False)
    assert e.value.code == 2


def test_auto_switches_to_foundry_when_token_short():
    assert _auth("auto", 1, 25200, remaining=3600, foundry=True) is True


def test_auto_subscription_when_token_covers():
    assert _auth("auto", 1, 1800, remaining=8 * 3600, foundry=False) is False
