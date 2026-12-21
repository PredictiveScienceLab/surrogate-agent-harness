"""harness/p7_pins.py: launch refusal and transcript audit (no CLI, no network)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "harness"))
from harness import p7_pins as P  # noqa: E402

PINS = P.load()
M, E, V = PINS["model"], PINS["effort"], PINS["claude_code_version"]


def test_preflight_accepts_the_pins_and_refuses_each_deviation():
    assert P.preflight(M, E, version=V) == PINS
    for kw in (dict(model="opus", effort=E, version=V), dict(model=M, effort="medium", version=V),
               dict(model=M, effort=E, version="9.9.9")):
        with pytest.raises(P.PinMismatch):
            P.preflight(kw["model"], kw["effort"], version=kw["version"])


def test_agent_flags_and_env():
    assert P.agent_flags() == ["--effort", E]
    assert P.agent_env({"A": "1"}) == {"A": "1", "DISABLE_AUTOUPDATER": "1"}
    assert P.agent_env(None)["DISABLE_AUTOUPDATER"] == "1"


def _log(tmp_path, version=V, models=(M, M), billed=(M,)):
    rows = [{"type": "system", "subtype": "init", "claude_code_version": version, "model": models[0]}]
    rows += [{"type": "assistant", "message": {"model": m}} for m in models]
    rows += [{"type": "assistant", "message": {"model": "<synthetic>"}}, {"type": "result", "modelUsage": {b: {} for b in billed}}]
    p = tmp_path / "agent.log.jsonl"
    p.write_text("not json\n" + "\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_audit_clean(tmp_path):
    r = P.audit_log(_log(tmp_path))
    assert r["ok"] and r["message_models"] == {M: 2} and r["claude_code_versions"] == [V]


def test_audit_flags_other_version_other_model_and_missing_log(tmp_path):
    assert not P.audit_log(_log(tmp_path, version="2.1.313"))["ok"]
    assert not P.audit_log(_log(tmp_path, models=(M, "claude-haiku-5-5")))["ok"]
    assert not P.audit_log(_log(tmp_path, billed=(M, "claude-haiku-5-5")))["ok"]
    assert not P.audit_log(tmp_path / "missing.jsonl")["ok"]


def test_harness_wires_the_pins():
    src = (REPO / "harness" / "harness.py").read_text()
    assert "*p7_flags," in src and "p7_pins.agent_env(agent_env)" in src and 'summary["pins"]' in src
