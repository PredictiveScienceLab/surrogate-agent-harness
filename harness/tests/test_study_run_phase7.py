"""Phase-7 launcher flag: excludes, prep step, strict floor, comment stripper."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import harness.study_run as study_run
import harness.strip_case_comments as scc


def test_phase7_off_is_byte_identical():
    a = study_run.build_agent_command("branin-surrogate", "bare", "m", None, phase5=True, phase6=True, phase6_wait=True)
    assert "phase7" not in a and "strip_case_comments" not in a


def test_phase7_agent_command_adds_strip_and_flag():
    a = study_run.build_agent_command("branin-surrogate", "bare", "m", None, phase5=True, phase6=True,
                                      phase6_wait=True, phase7=True)
    assert a.endswith("--phase7")
    assert "strip_case_comments.py {workspace}/cases/branin-surrogate; python {workspace}/harness/harness.py" in a
    assert a.count("{") == a.count("{workspace}")  # iar renders with str.format


def test_phase7_excludes_analyst_files():
    ex = study_run.phase7_case_excludes("branin-surrogate")
    for f in ("pilot", "host", "analysis_baselines.yaml", "README.md", "bundle.yaml"):
        assert f"cases/branin-surrogate/{f}" in ex
    assert "cases/CASES.md" in ex and "slides" in ex
    assert "cases/branin-surrogate/expected.yaml" not in ex   # the harness reads it in the capsule


def test_strip_keeps_values_drops_comments(tmp_path):
    d = tmp_path / ".iar" / "ws" / "cases" / "c"
    d.mkdir(parents=True)
    (d / "expected.yaml").write_text("# FNO scores 0.003\nmetrics:\n  - name: nrmse\n    threshold: 0.02  # was 0.05\n")
    (tmp_path / ".iar" / "ws" / "CLAUDE.md").write_text("rules\n\n   Current state of the study (x):\n   - 161 pass\n")
    assert scc.main([str(d)]) == 0
    out = (d / "expected.yaml").read_text()
    assert "FNO" not in out and "0.05" not in out and "0.02" in out
    assert (tmp_path / ".iar" / "ws" / "CLAUDE.md").read_text() == "rules\n"


def test_strip_refuses_outside_capsule(tmp_path):
    (tmp_path / "expected.yaml").write_text("# keep\na: 1\n")
    assert scc.main([str(tmp_path)]) == 2
    assert "# keep" in (tmp_path / "expected.yaml").read_text()


def test_bundle_thresholds_match_expected():
    """bundle.yaml has no reader, but where it repeats a gate it must repeat the real one."""
    import yaml
    for b in sorted((PROJECT_ROOT / "cases").glob("*/bundle.yaml")):
        e = b.parent / "expected.yaml"
        if not e.exists():
            continue
        gates = {m["name"]: m.get("threshold") for m in (yaml.safe_load(e.read_text()) or {}).get("metrics", []) or []
                 if isinstance(m, dict) and "name" in m}
        for c in (yaml.safe_load(b.read_text()) or {}).get("correctness", []) or []:
            if "threshold" in c and c.get("field") in gates and gates[c["field"]] is not None:
                assert float(c["threshold"]) == float(gates[c["field"]]), (b.parent.name, c, gates)


def test_study_run_id_from_capsule_path():
    import re
    import harness.harness as H
    rid = H.study_run_id(Path("/x/.iar/experiments/p7-spot1-mm-bare/capsules/run-0003/workspace/bench"))
    assert rid == "p7-spot1-mm-bare-run-0003"
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", rid)
    assert H.study_run_id(Path("/tmp/nowhere")).startswith("local-")
