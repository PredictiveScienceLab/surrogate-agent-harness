"""Pin the phase-6 golden-grading seams (harness/golden_grade.py, study_run --phase6).

- sequester_excludes: only cases WITH a golden_manifest.json are sequestered;
  real-data cases (concrete) keep their splits.
- build_iar_command: phase6=False renders byte-identical excludes to phase 5.
- verify_golden: a hash mismatch REFUSES to grade (never degrade).
- grade_capsule: writes the golden grade as authoritative and preserves the
  in-capsule self-check.
Run standalone: .venv/bin/python -m pytest harness/tests/test_golden_grade.py -q
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import harness.golden_grade as gg  # noqa: E402
import harness.study_run as sr     # noqa: E402


def test_sequester_only_manifest_cases():
    assert any("X_test.npy" in x for x in gg.sequester_excludes("burgers"))
    assert gg.sequester_excludes("hartmann3-surrogate") == []    # no manifest: nothing to sequester
    # (concrete was the example until 2026-11-21, when it gained a sequestered test set)
    assert gg.sequester_excludes("no-such-case") == []


def test_phase6_off_is_byte_identical_to_phase5():
    _, e5 = sr.build_iar_command("burgers", "bare", 1, "claude-opus-5", 7200, "x", phase5=True)
    _, e6 = sr.build_iar_command("burgers", "bare", 1, "claude-opus-5", 7200, "x", phase5=True, phase6=True)
    assert not any("X_test" in x for x in e5)
    assert "cases/burgers/workspace/X_test.npy" in e6
    assert e6[: len(e5)] == e5                                    # phase6 only APPENDS


def _fake_golden(tmp_path, monkeypatch, tamper=False):
    g = tmp_path / "cases" / "c" / "workspace"; g.mkdir(parents=True)
    X = np.arange(6, dtype=np.float64).reshape(3, 2); Y = np.array([1.0, 2.0, 3.0])
    np.save(g / "X_test.npy", X); np.save(g / "Y_test.npy", Y)
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    (g / "golden_manifest.json").write_text(json.dumps({"sha256": {"X_test": h(X), "Y_test": h(Y)}}))
    if tamper:
        np.save(g / "Y_test.npy", Y + 1)
    monkeypatch.setattr(gg, "REPO", tmp_path)
    return g


def test_verify_golden_refuses_on_mismatch(tmp_path, monkeypatch):
    _fake_golden(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(RuntimeError, match="GOLDEN HASH MISMATCH"):
        gg.verify_golden("c")


def test_verify_golden_ok(tmp_path, monkeypatch):
    _fake_golden(tmp_path, monkeypatch)
    assert "sha256" in gg.verify_golden("c")


def test_grade_capsule_preserves_selfcheck(tmp_path, monkeypatch):
    _fake_golden(tmp_path, monkeypatch)
    cap = tmp_path / "cap"; bench = cap / "workspace" / "bench"; ws = bench / "workspace"; ws.mkdir(parents=True)
    (ws / "model.py").write_text("def load_model(): return None\ndef predict(m, X): return X.sum(axis=1)\n")
    bench.joinpath("benchmark_summary.json").write_text(json.dumps({"passed": True, "evaluation": {"test_nrmse": 0.5}}))
    # stub the evaluator subprocess: write a canned golden result
    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps({"passed": False, "test_nrmse": 0.9}))
        class R: returncode = 0
        return R()
    monkeypatch.setattr(gg.subprocess, "run", fake_run)
    res = gg.grade_capsule(cap, "c")
    summ = json.loads(bench.joinpath("benchmark_summary.json").read_text())
    assert res["passed"] is False and summ["passed"] is False           # golden is authoritative
    assert summ["evaluation_selfcheck"] == {"test_nrmse": 0.5} and summ["passed_selfcheck"] is True
    assert summ["golden_graded"] is True and summ["evaluation"]["grader"].startswith("host-side")
    assert (cap / "golden_grade" / "workspace" / "Y_test.npy").exists()
    assert not (cap / "golden_grade" / "workspace" / "Y_test.npy").is_symlink()   # a private copy, never a link


def test_phase6_contract_wording_and_default_identity():
    from harness.deliverable_contract import contract_prompt_block as c
    assert c("/w") == c("/w", phase6=False)                      # default byte-identical
    d = c("/w", phase5=True, phase6=True)
    assert "fail loudly" in d and "SELF-CHECK" in d and "sequestered" in d
    assert "REQUIRED even when you GENERATE" not in d            # phase-5 wording swapped out


def test_build_agent_command_phase6_flag():
    a = sr.build_agent_command("branin-surrogate", "bare", "claude-opus-5", 1800, phase5=True)
    b = sr.build_agent_command("branin-surrogate", "bare", "claude-opus-5", 1800, phase5=True, phase6=True)
    assert "--phase6" not in a and "--phase6" in b and b.startswith(a[: a.index("--phase5")])


def test_harness_cli_accepts_phase6():
    import subprocess
    out = subprocess.run([sys.executable, str(REPO / "harness" / "harness.py"), "--help"],
                         capture_output=True, text=True)
    assert "--phase6" in out.stdout


def test_phase6_contract_not_forwarded_for_real_data_cases():
    a = sr.build_agent_command("hartmann3-surrogate", "bare", "claude-opus-5", 1800, phase5=True, phase6=True)
    b = sr.build_agent_command("burgers", "bare", "claude-opus-5", 1800, phase5=True, phase6=True)
    assert "--phase6" not in a and "--phase6" in b


def test_phase6_wait_env_and_notes(tmp_path):
    import harness.harness as H
    env = H._phase6_wait_env({"PATH": "/x"})
    assert env["BASH_MAX_TIMEOUT_MS"] == "1800000" and env["BASH_DEFAULT_TIMEOUT_MS"] == "300000" and env["PATH"] == "/x"
    assert H._phase6_wait_env({"BASH_MAX_TIMEOUT_MS": "7"})["BASH_MAX_TIMEOUT_MS"] == "7"   # explicit wins
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    off = H.write_environment_notes(tmp_path / "a").read_text(); on = H.write_environment_notes(tmp_path / "b", phase6_wait=True).read_text()
    assert off == H.ENVIRONMENT_NOTES and on.startswith(off) and "iar-bg" in on and "30 minutes" in on


def test_phase6_wait_flag_forwarded_for_every_case():
    for case in ("concrete", "burgers"):
        c = sr.build_agent_command(case, "bare", "claude-opus-5", 1800, phase5=True, phase6=True, phase6_wait=True)
        assert "--phase6-wait" in c
    assert "--phase6-wait" not in sr.build_agent_command("burgers", "bare", "claude-opus-5", 1800, phase5=True, phase6=True)


def test_phase6_wait_threaded_from_run_benchmark_to_agent_runner():
    """Static seam check: run_benchmark must forward phase6_wait (when set) to the
    function that applies _phase6_wait_env at agent spawn."""
    import inspect, re, harness.harness as H
    src = inspect.getsource(H); lines = src.splitlines()
    env_line = next(i for i, l in enumerate(lines) if "agent_env = _phase6_wait_env(agent_env)" in l)
    runner = next(re.match(r"def (\w+)\(", lines[i]).group(1) for i in range(env_line, -1, -1) if lines[i].startswith("def "))
    assert runner == "launch_claude_cli"
    rb = inspect.getsource(H.run_benchmark)
    assert '_p5_launch_kwargs["phase6_wait"] = True' in rb and f"{runner}(" in rb


def test_grade_capsule_records_evaluator_exit_and_stderr(tmp_path, monkeypatch):
    """A crashed evaluator (e.g. OOM-killed, exit -9) must surface its exit code and
    stderr in the recorded error — not a bare FileNotFoundError on the results file."""
    _fake_golden(tmp_path, monkeypatch)
    monkeypatch.setattr(gg, "LOCK_PATH", tmp_path / "lock")
    cap = tmp_path / "cap"; bench = cap / "workspace" / "bench"; ws = bench / "workspace"; ws.mkdir(parents=True)
    (ws / "model.py").write_text("def load_model(): return None\n")
    bench.joinpath("benchmark_summary.json").write_text(json.dumps({"passed": True, "evaluation": {"test_nrmse": 0.5}}))
    def fake_run(cmd, **kw):
        class R: returncode = -9; stdout = "loading"; stderr = "line1\nMemoryError: boom"
        return R()
    monkeypatch.setattr(gg.subprocess, "run", fake_run)
    res = gg.grade_capsule(cap, "c")
    assert res["passed"] is False
    assert "exited -9" in res["error"] and "MemoryError: boom" in res["error"]
    assert (cap / "golden_grade" / "evaluator.stderr.log").read_text().endswith("boom")
    assert (tmp_path / "lock").exists()          # grading ran under the inter-process lock


def test_stage_gives_a_private_copy_not_a_link(tmp_path):
    """A write to the staged X_test.npy (an agent's reproduce.py does this) must not reach the golden file."""
    import numpy as np
    from harness import golden_grade as G
    gold, bench, staging = tmp_path / "gold", tmp_path / "bench", tmp_path / "staging"
    gold.mkdir(), bench.mkdir()
    for n in G.GOLDEN_FILES:
        np.save(gold / n, np.arange(6.0))
        np.save(bench / n, np.zeros(3))          # the agent's own self-check arrays are not staged
    (bench / "model.py").write_text("")
    ws = G.stage(bench, gold, staging)
    for n in G.GOLDEN_FILES:
        assert not (ws / n).is_symlink() and np.array_equal(np.load(ws / n), np.arange(6.0))
        np.save(ws / n, np.ones(2))
        assert np.array_equal(np.load(gold / n), np.arange(6.0))
    assert (ws / "model.py").is_symlink()
    G.stage(bench, gold, staging)                # staging again replaces the overwritten copies
    assert np.array_equal(np.load(ws / "X_test.npy"), np.arange(6.0))
