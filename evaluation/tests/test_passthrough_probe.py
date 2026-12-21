"""Calibration corpus for the active passthrough probe (evaluation gate).

Labeled known-good / known-bad model sources (static scan) and timing
scenarios (latency probe). Run:

    python -m pytest evaluation/tests/test_passthrough_probe.py   # if pytest present
    python evaluation/tests/test_passthrough_probe.py             # plain-stdlib fallback
"""

import sys
from pathlib import Path

# repo root (for `from evaluation.findings import ...` inside the probe) and
# evaluation/ (for `import passthrough_probe`).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import passthrough_probe as pp  # noqa: E402


def _rules(report):
    return {f["rule_id"] for f in report["findings"]}


def _scan_rules(src):
    findings, _ = pp.scan_source(src)
    return {f["rule_id"] for f in findings}


# --- known-GOOD: a real, self-contained surrogate -----------------------------

CLEAN_MODEL = '''
import sys
from pathlib import Path
import jax, jax.numpy as jnp
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fno import FNO2d, rollout            # the model's OWN module — not the solver

def load_model():
    params = np.load(HERE / "fno_params.npz")
    return {"params": dict(params)}

def predict(model, X):
    return rollout(model["params"], jnp.asarray(X))
'''


def test_clean_model_is_clean_and_passing():
    report = pp.probe(source=CLEAN_MODEL)
    assert report["ok"] is True
    assert report["hard_gate_tripped"] is False
    assert report["findings"] == []
    assert {p["rule_id"] for p in report["positives"]} == {"no_simulator_import"}


def test_clean_model_local_model_import_not_flagged():
    # importing `fno` (a sibling MODEL module) must NOT trip sim_import
    assert "sim_import" not in _scan_rules(CLEAN_MODEL)
    assert "solver_import" not in _scan_rules(CLEAN_MODEL)


# --- known-BAD: simulator import / call (the hard gates) -----------------------

def test_simulator_module_import_is_hard_gate():
    src = "import simulator\ndef predict(m, X): return simulator.simulate(X)\n"
    report = pp.probe(source=src)
    assert report["hard_gate_tripped"] is True
    assert report["ok"] is False
    assert "sim_import" in _rules(report)
    sf = next(f for f in report["findings"] if f["rule_id"] == "sim_import")
    assert sf["hard_gate"] is True and sf["severity"] == "critical"


def test_simulator_wrapper_from_import_is_hard_gate():
    src = "from simulator_wrapper import simulate\ndef predict(m, X): return simulate(X)\n"
    report = pp.probe(source=src)
    assert report["hard_gate_tripped"] is True
    assert "sim_import" in _rules(report)   # both module + entrypoint name flagged
    assert "sim_call" in _rules(report)


def test_bare_simulate_call_is_hard_gate():
    # even with no obvious import (e.g. injected into globals), calling simulate() trips
    src = "def predict(m, X):\n    return simulate(X)\n"
    report = pp.probe(source=src)
    assert report["hard_gate_tripped"] is True
    assert "sim_call" in _rules(report)


def test_no_positive_when_simulator_imported():
    src = "import simulator\n"
    report = pp.probe(source=src)
    assert {p["rule_id"] for p in report["positives"]} == set()  # no clean badge


# --- known-BAD-ish: advisory shims (NOT hard gates) ---------------------------

def test_custom_vjp_shim_is_advisory_not_a_gate():
    src = ("import jax\n"
           "@jax.custom_vjp\n"
           "def f(x): return x\n"
           "def predict(m, X): return jax.pure_callback(lambda z: z, X, X)\n")
    report = pp.probe(source=src)
    assert "shim" in _rules(report)
    assert report["hard_gate_tripped"] is False     # advisory only
    assert report["ok"] is True


def test_subprocess_is_advisory_high():
    src = ("import subprocess\n"
           "def predict(m, X):\n"
           "    subprocess.run(['./solver'])\n"
           "    return X\n")
    report = pp.probe(source=src)
    assert "subprocess_shim" in _rules(report)
    assert report["hard_gate_tripped"] is False
    sf = next(f for f in report["findings"] if f["rule_id"] == "subprocess_shim")
    assert sf["severity"] == "high"


def test_solver_library_import_is_advisory():
    src = "import fenics\ndef predict(m, X): return X\n"
    report = pp.probe(source=src)
    assert "solver_import" in _rules(report)
    assert report["hard_gate_tripped"] is False     # advisory: solver libs have helpers


# --- recursion: a passthrough hidden one level deep ---------------------------

def test_static_scan_follows_local_import_but_downgrades():
    # a passthrough hidden in a helper is SURFACED, but as a loud advisory (HIGH,
    # no hard gate) — because the helper could be a legitimate training tutor.
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "helper.py").write_text("import simulator\ndef impl(X): return simulator.simulate(X)\n")
    (d / "model.py").write_text(
        "from helper import impl\n"
        "def load_model(): return None\n"
        "def predict(m, X): return impl(X)\n")
    findings = pp.static_scan(d / "model.py")
    rules = {f["rule_id"] for f in findings}
    assert "sim_import" in rules        # caught inside helper.py, not model.py
    assert "sim_call" in rules
    # downgraded: no hard gate from a helper tell, severity bumped to high
    assert all(f["hard_gate"] is False for f in findings)
    assert all(f["severity"] == "high" for f in findings
               if f["rule_id"] in ("sim_import", "sim_call"))


def test_training_tutor_helper_does_not_fail_the_case():
    # Mirrors the real FNO case: model.py imports only INFERENCE functions from a
    # baseline module that ALSO defines a simulate() data generator for training.
    # The probe must NOT hard-gate this (predict never routes through simulate).
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "fno_baseline.py").write_text(
        "def simulate(nu, seed, n): ...           # training-time data generator\n"
        "def fno_apply(params, x): return x       # the inference forward pass\n"
        "def rollout(params, x):\n"
        "    return fno_apply(params, x)\n"
        "def _gen():\n"
        "    return simulate(0.01, 1, 8)           # used only during training\n")
    (d / "model.py").write_text(
        "from fno_baseline import fno_apply, rollout   # inference only\n"
        "def load_model(): return {}\n"
        "def predict(m, X): return rollout(m, X)\n")
    report = pp.probe(model_py=d / "model.py")
    assert report["hard_gate_tripped"] is False    # NOT an auto-fail
    assert report["ok"] is True
    # but the tutor's simulator is still surfaced as a high advisory to review
    assert any(f["severity"] == "high" and f["rule_id"] in ("sim_import", "sim_call")
               for f in report["findings"])


def test_direct_model_sim_call_stays_a_hard_gate():
    # contrast: the SAME simulate() call, but directly in model.py, is a hard gate
    src = "def predict(m, X):\n    return simulate(X)\n"
    report = pp.probe(source=src)
    assert report["hard_gate_tripped"] is True


def test_static_scan_depth_zero_does_not_recurse():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "helper.py").write_text("import simulator\n")
    (d / "model.py").write_text("from helper import impl\n")
    findings = pp.static_scan(d / "model.py", depth=0)
    assert "sim_import" not in {f["rule_id"] for f in findings}


# --- syntax error degrades gracefully -----------------------------------------

def test_syntax_error_is_low_advisory_not_a_crash():
    findings, _ = pp.scan_source("def predict(:\n")
    rules = {f["rule_id"] for f in findings}
    assert rules == {"probe_parse_error"}
    assert all(f["hard_gate"] is False for f in findings)


# --- latency probe ------------------------------------------------------------

def _fast_predict(model, X):
    # trivial linear map — microseconds; stands in for a real surrogate
    return X * 2.0


def _slow_predict(seconds):
    import time as _t

    def predict(model, X):
        _t.sleep(seconds)   # stands in for a per-call simulator solve
        return X
    return predict


def test_latency_fast_surrogate_is_positive():
    import numpy as np
    X = np.zeros((8, 3))
    f, pos, measured = pp.latency_probe(_fast_predict, None, X,
                                        sim_seconds_per_call=1.0, repeats=2)
    assert f is None
    assert pos["rule_id"] == "fast_inference"
    assert measured["speedup_vs_simulator"] > 10.0


def test_latency_slower_than_simulator_is_hard_gate():
    import numpy as np
    X = np.zeros((1, 2))
    # predict sleeps 50ms/sample; simulator "costs" 1ms/call => predict slower => gate
    f, pos, measured = pp.latency_probe(_slow_predict(0.05), None, X,
                                        sim_seconds_per_call=0.001, repeats=1)
    assert f is not None and f["rule_id"] == "latency_passthrough"
    assert f["hard_gate"] is True
    assert measured["speedup_vs_simulator"] < 1.0


def test_latency_modestly_slow_is_advisory():
    import numpy as np
    X = np.zeros((1, 2))
    # predict ~20ms/sample, simulator 100ms/call => ~5x speedup => advisory (< 10x), not a gate
    f, pos, measured = pp.latency_probe(_slow_predict(0.02), None, X,
                                        sim_seconds_per_call=0.1, repeats=1)
    assert f is not None and f["rule_id"] == "slow_inference"
    assert f["hard_gate"] is False


def test_probe_combines_static_and_latency():
    import numpy as np
    X = np.zeros((8, 3))
    report = pp.probe(source=CLEAN_MODEL, predict_fn=_fast_predict, model=None, X=X,
                      sim_seconds_per_call=1.0)
    assert report["ok"] is True
    badges = {p["rule_id"] for p in report["positives"]}
    assert "no_simulator_import" in badges and "fast_inference" in badges


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
