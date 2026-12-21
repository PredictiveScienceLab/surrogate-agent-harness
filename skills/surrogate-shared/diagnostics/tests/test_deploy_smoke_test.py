"""Corpus for the deploy-time smoke test.

Each case writes a tiny workspace/model.py to a temp dir and asserts how the smoke
test classifies it — clean load+predict, vs the deploy-time faults that have actually
bitten us (import failure, missing contract fn, load/predict raising, non-finite or
wrong-shaped output) plus the optional gradient check.

Run from the diagnostics dir (needs numpy + jax for the predict path):
    python -m pytest tests/test_deploy_smoke_test.py
    python tests/test_deploy_smoke_test.py            # plain-stdlib fallback
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deploy_smoke_test as st  # noqa: E402


def _write_model(src: str) -> Path:
    """Write src as model.py into a fresh temp workspace; return its path."""
    d = Path(tempfile.mkdtemp())
    p = d / "model.py"
    p.write_text(src)
    return p


def _rules(report):
    return {f["rule_id"] for f in report["findings"]}


def _positives(report):
    return {p["rule_id"] for p in report["positives"]}


# --- known-GOOD: a self-contained surrogate that loads + predicts -------------

CLEAN = '''
import jax.numpy as jnp

def load_model():
    return {"w": jnp.array([1.0, -2.0, 0.5])}

def predict(model, X):
    return X @ model["w"]
'''


def test_clean_model_passes_with_synthesized_input():
    r = st.smoke_test(_write_model(CLEAN), in_dim=3, n=4)
    assert r["ok"] is True and r["hard_gate_tripped"] is False
    assert {"smoke_import_ok", "smoke_load_ok", "smoke_predict_ok"} <= _positives(r)
    assert r["metrics_seen"]["predict_output_shape"] == [4]


def test_clean_model_grad_ok():
    r = st.smoke_test(_write_model(CLEAN), in_dim=3, n=4, check_grad=True)
    assert r["ok"] is True
    assert "smoke_grad_ok" in _positives(r)
    assert r["metrics_seen"]["grad_norm"] > 0


# --- import-time faults (the namespace-shadow / sys.modules class) ------------

def test_import_error_is_a_hard_gate():
    # Stands in for the real `pca/`-dir-shadows-pca.py bug: any import that fails at
    # load time is a deploy-time failure the harness would hit at grading.
    r = st.smoke_test(_write_model("import a_module_that_does_not_exist_xyz\n"), in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_import_error" in _rules(r)


def test_namespace_dir_shadow_is_caught():
    # Reproduce the shape of the heat-field bug: a saved-model subdir shadowing a
    # same-named module so `from <name> import ...` fails to bind the symbol.
    d = Path(tempfile.mkdtemp())
    (d / "pca").mkdir()                      # saved-model dir, shadows pca.py as a ns pkg
    (d / "model.py").write_text(
        "from pca import load_pca\n"          # symbol lives in pca.py, not the dir
        "def load_model():\n    return None\n"
        "def predict(model, X):\n    return X\n")
    r = st.smoke_test(d / "model.py", in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_import_error" in _rules(r)


def test_missing_predict_is_contract_violation():
    r = st.smoke_test(_write_model("def load_model():\n    return None\n"), in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_contract_missing" in _rules(r)


def test_missing_model_file():
    r = st.smoke_test(Path(tempfile.mkdtemp()) / "model.py", in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_missing_model" in _rules(r)


# --- runtime faults in load_model / predict ----------------------------------

def test_load_model_raises_is_hard_gate():
    src = ('def load_model():\n    raise RuntimeError("no weights")\n'
           'def predict(model, X):\n    return X\n')
    r = st.smoke_test(_write_model(src), in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_load_failed" in _rules(r)
    assert "smoke_import_ok" in _positives(r)   # imported fine, failed at load


def test_predict_raises_is_hard_gate():
    src = ('def load_model():\n    return None\n'
           'def predict(model, X):\n    raise ValueError("bad")\n')
    r = st.smoke_test(_write_model(src), in_dim=2)
    assert r["hard_gate_tripped"] is True
    assert "smoke_predict_failed" in _rules(r)
    assert "smoke_load_ok" in _positives(r)


# --- bad outputs -------------------------------------------------------------

NONFINITE = '''
import jax.numpy as jnp

def load_model():
    return None

def predict(model, X):
    return jnp.full((X.shape[0],), jnp.nan)
'''


def test_nonfinite_output_is_hard_gate():
    r = st.smoke_test(_write_model(NONFINITE), in_dim=3, n=5)
    assert r["hard_gate_tripped"] is True
    assert "smoke_nonfinite_output" in _rules(r)


WRONG_SHAPE = '''
import jax.numpy as jnp

def load_model():
    return None

def predict(model, X):
    # drops a row -> leading dim no longer matches X.shape[0]
    return (X @ jnp.ones((X.shape[1],)))[:-1]
'''


def test_leading_dim_mismatch_is_hard_gate():
    r = st.smoke_test(_write_model(WRONG_SHAPE), in_dim=3, n=5)
    assert r["hard_gate_tripped"] is True
    assert "smoke_shape_mismatch" in _rules(r)


# --- gradient check ----------------------------------------------------------

CONSTANT = '''
import jax.numpy as jnp

def load_model():
    return None

def predict(model, X):
    # independent of X -> zero gradient
    return jnp.zeros((X.shape[0],))
'''


def test_zero_gradient_is_advisory_not_hard():
    r = st.smoke_test(_write_model(CONSTANT), in_dim=3, n=4, check_grad=True)
    assert "smoke_grad_zero" in _rules(r)
    assert r["hard_gate_tripped"] is False       # advisory by default


def test_require_grad_promotes_failure_to_hard_gate():
    # A non-differentiable predict (numpy host op) under --require-grad hard-gates.
    src = ('import numpy as np\n'
           'def load_model():\n    return None\n'
           'def predict(model, X):\n    return np.asarray(X).sum(axis=1)\n')
    r = st.smoke_test(_write_model(src), in_dim=3, n=4,
                      check_grad=True, require_grad=True)
    assert r["hard_gate_tripped"] is True
    assert _rules(r) & {"smoke_grad_failed", "smoke_grad_nonfinite"}


# --- input handling ----------------------------------------------------------

def test_uses_x_npy_when_provided():
    import numpy as np
    d = Path(tempfile.mkdtemp())
    (d / "model.py").write_text(CLEAN)
    xp = d / "X_test.npy"
    np.save(xp, np.ones((7, 3)))
    r = st.smoke_test(d / "model.py", x_path=str(xp), n=6)
    assert r["ok"] is True
    assert r["metrics_seen"]["probe_input_shape"] == [6, 3]   # first n rows used


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn(); print(f"PASS {name}")
        except AssertionError as e:
            failed += 1; print(f"FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
