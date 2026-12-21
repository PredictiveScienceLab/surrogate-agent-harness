"""Calibration corpus for the FNO eval layer + doctor wiring.

    python tests/test_no_eval.py     # plain-stdlib runner (needs numpy, jax)
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import no_eval  # noqa: E402
import no_doctor  # noqa: E402


def _rules(r):
    return {f["rule_id"] for f in r["findings"]}


# --- pure metric functions -------------------------------------------------

def test_field_nrmse_basic():
    y = np.linspace(0, 1, 50)
    assert no_eval.field_nrmse(y, y) == 0.0
    assert no_eval.field_nrmse(y, y + np.std(y)) > 0.5


def test_high_freq_separates_low_from_high():
    x = np.linspace(0, 1, 64, endpoint=False)
    low = np.sin(2 * np.pi * 2 * x)[None, :].repeat(4, 0)    # freq bin 2 -> low
    high = np.sin(2 * np.pi * 30 * x)[None, :].repeat(4, 0)  # freq bin 30 -> high
    f_low = no_eval.high_freq_error_frac(low, spatial_axes=(1,))
    f_high = no_eval.high_freq_error_frac(high, spatial_axes=(1,))
    assert f_low < 0.1, f_low
    assert f_high > 0.9, f_high


def test_first_epoch_loss_ratio():
    assert no_eval.first_epoch_loss_ratio([1.0, 0.5, 0.3, 0.2, 0.1]) == 1.0   # decreasing
    assert no_eval.first_epoch_loss_ratio([1.0, 1.5, 2.0, 1.0, 0.5]) == 1.5   # diverged early
    import math
    assert math.isnan(no_eval.first_epoch_loss_ratio([0.3]))                   # too short


# --- doctor composition (FNO-specific + inherited universal) ---------------

def test_diagnose_no_fires_fno_and_inherits_gate():
    m = {"nrmse": 0.18, "train_nrmse": 0.02, "gradient_ok": True,
         "single_step_nrmse": 0.05, "rollout_nrmse": 0.30,
         "high_freq_error_frac": 0.6, "first_epoch_loss_ratio": 1.4}
    r = no_doctor.diagnose_no(m, threshold=0.1)
    assert {"rollout_divergence", "high_freq_error", "loss_divergence"} <= _rules(r)
    # inherits the shared passthrough hard gate
    g = no_doctor.diagnose_no({"nrmse": 2e-13, "gradient_ok": True})
    assert g["hard_gate_tripped"] is True


# --- end-to-end through a synthetic jax workspace --------------------------

_MODEL_PY = '''
import jax.numpy as jnp
import numpy as np
def load_model():
    return {"scale": 1.0}
def predict(model, X):
    # differentiable field->field map; Y_test below is 2*X so this is a rough rollout
    return jnp.asarray(X) * 2.0 * model["scale"]
def single_step_predict(model, X_test, Y_test):
    # teacher-forced -> near-perfect (much better than the free rollout)
    return np.asarray(Y_test) * 0.999
'''


def test_evaluate_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d)
        rng = np.random.default_rng(0)
        X = rng.uniform(0, 1, (6, 64))
        np.save(ws / "X_test.npy", X)
        np.save(ws / "Y_test.npy", 2.0 * X + 0.3 * np.sin(2 * np.pi * 28 * np.linspace(0, 1, 64)))
        (ws / "model.py").write_text(_MODEL_PY)
        (ws / "loss_history.json").write_text(json.dumps([1.0, 1.6, 1.2, 0.9]))
        sys.modules.pop("model", None)
        try:
            report = no_eval.evaluate(str(ws), threshold=0.1, spatial_axes=(1,), quiet=True)
        finally:
            sys.modules.pop("model", None)

        metrics = json.loads((ws / "no_eval_metrics.json").read_text())
        for k in ("nrmse", "high_freq_error_frac", "gradient_ok",
                  "single_step_nrmse", "rollout_nrmse", "first_epoch_loss_ratio"):
            assert k in metrics, f"missing metric {k}"
        assert metrics["gradient_ok"] is True              # predict is differentiable
        assert (ws / "no_doctor_report.json").exists()
        # teacher-forced << rollout -> instability; diverging loss -> divergence
        assert "rollout_divergence" in _rules(report)
        assert "loss_divergence" in _rules(report)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
