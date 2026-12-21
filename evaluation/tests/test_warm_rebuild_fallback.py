#!/usr/bin/env python3
"""Tests for warm-eval's materialize-if-missing fallback.

Runs standalone:  ./.venv/bin/python evaluation/tests/test_warm_rebuild_fallback.py
Also discoverable by pytest as test_* functions.

Root cause this guards (2026-07-09): a full-arm agent trains in the BACKGROUND and
sometimes ends its turn before the model is persisted. The harness evaluates on
turn-return, load_model() finds no persisted artifact -> FileNotFoundError -> the run
fails even though its own reproduce.py can rebuild a valid, deterministically-verifiable
model. Fix (approved with Max): when warm eval cannot load the model, run the agent's
OWN reproduce.py once to materialize it, then re-evaluate; record warm_required_reproduce
so the study keeps the "did the agent leave a ready model" signal. The GATE is unchanged
and deterministic -- the rebuilt model still must clear the same held-out checks.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import evaluate_model

# A self-contained linear model: y = 2*x0. load_model() reads a persisted weight file
# `trained.npy`; if it is absent it raises FileNotFoundError (mimics "not persisted yet").
_MODEL_PY = """
import numpy as np
import jax.numpy as jnp
from pathlib import Path

def load_model():
    w = np.load(Path(__file__).parent / "trained.npy")  # FileNotFoundError if absent
    return jnp.asarray(w)

def predict(model, X):
    return jnp.asarray(X) @ model
"""

# reproduce.py = the agent's own from-scratch rebuild: it (re)creates trained.npy.
_REPRODUCE_PY = """
import numpy as np
from pathlib import Path
np.save(Path(__file__).parent / "trained.npy", np.array([2.0, 0.0]))
"""


def _make_ws(*, persist_trained: bool, with_reproduce: bool) -> Path:
    """Harness-style workspace (outer/workspace/). Returns the OUTER dir."""
    outer = Path(tempfile.mkdtemp(prefix="warm-rebuild-test-"))
    inner = outer / "workspace"
    inner.mkdir(parents=True)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    Y = 2.0 * X[:, 0]
    np.save(inner / "X_test.npy", X)
    np.save(inner / "Y_test.npy", Y)
    (inner / "model.py").write_text(_MODEL_PY)
    if with_reproduce:
        (inner / "reproduce.py").write_text(_REPRODUCE_PY)
    if persist_trained:
        np.save(inner / "trained.npy", np.array([2.0, 0.0]))
    return outer


def test_warm_eval_rebuilds_when_model_not_persisted():
    ws = _make_ws(persist_trained=False, with_reproduce=True)
    res = evaluate_model(ws, {"nrmse_threshold": 0.1})
    assert res["passed"] is True, res
    assert res.get("warm_required_reproduce") is True, res
    assert res["passed_nrmse"] is True, res


def test_warm_eval_no_rebuild_when_model_present():
    ws = _make_ws(persist_trained=True, with_reproduce=True)
    res = evaluate_model(ws, {"nrmse_threshold": 0.1})
    assert res["passed"] is True, res
    assert res.get("warm_required_reproduce") is False, res


def test_warm_eval_fails_when_missing_and_no_reproduce():
    ws = _make_ws(persist_trained=False, with_reproduce=False)
    try:
        evaluate_model(ws, {"nrmse_threshold": 0.1})
    except Exception:
        return  # expected: no persisted model and no recipe to rebuild from
    raise AssertionError("expected failure when model missing and no reproduce.py")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
