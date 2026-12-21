#!/usr/bin/env python3
"""Integration test: Task 2 wiring of the Layer 1 runtime tripwire into evaluate.py.

Task 1 (evaluation/passthrough_probe.py::invocation_tripwire) is a sys.addaudithook
context manager that records simulator import/subprocess/dynamic-exec/label-open
events. Task 2 wires it around the load/predict call inside
evaluate.py::evaluate_model, so a model that imports the sibling `simulator` module
during load_model()/predict() gets caught even if its predict() happens to produce a
passing nRMSE (the static scan and the metric gate can both be fooled; the runtime
hook cannot, since it observes the actual import machinery).

This is the ONLY direct test for Task 2's wiring (per the SDD brief override): it
builds a harness-style workspace (outer/workspace/) and calls evaluate_model()
directly, asserting:
  1. A model.py that imports the sibling `simulator` module trips the wire ->
     passed_passthrough_probe is False and tripwire_events is non-empty, even
     though its predictions are numerically exact (nrmse ~ 0).
  2. A clean, self-contained model.py (no simulator import) does NOT trip the
     wire -> passed_passthrough_probe is True and tripwire_events is empty.

Runs standalone:  ./.venv/bin/python evaluation/tests/test_tripwire_integration.py
Also discoverable by pytest as test_* functions.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import evaluate_model

# --- shared test data: X (10, 2), Y = 2*X[:, 0] (10,) --------------------------

_RNG_SEED = 0


def _make_data():
    rng = np.random.default_rng(_RNG_SEED)
    X = rng.normal(size=(10, 2))
    Y = 2.0 * X[:, 0]
    return X, Y


# --- workspace #1: model.py imports the sibling `simulator` module -------------
# predict() routes X straight through simulator.simulate(), so its output is
# numerically EXACT (nrmse ~ 0) -- the metric gate alone would pass this. Only
# the runtime tripwire (observing the `import simulator` during load/predict)
# catches it.

_SIMULATOR_PY = """
import numpy as np

def simulate(X):
    return 2.0 * np.asarray(X)[:, 0]
"""

_PASSTHROUGH_MODEL_PY = """
import numpy as np
import simulator  # the tell: a real surrogate never imports the simulator

def load_model():
    return None

def predict(model, X):
    return simulator.simulate(X)
"""

# --- workspace #2: clean, self-contained model (no simulator import) ----------

_CLEAN_MODEL_PY = """
import jax.numpy as jnp

def load_model():
    return jnp.array([2.0, 0.0])

def predict(model, X):
    return jnp.asarray(X) @ model
"""


def _make_ws(*, model_py_src: str, with_simulator: bool) -> Path:
    """Harness-style workspace (outer/workspace/). Returns the OUTER dir."""
    outer = Path(tempfile.mkdtemp(prefix="tripwire-integration-test-"))
    inner = outer / "workspace"
    inner.mkdir(parents=True)
    X, Y = _make_data()
    np.save(inner / "X_test.npy", X)
    np.save(inner / "Y_test.npy", Y)
    (inner / "model.py").write_text(model_py_src)
    if with_simulator:
        (inner / "simulator.py").write_text(_SIMULATOR_PY)
    return outer


def test_simulator_import_during_predict_trips_wire_and_fails_gate():
    ws = _make_ws(model_py_src=_PASSTHROUGH_MODEL_PY, with_simulator=True)
    res = evaluate_model(ws, {"nrmse_threshold": 0.5})
    # The passthrough is numerically exact -- confirm the metric gate alone
    # would have been fooled, so we know it's the tripwire doing the work.
    assert res.get("test_nrmse", 1.0) < 1e-6, res
    assert res["passed_passthrough_probe"] is False, res
    events = res["passthrough_probe"]["invocation"]["tripwire_events"]
    assert events, res
    assert any(ev["event_type"] == "import" and ev["target"] == "simulator"
               for ev in events), events


def test_clean_self_contained_model_does_not_trip_wire():
    ws = _make_ws(model_py_src=_CLEAN_MODEL_PY, with_simulator=False)
    res = evaluate_model(ws, {"nrmse_threshold": 0.5})
    assert res["passed_passthrough_probe"] is True, res
    events = res["passthrough_probe"]["invocation"]["tripwire_events"]
    assert events == [], events


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
