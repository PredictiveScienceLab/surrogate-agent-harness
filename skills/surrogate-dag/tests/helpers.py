"""Fixture builders for the DAG tests — real on-disk artifacts for each edge type."""

import json
from pathlib import Path

import numpy as np


def make_surrogate_data(root, *, n=12, d=3, fields=("u",), splits=("train", "val", "test")):
    """A valid SurrogateData dir: data_<split>/{X.npy, Y_<field>.npy, meta.json}."""
    root = Path(root)
    for s in splits:
        sd = root / f"data_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        X = np.zeros((n, d))
        np.save(sd / "X.npy", X)
        outputs = {}
        for f in fields:
            np.save(sd / f"Y_{f}.npy", np.zeros((n, 5)))
            outputs[f] = [5]
        (sd / "meta.json").write_text(json.dumps(
            {"n_samples": n, "input_dim": d, "outputs": outputs}))
    return root


def make_dr_manifest(root, *, n=12, rank=4, output_name="z", splits=("train", "val", "test")):
    """A valid DRManifest dir: dr_manifest.json + data_<split>/Y_<output_name>.npy (n, rank)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "dr_manifest.json").write_text(json.dumps({
        "schema_version": 2, "kind": "dr_manifest", "method": "pca",
        "rank": rank, "feature_shape": [64], "n_fields": 1, "field_sizes": [64],
        "output_name": output_name, "splits": list(splits),
        "decoder": {"kind": "pca", "path": "pca"},
        "reconstruction": {"train_nrmse": 0.01, "val_nrmse": 0.02},
    }))
    for s in splits:
        sd = root / f"data_{s}"
        sd.mkdir(exist_ok=True)
        np.save(sd / f"Y_{output_name}.npy", np.zeros((n, rank)))
    return root


CLEAN_MODEL = '''
from pathlib import Path
import jax.numpy as jnp
import numpy as np
HERE = Path(__file__).resolve().parent
def load_model():
    return jnp.zeros((3,))
def predict(model, X):
    return jnp.asarray(X) @ model
'''

PASSTHROUGH_MODEL = '''
import simulator
def load_model():
    return None
def predict(model, X):
    return simulator.simulate(X)
'''


def make_surrogate_model(root, *, n=8, d=3, out=5, source=CLEAN_MODEL):
    """A SurrogateModel dir: model.py + X_test.npy + Y_test.npy."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.py").write_text(source)
    np.save(root / "X_test.npy", np.zeros((n, d)))
    np.save(root / "Y_test.npy", np.zeros((n, out)))
    return root


def make_field_predictions(root, *, n=8, fields=("u", "v")):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for f in fields:
        np.save(root / f"Y_{f}.npy", np.zeros((n, 5)))
    return root


def make_budget_plan(path, *, feasibility="feasible", n_train_target=210):
    path = Path(path)
    path.write_text(json.dumps({
        "feasibility": feasibility, "ok": feasibility != "infeasible",
        "method": "GP-ARD",
        "data_budget": {"n_train_target": n_train_target},
    }))
    return path


def make_metrics(path, *, passed=True):
    path = Path(path)
    path.write_text(json.dumps({"passed": passed, "test_nrmse": 0.03}))
    return path
