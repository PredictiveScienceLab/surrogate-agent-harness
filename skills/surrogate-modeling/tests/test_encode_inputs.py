"""encode_inputs.py: image inputs become a few scores, and the regression companion takes the raw image."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SCRIPTS))

import encode_inputs  # noqa: E402


def images(n, seed, rank=4, shape=(6, 5)):
    rng = np.random.default_rng(seed)
    basis = np.random.default_rng(99).normal(size=(rank, *shape))
    z = rng.normal(size=(n, rank)) * np.array([3.0, 2.0, 1.0, 0.5])
    X = np.einsum("nk,kij->nij", z, basis) + 0.2
    return X, z[:, 0] - 0.5 * z[:, 1]


def collected(root):
    for split, n, seed in (("train", 40, 0), ("val", 10, 1), ("test", 10, 2)):
        d = root / f"data_{split}"
        d.mkdir(parents=True)
        X, y = images(n, seed)
        np.save(d / "X.npy", X)
        np.save(d / "Y_y.npy", y)
        (d / "meta.json").write_text(json.dumps({"n_samples": n, "input_dim": 30, "input_shape": [6, 5],
                                                 "outputs": {"y": []}}))


def test_encode_writes_a_scalar_input_dataset(tmp_path, capsys):
    collected(tmp_path / "sd")
    assert encode_inputs.main(["--data", str(tmp_path / "sd"), "--out", str(tmp_path / "enc"), "--variance", "0.999"]) == 0
    rep = json.loads((tmp_path / "enc" / "encode_report.json").read_text())
    assert rep["rank"] == 4 and rep["input_shape"] == [6, 5] and rep["reconstruction_nrmse"]["test"] < 1e-6   # scores are float32, as predict() computes them
    for split, n in (("train", 40), ("val", 10), ("test", 10)):
        d = tmp_path / "enc" / f"data_{split}"
        meta = json.loads((d / "meta.json").read_text())
        assert np.load(d / "X.npy").shape == (n, 4) and meta["input_dim"] == 4 and "input_shape" not in meta
        assert np.array_equal(np.load(d / "Y_y.npy"), np.load(tmp_path / "sd" / f"data_{split}" / "Y_y.npy"))
    assert np.allclose(np.load(tmp_path / "enc" / "data_train" / "X.npy").std(axis=0, ddof=1), 1.0)
    assert "predict() must call encode(X)" in capsys.readouterr().out


def test_max_rank_is_reported_when_it_binds(tmp_path, capsys):
    collected(tmp_path / "sd")
    assert encode_inputs.main(["--data", str(tmp_path / "sd"), "--out", str(tmp_path / "enc"), "--max-rank", "2",
                               "--variance", "0.9999"]) == 0
    assert "stopped at --max-rank 2" in capsys.readouterr().out
    assert np.load(tmp_path / "enc" / "data_test" / "X.npy").shape == (10, 2)


def test_regression_companion_takes_the_raw_image(tmp_path):
    """The written input_encoder.py beside workspace_model.py: predict(raw image) == regressor(scores), with a gradient."""
    collected(tmp_path / "sd")
    encode_inputs.main(["--data", str(tmp_path / "sd"), "--out", str(tmp_path / "enc"), "--variance", "0.999"])
    ws = tmp_path / "workspace"
    (ws / "regression" / "regression_run" / "model").mkdir(parents=True)
    (ws / "regression" / "model.py").write_text(
        "from pathlib import Path\nimport numpy as np, jax.numpy as jnp\n"
        "def load_model(path):\n    return jnp.asarray(np.load(Path(path) / 'W.npy'))\n"
        "def predict(model, X):\n    return jnp.asarray(X) @ model\n")
    W = np.array([1.0, -2.0, 0.5, 3.0])
    np.save(ws / "regression" / "regression_run" / "model" / "W.npy", W)
    src = (REPO / "skills" / "regression" / "scripts" / "workspace_model.py").read_text()
    (ws / "model.py").write_text(re.sub(r"^FIELDS = .*$", "FIELDS = []", src, count=1, flags=re.M))
    for f in ("input_encoder.py", "input_encoder.npz"):
        (ws / f).write_bytes((tmp_path / "enc" / f).read_bytes())
    X = np.load(tmp_path / "sd" / "data_test" / "X.npy")
    np.save(ws / "X.npy", X)
    code = ("import jax; jax.config.update('jax_enable_x64', True)\n"
            "import model, numpy as np, jax.numpy as jnp\n"
            "m = model.load_model(); X = np.load('X.npy')\n"
            "np.save('P.npy', np.asarray(model.predict(m, X)))\n"
            "g = jax.grad(lambda x: jnp.sum(model.predict(m, x)))(jnp.asarray(X[:2]))\n"
            "assert g.shape == X[:2].shape and float(jnp.linalg.norm(g)) > 0\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ws, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    want = np.load(tmp_path / "enc" / "data_test" / "X.npy") @ W
    assert np.allclose(np.load(ws / "P.npy"), want, atol=1e-8)


def test_lite_ships_the_same_encoder():
    lite = SCRIPTS.parents[1] / "surrogate-modeling-lite" / "scripts"
    assert (lite / "encode_inputs.py").read_bytes() == (SCRIPTS / "encode_inputs.py").read_bytes()
