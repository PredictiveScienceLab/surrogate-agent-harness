"""fno.py: layouts, a 1-D rollout and a 2-D one-shot map trained at toy size, export, gradient."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fno  # noqa: E402


def test_layouts_of_the_study_cases_are_inferred():
    assert fno.infer_layouts((10, 1024), (190, 1024)) == ("ts", "ts")                    # Burgers
    assert fno.infer_layouts((10, 256), (100, 256)) == ("ts", "ts")                      # KS
    assert fno.infer_layouts((10, 50, 50, 2), (91, 50, 50, 2)) == ("tssc", "tssc")       # diffusion-reaction
    assert fno.infer_layouts((128, 128, 1), (1, 128, 128, 1)) == ("ssc", "tssc")         # Darcy
    assert fno.infer_layouts((10, 128, 128, 1), (91, 128, 128, 1)) == ("tssc", "tssc")   # shallow water
    assert fno.infer_layouts((10, 1024, 1024, 4), (11, 1024, 1024, 4)) == ("tssc", "tssc")
    assert fno.infer_layouts((3,), (20, 64), None, "ts") == ("p", "ts")                  # scalar parameters
    with pytest.raises(ValueError, match="more than one"):                               # Y alone is ambiguous
        fno.infer_layouts((3,), (20, 64))
    with pytest.raises(ValueError, match="more than one"):
        fno.infer_layouts((64, 64), (64, 64))
    assert fno.infer_layouts((64, 64), (64, 64), "ss", "ss") == ("ss", "ss")
    with pytest.raises(ValueError, match="does not fit"):
        fno.infer_layouts((10, 64), (20, 64), "tssc", None)


def save_split(root, split, X, Y, name="u"):
    d = root / f"data_{split}"
    d.mkdir(parents=True)
    np.save(d / "X.npy", X)
    np.save(d / f"Y_{name}.npy", Y)
    (d / "meta.json").write_text(json.dumps({"n_samples": len(X), "input_dim": int(np.prod(X.shape[1:])),
                                             "input_shape": list(X.shape[1:]), "outputs": {name: list(Y.shape[1:])}}))


def advection(n, seed, nx=32, t_in=4, t_out=12):
    """Periodic travelling waves with diffusion: u_t + c u_x = nu u_xx, exact in Fourier space."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx) / nx
    k = np.arange(1, 4)
    amp, ph = rng.normal(size=(n, 3)), rng.uniform(0, 2 * np.pi, size=(n, 3))
    t = np.arange(t_in + t_out) * 0.05
    u = (amp[:, None, None, :] * np.exp(-0.05 * (2 * np.pi * k) ** 2 * t[None, :, None, None])
         * np.sin(2 * np.pi * k * (x[None, None, :, None] - 0.5 * t[None, :, None, None]) + ph[:, None, None, :])).sum(-1)
    return u[:, :t_in], u[:, t_in:]


@pytest.fixture(scope="module")
def rollout_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("adv")
    for split, n, seed in (("train", 96, 0), ("val", 16, 1), ("test", 16, 2)):
        save_split(root / "surrogate_data", split, *advection(n, seed))
    rc = fno.main(["train", "--data", str(root / "surrogate_data"), "--out", str(root / "fno_run"),
                   "--width", "24", "--modes", "6", "--depth", "3", "--proj", "32", "--epochs", "40",
                   "--batch", "16", "--rollout-steps", "4", "--eval-every", "10", "--lr", "3e-3"])
    assert rc == 0
    return root


def test_rollout_learns_and_reports(rollout_run):
    root = rollout_run
    info = json.loads((root / "fno_run" / "train_info.json").read_text())
    cfg = json.loads((root / "fno_run" / "model" / "config.json").read_text())
    assert cfg["mode"] == "rollout" and cfg["x_layout"] == "ts" and cfg["history"] == 4 and cfg["t_out"] == 12
    assert info["best_val_nrmse"] < 0.15, info
    hist = json.loads((root / "fno_run" / "loss_history.json").read_text())
    assert isinstance(hist, list) and hist[-1] < 0.3 * hist[0]
    assert fno.main(["evaluate", "--run", str(root / "fno_run")]) == 0
    ev = json.loads((root / "fno_run" / "eval_test.json").read_text())
    assert ev["n"] == 16 and ev["nrmse_global"] < 0.2


def test_export_runs_standalone_and_is_differentiable(rollout_run, tmp_path):
    root = rollout_run
    assert fno.main(["export", "--run", str(root / "fno_run"), "--to", str(tmp_path)]) == 0
    for f in ("model.py", "fno.py", "fno_model/params.npz", "fno_model/config.json", "X_test.npy", "Y_test.npy"):
        assert (tmp_path / f).exists(), f
    code = ("import model, numpy as np, jax, jax.numpy as jnp\n"
            "m = model.load_model(); X = np.load('X_test.npy'); Y = np.load('Y_test.npy')\n"
            "P = model.predict(m, X); assert P.shape == Y.shape, (P.shape, Y.shape)\n"
            "print('nrmse', float(np.sqrt(((np.asarray(P) - Y) ** 2).sum() / (Y ** 2).sum())))\n"
            "g = jax.grad(lambda x: jnp.sum(model.predict(m, x)))(jnp.asarray(X[:2], jnp.float32))\n"
            "print('grad', float(jnp.linalg.norm(g)))\n"
            "S = model.single_step_predict(m, X[:3], Y[:3]); assert S.shape == Y[:3].shape\n"
            "print('single', float(np.sqrt(((np.asarray(S) - Y[:3]) ** 2).sum() / (Y[:3] ** 2).sum())))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    vals = dict(line.split() for line in r.stdout.strip().splitlines())
    assert float(vals["nrmse"]) < 0.2 and float(vals["grad"]) > 0 and float(vals["single"]) < float(vals["nrmse"]) + 0.05
    ev = subprocess.run([sys.executable, str(SCRIPTS / "no_eval.py"), "--workspace", str(tmp_path),
                         "--spatial-axes", "2"], capture_output=True, text=True)
    m = json.loads((tmp_path / "no_eval_metrics.json").read_text())             # the skill's own evaluator reads the export
    assert {"nrmse", "single_step_nrmse", "rollout_nrmse", "first_epoch_loss_ratio", "gradient_norm"} <= set(m) and m["gradient_ok"], (m, ev.stderr[-800:])
    src = (tmp_path / "model.py").read_text() + (tmp_path / "fno.py").read_text()
    assert "import simulator" not in src and "simulate(" not in src


def test_predict_works_at_another_resolution(rollout_run):
    model = fno.load_model(rollout_run / "fno_run" / "model")
    X, Y = advection(4, 9, nx=64)
    P = np.asarray(fno.predict(model, X))
    assert P.shape == Y.shape and fno.nrmse(P, Y) < 0.3


def smooth_map(n, seed, nx=16):
    """Static 2-D map: Y = a smoothed, squared version of X (non-periodic content, one channel)."""
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(nx) / nx, np.arange(nx) / nx, indexing="ij"))
    c = rng.uniform(0.2, 0.8, size=(n, 2))
    w = rng.uniform(0.1, 0.3, size=(n, 1, 1))
    X = np.exp(-((g[0][None] - c[:, :1, None]) ** 2 + (g[1][None] - c[:, 1:, None]) ** 2) / w ** 2)
    Y = 0.5 * X ** 2 + 0.25 * (np.roll(X, 1, 1) + np.roll(X, -1, 1) + np.roll(X, 1, 2) + np.roll(X, -1, 2)) / 2
    return X[..., None], Y[:, None, ..., None]


def test_oneshot_2d_static_map(tmp_path):
    for split, n, seed in (("train", 96, 0), ("val", 16, 1), ("test", 16, 2)):
        save_split(tmp_path / "sd", split, *smooth_map(n, seed), name="p")
    rc = fno.main(["train", "--data", str(tmp_path / "sd"), "--out", str(tmp_path / "run"),
                   "--width", "16", "--modes", "6", "--depth", "3", "--proj", "32", "--epochs", "40",
                   "--batch", "16", "--eval-every", "10", "--lr", "3e-3", "--pad-frac", "0.1"])
    assert rc == 0
    cfg = json.loads((tmp_path / "run" / "model" / "config.json").read_text())
    assert cfg["mode"] == "oneshot" and (cfg["x_layout"], cfg["y_layout"]) == ("ssc", "tssc") and cfg["dims"] == 2
    model = fno.load_model(tmp_path / "run" / "model")
    X, Y = smooth_map(8, 5)
    P = np.asarray(fno.predict(model, X))
    assert P.shape == Y.shape == (8, 1, 16, 16, 1) and fno.nrmse(P, Y) < 0.25


def test_scalar_parameters_broadcast_over_the_grid(tmp_path):
    def make(n, seed):
        rng = np.random.default_rng(seed)
        p = rng.uniform(0.5, 1.5, size=(n, 2))
        x = np.arange(24) / 24
        return p, (p[:, :1, None] * np.sin(2 * np.pi * x)[None, None] * np.exp(-p[:, 1:, None] * np.arange(3)[None, :, None]))
    for split, n, seed in (("train", 64, 0), ("val", 16, 1), ("test", 8, 2)):
        save_split(tmp_path / "sd", split, *make(n, seed))
    assert fno.main(["train", "--data", str(tmp_path / "sd"), "--out", str(tmp_path / "run"), "--width", "16",
                     "--modes", "4", "--depth", "2", "--proj", "16", "--epochs", "30", "--eval-every", "10",
                     "--lr", "3e-3", "--y-layout", "ts"]) == 0
    model = fno.load_model(tmp_path / "run" / "model")
    X, Y = make(5, 7)
    assert model["cfg"]["x_layout"] == "p" and np.asarray(fno.predict(model, X)).shape == Y.shape
    assert fno.nrmse(np.asarray(fno.predict(model, X)), Y) < 0.3


def test_clear_errors(tmp_path, capsys):
    save_split(tmp_path / "sd", "train", np.zeros((4, 8, 8)), np.zeros((4, 8, 8)))
    save_split(tmp_path / "sd", "val", np.zeros((2, 8, 8)), np.zeros((2, 8, 8)))
    assert fno.main(["train", "--data", str(tmp_path / "sd"), "--out", str(tmp_path / "r")]) == 1
    assert "--x-layout" in capsys.readouterr().out
    assert fno.main(["export", "--run", str(tmp_path / "nothing"), "--to", str(tmp_path / "w")]) == 1


def test_2d_weights_keep_their_frequency_when_the_grid_changes():
    """One non-zero weight on k_x = -1 must act on k_x = -1 at every resolution (review finding, 2026-11-23)."""
    import jax.numpy as jnp
    M = 6
    wi = np.zeros((2, 1, 1, M, M), np.float32)
    wr = wi.copy()
    wr[1, 0, 0, M - 1, 2] = 1.0                                   # negative block, last row = k_x -1; k_y = 2
    for n in (8, 12, 32):                                          # 8 // 2 < M: the block is truncated there
        g = np.arange(n) / n
        want = np.cos(2 * np.pi * (-1 * g[:, None] + 2 * g[None, :]))
        other = np.cos(2 * np.pi * (-3 * g[:, None] + 2 * g[None, :]))
        out = lambda f: np.asarray(fno._spectral({"wr": jnp.asarray(wr), "wi": jnp.asarray(wi)}, jnp.asarray(f[..., None], jnp.float32), 2))[..., 0]
        assert np.abs(out(want)).max() > 0.4, n
        assert np.abs(out(other)).max() < 1e-5, n


def test_stride_trains_coarse_and_predicts_at_the_full_grid(tmp_path):
    def make(n, seed):                                             # scalar parameters -> (t, x) field on 48 points
        rng = np.random.default_rng(seed)
        p = rng.uniform(0.5, 1.5, size=(n, 2))
        x = np.arange(48) / 48
        return p, (p[:, :1, None] * np.sin(2 * np.pi * x)[None, None] * np.exp(-p[:, 1:, None] * np.arange(3)[None, :, None]))
    for split, n, seed in (("train", 64, 0), ("val", 16, 1), ("test", 8, 2)):
        save_split(tmp_path / "sd", split, *make(n, seed))
    assert fno.main(["train", "--data", str(tmp_path / "sd"), "--out", str(tmp_path / "run"), "--width", "16",
                     "--modes", "12", "--depth", "2", "--proj", "16", "--epochs", "30", "--eval-every", "10",
                     "--lr", "3e-3", "--y-layout", "ts", "--stride", "4"]) == 0
    cfg = json.loads((tmp_path / "run" / "model" / "config.json").read_text())
    assert cfg["modes"] == 6 and cfg["spatial"] == [48]            # 12 points seen in training: modes cut to 6
    assert fno.main(["evaluate", "--run", str(tmp_path / "run")]) == 0
    X, Y = make(5, 7)
    P = np.asarray(fno.predict(fno.load_model(tmp_path / "run" / "model"), X))
    assert P.shape == Y.shape and fno.nrmse(P, Y) < 0.3
