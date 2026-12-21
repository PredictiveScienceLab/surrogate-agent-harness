"""Smoke test for the NN scripts.

Sets up a workspace exactly the way an agent would: copies model_nn.py and
train_nn.py as model.py and train.py, then exercises the full contract
(create_model -> fit -> predict -> save -> load -> predict-again) on tiny
synthetic data. Tests single-output, multi-output, and fourier=True.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _make_workspace(tmp: Path) -> Path:
    ws = tmp / "ws"
    ws.mkdir()
    shutil.copy(HERE / "model_nn.py", ws / "model.py")
    shutil.copy(HERE / "train_nn.py", ws / "train.py")
    return ws


def _run_case(ws: Path, case_script: str, label: str) -> None:
    (ws / "case.py").write_text(case_script)
    print(f"\n=== {label} ===")
    res = subprocess.run(
        [sys.executable, "case.py"], cwd=ws, capture_output=True, text=True
    )
    sys.stdout.write(res.stdout)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise SystemExit(f"FAIL: {label} exited {res.returncode}")


SINGLE_OUTPUT = r"""
import numpy as np, jax, jax.numpy as jnp
from model import create_model, predict, save_model, load_model
from train import fit

rng = np.random.default_rng(0)
n, d = 256, 4
X = rng.uniform(0.0, 1.0, size=(n, d))
y = np.sin(2 * np.pi * X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.05 * rng.standard_normal(n)

X_train, X_val, X_test = X[:200], X[200:230], X[230:]
y_train, y_val, y_test = y[:200], y[200:230], y[230:]

model, info = create_model(d_in=d, d_out=1, config={"width": 32, "depth": 2, "seed": 7})
assert info["method"] == "MLP"
model, train_info = fit(model, X_train, y_train, X_val, y_val,
                        {"max_epochs": 60, "patience": 30, "batch_size": 64, "lr": 3e-3, "seed": 7})

yp = np.array(predict(model, X_test))
assert yp.shape == (X_test.shape[0],), f"single-output shape {yp.shape}"

# Differentiability: gradient w.r.t. one input row, scalar output.
g = jax.grad(lambda x: predict(model, x[None, :]).sum())(jnp.array(X_test[0]))
assert np.all(np.isfinite(np.array(g))), "non-finite gradient"

# Save/load round-trip — bit-identical.
import os
os.makedirs("artifacts", exist_ok=True)
save_model(model, {**info, **train_info}, "artifacts")
model2 = load_model("artifacts")
yp2 = np.array(predict(model2, X_test))
assert np.allclose(yp, yp2, atol=0, rtol=0), "save/load not bit-identical"

print(f"OK single-output: val_nrmse={train_info['val_nrmse']:.4f} "
      f"epochs_ran={train_info['epochs_ran']} grad_norm={float(jnp.linalg.norm(g)):.3f}")
"""


MULTI_OUTPUT = r"""
import numpy as np, jax
from model import create_model, predict, save_model, load_model
from train import fit

rng = np.random.default_rng(1)
n, d = 256, 3
X = rng.uniform(0.0, 1.0, size=(n, d))
Y = np.stack([
    np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1],
    X[:, 0] * X[:, 2] + 0.3 * X[:, 1] ** 2,
], axis=1) + 0.05 * rng.standard_normal((n, 2))

X_train, X_val, X_test = X[:200], X[200:230], X[230:]
Y_train, Y_val, Y_test = Y[:200], Y[200:230], Y[230:]

model, info = create_model(d_in=d, d_out=2, config={"width": 32, "depth": 2, "seed": 11})
assert info["d_out"] == 2
model, train_info = fit(model, X_train, Y_train, X_val, Y_val,
                        {"max_epochs": 60, "patience": 30, "batch_size": 64, "lr": 3e-3, "seed": 11})

Yp = np.array(predict(model, X_test))
assert Yp.shape == (X_test.shape[0], 2), f"multi-output shape {Yp.shape}"

import os
os.makedirs("artifacts_mo", exist_ok=True)
save_model(model, {**info, **train_info}, "artifacts_mo")
model2 = load_model("artifacts_mo")
Yp2 = np.array(predict(model2, X_test))
assert np.allclose(Yp, Yp2, atol=0, rtol=0), "multi-output save/load not bit-identical"

print(f"OK multi-output: val_nrmse={train_info['val_nrmse']:.4f} "
      f"epochs_ran={train_info['epochs_ran']}")
"""


FOURIER = r"""
import numpy as np, jax
from model import create_model, predict, save_model, load_model
from train import fit

rng = np.random.default_rng(2)
n, d = 384, 2
X = rng.uniform(0.0, 1.0, size=(n, d))
# Sharp-ish target — where Fourier features should help versus a plain MLP.
y = np.sin(8 * np.pi * X[:, 0]) * np.cos(4 * np.pi * X[:, 1]) + 0.03 * rng.standard_normal(n)

X_train, X_val, X_test = X[:300], X[300:340], X[340:]
y_train, y_val, y_test = y[:300], y[300:340], y[340:]

model, info = create_model(d_in=d, d_out=1, config={
    "width": 64, "depth": 3, "seed": 5,
    "fourier": True, "n_freqs": 32, "fourier_scale": 4.0,
})
assert info["method"] == "MLP_Fourier"
assert info["fourier"] is True and info["n_freqs"] == 32
model, train_info = fit(model, X_train, y_train, X_val, y_val,
                        {"max_epochs": 120, "patience": 40, "batch_size": 64, "lr": 3e-3, "seed": 5})

yp = np.array(predict(model, X_test))
assert yp.shape == (X_test.shape[0],), f"fourier single-output shape {yp.shape}"

import os
os.makedirs("artifacts_ff", exist_ok=True)
save_model(model, {**info, **train_info}, "artifacts_ff")
model2 = load_model("artifacts_ff")
yp2 = np.array(predict(model2, X_test))
assert np.allclose(yp, yp2, atol=0, rtol=0), "fourier save/load not bit-identical"

print(f"OK fourier: val_nrmse={train_info['val_nrmse']:.4f} "
      f"epochs_ran={train_info['epochs_ran']}")
"""


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        ws = _make_workspace(tmp)
        _run_case(ws, SINGLE_OUTPUT, "single-output + save/load + autodiff")
        _run_case(ws, MULTI_OUTPUT, "multi-output + save/load")
        _run_case(ws, FOURIER, "fourier features + save/load")
        print("\nALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
