"""NN regression — Equinox MLP with an optional Fourier-features prefix.

Drop-in replacement for the GP baseline. Pair with `train_nn.py`: copy both
into the workspace as `model.py` and `train.py`.

Multi-output is native (`out_size=d_out`). No independent-model loop, unlike
the GP path.

Requirements: numpy, jax, equinox, optax.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx


# ---------------------------------------------------------------------------
# Fourier features: Gaussian random projection + cos/sin. Flagged on for
# functions with sharp features (the spectral-bias mitigation that nn.md
# previously delegated to jifty). 2 * n_freqs output dims.
# ---------------------------------------------------------------------------

class FourierFeatures(eqx.Module):
    B: jax.Array  # (n_freqs, d_in)
    n_freqs: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)

    def __init__(self, d_in: int, n_freqs: int, scale: float, key):
        self.B = jax.random.normal(key, (n_freqs, d_in)) * scale
        self.n_freqs = n_freqs
        self.scale = scale

    def __call__(self, x):
        proj = 2.0 * jnp.pi * (self.B @ x)
        return jnp.concatenate([jnp.cos(proj), jnp.sin(proj)])


class MLPRegressor(eqx.Module):
    mlp: eqx.nn.MLP
    fourier: Optional[FourierFeatures]
    d_in: int = eqx.field(static=True)
    d_out: int = eqx.field(static=True)

    def __init__(
        self,
        d_in: int,
        d_out: int,
        width: int,
        depth: int,
        fourier: bool,
        n_freqs: int,
        fourier_scale: float,
        key,
    ):
        self.d_in = d_in
        self.d_out = d_out
        k_ff, k_mlp = jax.random.split(key)
        if fourier:
            self.fourier = FourierFeatures(d_in, n_freqs, fourier_scale, k_ff)
            in_size = 2 * n_freqs
        else:
            self.fourier = None
            in_size = d_in
        self.mlp = eqx.nn.MLP(
            in_size=in_size,
            out_size=d_out,
            width_size=width,
            depth=depth,
            activation=jax.nn.silu,
            key=k_mlp,
        )

    def __call__(self, x):
        # x is a single sample (d_in,); batch with jax.vmap in predict().
        if self.fourier is not None:
            x = self.fourier(x)
        return self.mlp(x)


# ---------------------------------------------------------------------------
# Normalization wrapper — mirrors model.py so train_nn.py + this file together
# are fully self-contained when copied as model.py / train.py.
# ---------------------------------------------------------------------------

class NormalizedModel:
    def __init__(self, model, x_min, x_range, y_mean, y_std):
        self.model = model
        self.x_min = jnp.array(x_min)
        self.x_range = jnp.array(jnp.where(jnp.array(x_range) < 1e-30, 1.0, x_range))
        self.y_mean = jnp.array(y_mean)
        self.y_std = jnp.array(jnp.where(jnp.array(y_std) < 1e-30, 1.0, y_std))

    def predict(self, X):
        X_n = (jnp.array(X) - self.x_min) / self.x_range
        Y_n = predict(self.model, X_n)
        return Y_n * self.y_std + self.y_mean


# ---------------------------------------------------------------------------
# Public API expected by run.py (matches the regression-skill contract).
# ---------------------------------------------------------------------------

def create_model(d_in, d_out, config):
    width = int(config.get("width", 128))
    depth = int(config.get("depth", 3))
    fourier = bool(config.get("fourier", False))
    n_freqs = int(config.get("n_freqs", 64))
    fourier_scale = float(config.get("fourier_scale", 1.0))
    seed = int(config.get("seed", 42))
    key = jax.random.PRNGKey(seed)
    model = MLPRegressor(
        d_in=d_in,
        d_out=d_out,
        width=width,
        depth=depth,
        fourier=fourier,
        n_freqs=n_freqs,
        fourier_scale=fourier_scale,
        key=key,
    )
    info = {
        "method": "MLP_Fourier" if fourier else "MLP",
        "d_in": d_in,
        "d_out": d_out,
        "width": width,
        "depth": depth,
        "activation": "silu",
        "fourier": fourier,
        "n_freqs": n_freqs if fourier else None,
        "fourier_scale": fourier_scale if fourier else None,
    }
    return model, info


def predict(model, X):
    X = jnp.asarray(X)
    if isinstance(model, NormalizedModel):
        return model.predict(X)
    # Raw MLPRegressor: vmap over the leading sample axis.
    Y = jax.vmap(model)(X)  # (n, d_out)
    if getattr(model, "d_out", Y.shape[-1]) == 1:
        return Y[:, 0]
    return Y


def save_model(model, metadata, path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    (p / "model_info.json").write_text(json.dumps(metadata, indent=2, default=str))

    inner = model.model if isinstance(model, NormalizedModel) else model
    eqx.tree_serialise_leaves(p / "nn_state.eqx", inner)

    if isinstance(model, NormalizedModel):
        np.savez(
            p / "normalization.npz",
            x_min=np.array(model.x_min),
            x_range=np.array(model.x_range),
            y_mean=np.array(model.y_mean),
            y_std=np.array(model.y_std),
        )


def load_model(path):
    p = Path(path)
    info = json.loads((p / "model_info.json").read_text())
    skeleton, _ = create_model(
        info["d_in"],
        info["d_out"],
        {
            "width": info["width"],
            "depth": info["depth"],
            "fourier": bool(info.get("fourier", False)),
            "n_freqs": info.get("n_freqs") or 64,
            "fourier_scale": info.get("fourier_scale") or 1.0,
            "seed": 0,
        },
    )
    inner = eqx.tree_deserialise_leaves(p / "nn_state.eqx", skeleton)
    if (p / "normalization.npz").exists():
        n = np.load(p / "normalization.npz")
        return NormalizedModel(inner, n["x_min"], n["x_range"], n["y_mean"], n["y_std"])
    return inner
