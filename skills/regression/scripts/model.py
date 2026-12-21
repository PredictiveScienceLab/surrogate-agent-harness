"""Regression model — ships with a working GP-ARD baseline.

The default works out of the box: Matérn 5/2 GP with ARD in pure JAX.
The agent CAN replace these functions to try a different method.

Device-agnostic: runs on whatever JAX sees (CPU locally, GPU/TPU on cluster).
For float64-weak GPUs, set JAX_ENABLE_X64=False; for Cholesky-heavy GP fits,
float64 is recommended.

Requirements: numpy, jax, optax.
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax


def _canonicalize_y(y):
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        return y[:, 0]
    if y.ndim not in (1, 2):
        raise ValueError(f"Y must be 1D or 2D, got shape {y.shape}")
    return y


# ---------------------------------------------------------------------------
# Pure JAX kernel and NLL — no `self`, vmap/jit-friendly.
# ---------------------------------------------------------------------------

def _matern52_K(X1, X2, log_ls, log_sv):
    ls = jnp.exp(log_ls)
    sv = jnp.exp(log_sv)
    X1s, X2s = X1 / ls, X2 / ls
    sq = (jnp.sum(X1s ** 2, axis=1)[:, None]
          + jnp.sum(X2s ** 2, axis=1)[None, :]
          - 2 * X1s @ X2s.T)
    sq = jnp.maximum(sq, 1e-30)
    r = jnp.sqrt(sq)
    s5r = jnp.sqrt(5.0) * r
    return sv * (1 + s5r + 5.0 / 3.0 * sq) * jnp.exp(-s5r)


def _jitter(log_sv):
    """Scale-aware Cholesky jitter: 1e-6 relative to signal variance, floored at 1e-8."""
    return jnp.maximum(1e-6 * jnp.exp(log_sv), 1e-8)


def _nlml(params, X, Y, d_in):
    log_ls = params[:d_in]
    log_sv = params[d_in]
    log_nv = params[d_in + 1]
    n = X.shape[0]
    K = _matern52_K(X, X, log_ls, log_sv)
    K = K + (jnp.exp(log_nv) + _jitter(log_sv)) * jnp.eye(n)
    L = jnp.linalg.cholesky(K)
    alpha = jax.scipy.linalg.solve_triangular(
        L.T, jax.scipy.linalg.solve_triangular(L, Y, lower=True), lower=False)
    return (0.5 * jnp.dot(Y, alpha)
            + jnp.sum(jnp.log(jnp.diag(L)))
            + 0.5 * n * jnp.log(2 * jnp.pi))


_LBFGS_GTOL = 1e-5  # converged when ||grad||_2 < this


def _fit_one(p0, X, Y, d_in, max_iter):
    """Single L-BFGS run with `lax.cond` early stop on the GP marginal
    likelihood. Sequential restarts (caller in Python loop) — `cond` actually
    skips work, unlike under vmap where it becomes select."""
    def f(p):
        return _nlml(p, X, Y, d_in)

    solver = optax.lbfgs()
    value_and_grad_fn = optax.value_and_grad_from_state(f)

    def real_step(params, state):
        value, grad = value_and_grad_fn(params, state=state)
        updates, new_state = solver.update(
            grad, state, params, value=value, grad=grad, value_fn=f)
        new_params = optax.apply_updates(params, updates)
        gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grad)))
        converged = gnorm < _LBFGS_GTOL
        return new_params, new_state, value, converged

    def no_step(params, state):
        # Cheap skip once converged. Value is sentinel; final cost recomputed below.
        return params, state, jnp.float64(jnp.inf), jnp.bool_(True)

    def step(carry, _):
        params, state, converged = carry
        new_params, new_state, value, new_conv = jax.lax.cond(
            converged, no_step, real_step, params, state)
        return (new_params, new_state, new_conv), value

    init_state = solver.init(p0)
    (params_final, _, _), _ = jax.lax.scan(
        step, (p0, init_state, jnp.bool_(False)), None, length=max_iter)
    final_val = f(params_final)
    final = jnp.where(jnp.isfinite(final_val), final_val, jnp.inf)
    return params_final, final


def _solve_alpha(X, Y, log_ls, log_sv, log_nv):
    n = X.shape[0]
    K = _matern52_K(X, X, log_ls, log_sv) + (jnp.exp(log_nv) + _jitter(log_sv)) * jnp.eye(n)
    L = jnp.linalg.cholesky(K)
    return jax.scipy.linalg.solve_triangular(
        L.T, jax.scipy.linalg.solve_triangular(L, Y, lower=True), lower=False)


def _make_inits(d_in, n_restarts, log_ls, log_sv, log_nv, key):
    p_zero = jnp.concatenate([log_ls, log_sv[None], log_nv[None]])[None, :]
    if n_restarts <= 1:
        return p_zero
    subkeys = jax.random.split(key, n_restarts - 1)
    rand = jax.vmap(lambda k: jax.random.normal(k, (d_in + 2,)) * 0.5)(subkeys)
    return jnp.concatenate([p_zero, rand], axis=0)


# ---------------------------------------------------------------------------
# JIT-cached entry points. d_in / max_iter are static; the optax/scan body
# compiles once per (n, d_in, max_iter) signature. Restarts are sequenced in
# Python so the in-scan `lax.cond` early-stop actually skips work — under
# vmap, `cond` collapses to `select` and both branches run, defeating the
# early-exit. Multi-output vmap is fine (no in-output cond).
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("d_in", "max_iter"))
def _fit_one_jit(p0, X, Y, d_in, max_iter):
    return _fit_one(p0, X, Y, d_in, max_iter)


@partial(jax.jit, static_argnames=("d_in", "max_iter"))
def _fit_batch_multi(P0_per_output, X, Y, d_in, max_iter):
    """One restart per output via vmap. P0_per_output: (d_out, d_in+2). Y: (n, d_out).

    Multiple restarts for multi-output go through a Python loop in MultiOutputGP.fit
    (one vmap'd call per restart) so each restart still benefits from early-stop.
    """
    def fit_one_output(p0, y_col):
        return _fit_one(p0, X, y_col, d_in, max_iter)
    return jax.vmap(fit_one_output, in_axes=(0, 1))(P0_per_output, Y)


@jax.jit
def _solve_alpha_batched(X, Y, log_lengthscales, log_signal_var, log_noise_var):
    """Y: (n, d_out); per-output kernels with their own hyperparameters."""
    return jax.vmap(_solve_alpha, in_axes=(None, 1, 0, 0, 0))(
        X, Y, log_lengthscales, log_signal_var, log_noise_var)


@jax.jit
def _predict_mean_single(X_new, X_train, log_ls, log_sv, alpha):
    return _matern52_K(X_new, X_train, log_ls, log_sv) @ alpha


@jax.jit
def _predict_mean_multi(X_new, X_train, log_ls, log_sv, alpha):
    """Per-output prediction. log_ls (d_out, d_in); log_sv (d_out,); alpha (d_out, n)."""
    def predict_one(ls, sv, a):
        return _matern52_K(X_new, X_train, ls, sv) @ a
    preds = jax.vmap(predict_one, in_axes=(0, 0, 0))(log_ls, log_sv, alpha)
    return preds.T  # (n_new, d_out)


# ---------------------------------------------------------------------------
# Default: Exact GP with Matérn 5/2 ARD (single-output)
# ---------------------------------------------------------------------------

class ExactGP:
    def __init__(self, d_in):
        self.d_in = d_in
        self.log_lengthscales = jnp.zeros(d_in)
        self.log_signal_var = jnp.array(0.0)
        self.log_noise_var = jnp.array(-6.0)
        self.X_train = None
        self.Y_train = None
        self.alpha = None

    def kernel(self, X1, X2):
        return _matern52_K(X1, X2, self.log_lengthscales, self.log_signal_var)

    def fit(self, X, Y, n_restarts=3, max_iter=200, seed=42):
        X = jnp.asarray(X)
        Y = jnp.asarray(Y).ravel()
        d_in = self.d_in

        P0 = _make_inits(d_in, n_restarts,
                         self.log_lengthscales,
                         self.log_signal_var,
                         self.log_noise_var,
                         jax.random.PRNGKey(seed))

        # Python loop over restarts: JIT-cached _fit_one_jit compiles once, then
        # each restart runs with `lax.cond` early-stop actually skipping work.
        best_params, best_nlml = None, np.inf
        for r in range(int(P0.shape[0])):
            params_r, nlml_r = _fit_one_jit(P0[r], X, Y, d_in, max_iter)
            nlml_r_f = float(nlml_r)
            if np.isfinite(nlml_r_f) and nlml_r_f < best_nlml:
                best_nlml = nlml_r_f
                best_params = params_r
        if best_params is None:
            raise RuntimeError("All GP optimization restarts failed (non-finite NLL).")
        best = best_params

        self.log_lengthscales = best[:d_in]
        self.log_signal_var = best[d_in]
        self.log_noise_var = best[d_in + 1]
        self.X_train = X
        self.Y_train = Y
        self.alpha = _solve_alpha(X, Y,
                                  self.log_lengthscales,
                                  self.log_signal_var,
                                  self.log_noise_var)

        return {"nlml": best_nlml,
                "lengthscales": np.exp(np.array(self.log_lengthscales)).tolist(),
                "signal_var": float(jnp.exp(self.log_signal_var)),
                "noise_var": float(jnp.exp(self.log_noise_var))}

    def predict(self, X_new):
        return self.predict_mean(X_new)

    def predict_mean(self, X_new):
        return _predict_mean_single(
            jnp.asarray(X_new), self.X_train,
            self.log_lengthscales, self.log_signal_var, self.alpha)


# ---------------------------------------------------------------------------
# Multi-output: independent GPs, batched across outputs via vmap.
# ---------------------------------------------------------------------------

class MultiOutputGP:
    """Independent GP per output dim. State is batched on a leading d_out axis."""

    def __init__(self, d_in, d_out):
        self.d_in = d_in
        self.d_out = d_out
        self.log_lengthscales = jnp.zeros((d_out, d_in))
        self.log_signal_var = jnp.zeros(d_out)
        self.log_noise_var = jnp.full((d_out,), -6.0)
        self.X_train = None
        self.Y_train = None
        self.alpha = None  # (d_out, n)

    def fit(self, X, Y, n_restarts=3, max_iter=200, seed=42):
        X = jnp.asarray(X)
        Y = jnp.asarray(Y)
        if Y.ndim != 2 or Y.shape[1] != self.d_out:
            raise ValueError(f"Y must be (n, {self.d_out}); got {Y.shape}")
        d_in, d_out = self.d_in, self.d_out

        out_keys = jax.random.split(jax.random.PRNGKey(seed), d_out)

        # (d_out, n_restarts, d_in+2) init grid.
        P0_per_output = jax.vmap(
            lambda k, ls0, sv0, nv0: _make_inits(d_in, n_restarts, ls0, sv0, nv0, k)
        )(out_keys, self.log_lengthscales, self.log_signal_var, self.log_noise_var)

        # Python loop over restarts; vmap over outputs inside each call. Per-output
        # early-stop fires whenever every output in the batch has converged — still
        # a big win on CPU vs. the original fixed-iteration scan.
        best_params = None
        best_nlmls = np.full((d_out,), np.inf)
        n_rest = int(P0_per_output.shape[1])
        for r in range(n_rest):
            P0_r = P0_per_output[:, r, :]  # (d_out, d_in+2)
            params_r, nlmls_r = _fit_batch_multi(P0_r, X, Y, d_in, max_iter)
            nlmls_r_np = np.array(nlmls_r)
            if best_params is None:
                best_params = np.array(params_r)
                best_nlmls = np.where(np.isfinite(nlmls_r_np), nlmls_r_np, np.inf)
            else:
                params_r_np = np.array(params_r)
                improved = np.isfinite(nlmls_r_np) & (nlmls_r_np < best_nlmls)
                best_params = np.where(improved[:, None], params_r_np, best_params)
                best_nlmls = np.where(improved, nlmls_r_np, best_nlmls)

        if not np.all(np.isfinite(best_nlmls)):
            raise RuntimeError("Some GP outputs failed to fit (non-finite NLL).")

        all_params = jnp.asarray(best_params)
        all_nlmls = jnp.asarray(best_nlmls)
        self.log_lengthscales = all_params[:, :d_in]
        self.log_signal_var = all_params[:, d_in]
        self.log_noise_var = all_params[:, d_in + 1]
        self.X_train = X
        self.Y_train = Y

        self.alpha = _solve_alpha_batched(
            X, Y, self.log_lengthscales, self.log_signal_var, self.log_noise_var)

        infos = []
        ls_per = np.exp(np.array(self.log_lengthscales))
        sv_per = np.array(jnp.exp(self.log_signal_var))
        nv_per = np.array(jnp.exp(self.log_noise_var))
        nlml_per = np.array(all_nlmls)
        for j in range(d_out):
            infos.append({"nlml": float(nlml_per[j]),
                          "lengthscales": ls_per[j].tolist(),
                          "signal_var": float(sv_per[j]),
                          "noise_var": float(nv_per[j])})
        return {"per_output": infos,
                "lengthscales_per_output": [i["lengthscales"] for i in infos]}

    def predict(self, X_new):
        return self.predict_mean(X_new)

    def predict_mean(self, X_new):
        return _predict_mean_multi(
            jnp.asarray(X_new), self.X_train,
            self.log_lengthscales, self.log_signal_var, self.alpha)


# ---------------------------------------------------------------------------
# Normalization wrapper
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
# Public API
# ---------------------------------------------------------------------------

def create_model(d_in, d_out, config):
    if d_out == 1:
        gp = ExactGP(d_in)
    else:
        gp = MultiOutputGP(d_in, d_out)
    return gp, {"method": "GP_Matern52_ARD", "d_in": d_in, "d_out": d_out}


def predict(model, X):
    X = jnp.array(X)
    if hasattr(model, "predict"):
        return model.predict(X)
    if hasattr(model, "predict_mean"):
        return model.predict_mean(X)
    raise AttributeError("Model must implement predict() or predict_mean().")


def save_model(model, metadata, path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    (p / "model_info.json").write_text(json.dumps(metadata, indent=2, default=str))

    inner = model.model if isinstance(model, NormalizedModel) else model

    if isinstance(inner, MultiOutputGP):
        np.savez(p / "mogp_state.npz",
                 log_lengthscales=np.array(inner.log_lengthscales),
                 log_signal_var=np.array(inner.log_signal_var),
                 log_noise_var=np.array(inner.log_noise_var),
                 X_train=np.array(inner.X_train),
                 Y_train=np.array(inner.Y_train),
                 alpha=np.array(inner.alpha))
    else:
        np.savez(p / "gp_state.npz",
                 log_lengthscales=np.array(inner.log_lengthscales),
                 log_signal_var=np.array(inner.log_signal_var),
                 log_noise_var=np.array(inner.log_noise_var),
                 X_train=np.array(inner.X_train),
                 Y_train=np.array(inner.Y_train),
                 alpha=np.array(inner.alpha))

    if isinstance(model, NormalizedModel):
        np.savez(p / "normalization.npz",
                 x_min=np.array(model.x_min), x_range=np.array(model.x_range),
                 y_mean=np.array(model.y_mean), y_std=np.array(model.y_std))


def load_model(path):
    p = Path(path)
    info = json.loads((p / "model_info.json").read_text())
    d_out = info.get("d_out", 1)

    if d_out > 1:
        s = np.load(p / "mogp_state.npz")
        mogp = MultiOutputGP(info["d_in"], d_out)
        mogp.log_lengthscales = jnp.array(s["log_lengthscales"])
        mogp.log_signal_var = jnp.array(s["log_signal_var"])
        mogp.log_noise_var = jnp.array(s["log_noise_var"])
        mogp.X_train = jnp.array(s["X_train"])
        mogp.Y_train = jnp.array(s["Y_train"])
        mogp.alpha = jnp.array(s["alpha"])
        inner = mogp
    else:
        s = np.load(p / "gp_state.npz")
        gp = ExactGP(s["log_lengthscales"].shape[0])
        gp.log_lengthscales = jnp.array(s["log_lengthscales"])
        gp.log_signal_var = jnp.array(s["log_signal_var"])
        gp.log_noise_var = jnp.array(s["log_noise_var"])
        gp.X_train = jnp.array(s["X_train"])
        gp.Y_train = jnp.array(s["Y_train"])
        gp.alpha = jnp.array(s["alpha"])
        inner = gp

    if (p / "normalization.npz").exists():
        n = np.load(p / "normalization.npz")
        return NormalizedModel(inner, n["x_min"], n["x_range"], n["y_mean"], n["y_std"])
    return inner
