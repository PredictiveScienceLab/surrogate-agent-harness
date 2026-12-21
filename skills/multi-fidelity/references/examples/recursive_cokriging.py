"""Recursive autoregressive co-kriging (Le Gratiet) — the ROBUST 2-fidelity fit.

Same autoregressive Kennedy-O'Hagan model as `cokriging_gp.py`,

    y_H(x) = rho * y_L(x) + delta(x),    delta ~ GP,

but fit RECURSIVELY instead of as one joint GP over augmented [x, f] inputs:

  1. fit a low-fidelity GP on the (abundant) LF data;
  2. fit the high-fidelity stage  y_H = rho * mu_L(x) + delta(x)  on the (few) HF
     points, where mu_L is the LF posterior mean. rho is initialised by least
     squares of y_H on mu_L(x_H), then refined with the discrepancy GP.

WHY THIS, NOT THE JOINT FIT (the lesson):
  The joint augmented-GP marginal likelihood is dominated by the many LF points.
  A joint optimizer therefore perfects the LF fit and leaves rho / the discrepancy
  almost unconstrained by the handful of HF points. On the Forrester benchmark
  (200 LF, 8 HF) the joint fit gave rho=0.45 and HF-test nRMSE 1.36 — WORSE than
  an HF-only GP baseline (0.061), i.e. negative transfer. The recursive fit below
  recovers rho=2.00 (the true coefficient) and nRMSE 0.0004. Splitting the stages
  makes the HF fit actually see the HF data. Prefer this whenever n_LF >> n_HF.

Dependencies: jax, tinygp, optax, equinox, numpy.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import equinox as eqx
from jax import lax
from tinygp import GaussianProcess, kernels, transforms


# ---- a single ExpSquared-ARD GP (used for both the LF level and delta) ------
def build_gp(p, X):
    k = jnp.exp(p["log_amp"]) * transforms.Linear(1.0 / jnp.exp(p["log_ls"]),
                                                  kernels.ExpSquared())
    return GaussianProcess(k, X, diag=jnp.exp(p["log_noise"]))


def _init(d, log_amp=0.0):
    return {"log_amp": jnp.asarray(log_amp), "log_ls": jnp.zeros((d,)),
            "log_noise": jnp.asarray(-5.0)}


def _lbfgs(nll, p0, iters=400):
    solver = optax.lbfgs()
    vg = optax.value_and_grad_from_state(nll)

    @eqx.filter_jit
    def step(carry, _):
        p, s = carry
        v, g = vg(p, state=s)
        u, s = solver.update(g, s, p, value=v, grad=g, value_fn=nll)
        return (optax.apply_updates(p, u), s), v

    (pT, _), losses = lax.scan(step, (p0, solver.init(p0)), xs=None, length=iters)
    return pT, float(losses[-1])


def _fit_single(X, y, *, restarts=6, iters=400, key=None, log_amp0=0.0):
    key = key if key is not None else jr.PRNGKey(0)
    nll = lambda p: -build_gp(p, X).log_probability(y)
    best, best_v = None, jnp.inf
    for r in range(restarts):
        key, sub = jr.split(key)
        p0 = _init(X.shape[1], log_amp0)
        if r:
            p0 = {**p0, "log_ls": 0.5 * jr.normal(sub, (X.shape[1],)) - 0.5}
        pT, v = _lbfgs(nll, p0, iters)
        if np.isfinite(v) and v < best_v:
            best, best_v = pT, v
    return best


def fit_recursive_cokriging(x_lf, y_lf, x_hf, y_hf, *, restarts=6, iters=400, seed=0):
    """Return a dict model fit on raw (un-normalized) 1-D+ inputs."""
    x_lf, x_hf = jnp.atleast_2d(x_lf), jnp.atleast_2d(x_hf)
    y_lf, y_hf = jnp.ravel(y_lf), jnp.ravel(y_hf)
    k_lf, k_hf = jr.split(jr.PRNGKey(seed))

    # stage 1: LF GP
    lf = _fit_single(x_lf, y_lf, restarts=restarts, iters=iters, key=k_lf,
                     log_amp0=float(jnp.log(jnp.std(y_lf) + 1e-12)))
    muL = lambda X: build_gp(lf, x_lf).condition(y_lf, X)[1].mean
    muL_hf = muL(x_hf)

    # stage 2: HF discrepancy stage, rho initialised by least squares
    rho0 = float(jnp.cov(jnp.stack([y_hf, muL_hf]))[0, 1] / (jnp.var(muL_hf) + 1e-12))
    amp0 = float(jnp.log(jnp.std(y_hf - rho0 * muL_hf) + 1e-12))

    def hf_nll(p):
        return -build_gp(p["delta"], x_hf).log_probability(y_hf - p["rho"] * muL_hf)

    best, best_v = None, jnp.inf
    for r in range(restarts):
        k_hf, sub = jr.split(k_hf)
        p0 = {"rho": jnp.asarray(rho0), "delta": _init(x_hf.shape[1], amp0)}
        if r:
            p0["delta"] = {**p0["delta"], "log_ls": 0.5 * jr.normal(sub, (x_hf.shape[1],))}
        pT, v = _lbfgs(hf_nll, p0, iters)
        if np.isfinite(v) and v < best_v:
            best, best_v = pT, v
    return {"lf": lf, "delta": best["delta"], "rho": best["rho"],
            "x_lf": x_lf, "y_lf": y_lf, "x_hf": x_hf, "y_hf": y_hf}


def predict_hf(model, X):
    """High-fidelity posterior mean at X (JAX-differentiable)."""
    X = jnp.atleast_2d(X)
    muL = lambda Z: build_gp(model["lf"], model["x_lf"]).condition(model["y_lf"], Z)[1].mean
    resid = model["y_hf"] - model["rho"] * muL(model["x_hf"])
    _, cond = build_gp(model["delta"], model["x_hf"]).condition(resid, X)
    return model["rho"] * muL(X) + cond.mean


# ---------------------------------------------------------------------------
# Demo: Forrester (2008) — 200 LF, 8 HF. Reproduces the rho=2.0, nRMSE~4e-4 result.
# ---------------------------------------------------------------------------
def _forrester_hf(x):
    return (6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0)


def _forrester_lf(x):
    return 0.5 * _forrester_hf(x) + 10.0 * (x - 0.5) - 5.0


def main():
    rng = np.random.default_rng(0)
    x_lf = np.sort(rng.uniform(0, 1, 200))
    x_hf = np.sort(rng.uniform(0, 1, 8))
    x_te = np.linspace(0, 1, 100)
    model = fit_recursive_cokriging(x_lf[:, None], _forrester_lf(x_lf),
                                    x_hf[:, None], _forrester_hf(x_hf))
    y_pred = np.asarray(predict_hf(model, x_te[:, None])).ravel()
    y_true = _forrester_hf(x_te)
    nrmse = np.sqrt(np.mean((y_pred - y_true) ** 2)) / np.std(y_true)
    g = jax.grad(lambda X: jnp.sum(predict_hf(model, X)))(jnp.asarray(x_te[:, None]))
    print(f"recursive co-kriging on Forrester: rho={float(model['rho']):.3f}, "
          f"HF-test nRMSE={nrmse:.4f}, grad_norm={float(jnp.linalg.norm(g)):.1f}")


if __name__ == "__main__":
    main()
