"""
tinygp_multifidelity_lightweight_example.py

Minimal two-level multifidelity GP (co-kriging / autoregressive Kennedy-O'Hagan)
implemented in tinygp + JAX.

Model
-----
Let fidelity f ∈ {0 (low), 1 (high)}.
We assume:
    y_L(x) ~ GP(0, k_L(x,x'))
    y_H(x) = rho * y_L(x) + δ(x),   δ ~ GP(0, k_δ(x,x')), independent of y_L

This induces the joint covariance over stacked observations z = [y_L; y_H]:
    Cov(y_L, y_L) = k_L
    Cov(y_L, y_H) = rho * k_L
    Cov(y_H, y_H) = rho^2 * k_L + k_δ

We implement this as a single GP over augmented inputs X̃ = [x, f],
with a custom kernel that applies the block structure above.

What this shows
---------------
- How to build a lightweight multifidelity GP in tinygp without external libraries.
- Joint hyperparameter training via negative log marginal likelihood (NLL).
- Conditioning and predicting HIGH-fidelity posterior at new x locations.

Dependencies
------------
pip install "jax[cpu]" tinygp equinox optax
(or your preferred JAX install)

Notes
-----
- Intentionally lightweight: no plots/diagnostics/bundles.
- This is a 2-fidelity example; extension to >2 fidelities typically uses LMC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr
from jax import lax, value_and_grad

import optax
import equinox as eqx

from tinygp import GaussianProcess, kernels, transforms


Params = Dict[str, jnp.ndarray]


# ----------------------------
# Synthetic multifidelity data
# ----------------------------
def make_synthetic_mf_data(
    key: jax.Array,
    n_low: int = 80,
    n_high: int = 25,
    x_dim: int = 1,
    noise_low: float = 0.05,
    noise_high: float = 0.02,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Return:
      X_aug: (N, x_dim+1) with last column fidelity in {0,1}
      y:     (N,)
      x_test: (N_test, x_dim)
      y_high_true_test: (N_test,) noiseless high-fidelity truth for sanity check
    """
    key_xl, key_xh, key_eps = jr.split(key, 3)

    # Inputs in [0, 1]
    x_low = jr.uniform(key_xl, (n_low, x_dim), minval=0.0, maxval=1.0)
    x_high = jr.uniform(key_xh, (n_high, x_dim), minval=0.0, maxval=1.0)

    # Define low/high truth (1D friendly; extendable to x_dim>1 with x[...,0])
    def f_low(x):
        t = x[..., 0]
        return jnp.sin(2.0 * jnp.pi * t) + 0.3 * jnp.cos(6.0 * jnp.pi * t)

    def f_high(x):
        t = x[..., 0]
        # high is a correlated but biased + higher-frequency version
        return (
            1.15 * jnp.sin(2.0 * jnp.pi * t)
            + 0.25 * jnp.cos(6.0 * jnp.pi * t)
            + 0.15 * jnp.sin(10.0 * jnp.pi * t)
            + 0.20 * (t - 0.5)
        )

    y_low_true = f_low(x_low)
    y_high_true = f_high(x_high)

    eps_low = noise_low * jr.normal(key_eps, (n_low,))
    eps_high = noise_high * jr.normal(key_eps, (n_high,))  # reuse ok for lightweight demo

    y_low = y_low_true + eps_low
    y_high = y_high_true + eps_high

    # Stack into augmented design matrix X_aug = [x, f]
    f0 = jnp.zeros((n_low, 1))
    f1 = jnp.ones((n_high, 1))
    X_low_aug = jnp.concatenate([x_low, f0], axis=1)
    X_high_aug = jnp.concatenate([x_high, f1], axis=1)

    X_aug = jnp.concatenate([X_low_aug, X_high_aug], axis=0)
    y = jnp.concatenate([y_low, y_high], axis=0)

    # Test points
    x_test = jnp.linspace(0.0, 1.0, 200).reshape(-1, 1)
    y_high_true_test = f_high(x_test)

    return X_aug, y, x_test, y_high_true_test


# ----------------------------
# Multifidelity kernel
# ----------------------------
@dataclass(frozen=True)
class TwoFidelityARKernel(kernels.Kernel):
    """
    Autoregressive 2-fidelity kernel on augmented inputs [x, f].

    X = [x_1..x_d, f], where f ∈ {0,1} (stored as float).
    """
    kL: kernels.Kernel
    kD: kernels.Kernel
    rho: jnp.ndarray  # scalar

    def evaluate(self, X1: jnp.ndarray, X2: jnp.ndarray) -> jnp.ndarray:
        x1, f1 = X1[:-1], X1[-1]
        x2, f2 = X2[:-1], X2[-1]

        kL = self.kL.evaluate(x1, x2)
        kD = self.kD.evaluate(x1, x2)

        # Indicators
        f1_is0 = jnp.equal(f1, 0.0)
        f2_is0 = jnp.equal(f2, 0.0)
        f1_is1 = jnp.equal(f1, 1.0)
        f2_is1 = jnp.equal(f2, 1.0)

        # Block structure
        # LL
        ll = kL
        # LH / HL
        lh = self.rho * kL
        # HH
        hh = (self.rho ** 2) * kL + kD

        # Select based on fidelities
        # Cases: (0,0)->ll; (0,1)->lh; (1,0)->lh; (1,1)->hh
        return jnp.where(
            f1_is0 & f2_is0,
            ll,
            jnp.where(
                (f1_is0 & f2_is1) | (f1_is1 & f2_is0),
                lh,
                hh,
            ),
        )


# ----------------------------
# GP construction + training
# ----------------------------
def init_params(x_dim: int) -> Params:
    return {
        # Low-fidelity kernel hyperparams
        "log_amp_L": jnp.array(0.0),
        "log_ls_L": jnp.zeros((x_dim,)),
        # Discrepancy kernel hyperparams
        "log_amp_D": jnp.array(-0.5),
        "log_ls_D": jnp.zeros((x_dim,)),
        # Autoregressive scaling (rho unconstrained)
        "rho_raw": jnp.array(0.8),
        # Noise variances per fidelity
        "log_noise_L": jnp.array(-5.0),
        "log_noise_H": jnp.array(-6.0),
    }


def build_gp(params: Params, X_aug: jnp.ndarray) -> GaussianProcess:
    x_dim = X_aug.shape[1] - 1

    ampL = jnp.exp(params["log_amp_L"])
    lsL = jnp.exp(params["log_ls_L"])
    ampD = jnp.exp(params["log_amp_D"])
    lsD = jnp.exp(params["log_ls_D"])
    rho = params["rho_raw"]  # allow negative if needed

    # Base RBF kernels with ARD
    kL = ampL * transforms.Linear(1.0 / lsL, kernels.ExpSquared())
    kD = ampD * transforms.Linear(1.0 / lsD, kernels.ExpSquared())

    kernel = TwoFidelityARKernel(kL=kL, kD=kD, rho=rho)

    # Heteroscedastic diag noise via per-point variance chosen from fidelity label
    noise_L = jnp.exp(params["log_noise_L"])
    noise_H = jnp.exp(params["log_noise_H"])
    f = X_aug[:, -1]
    diag = jnp.where(jnp.equal(f, 0.0), noise_L, noise_H)

    return GaussianProcess(kernel=kernel, X=X_aug, diag=diag)


def nll(params: Params, X_aug: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    gp = build_gp(params, X_aug)
    return -gp.log_probability(y)


def train_mf_gp(
    X_aug: jnp.ndarray,
    y: jnp.ndarray,
    *,
    num_iters: int = 200,
) -> Tuple[Params, jnp.ndarray]:
    """Train the multi-fidelity GP with JAX-native L-BFGS on the log marginal
    likelihood. L-BFGS is the right tool for exact GP hyperparameter NLL
    surfaces (smooth, low-dim, well-curvatured)."""
    params0 = init_params(x_dim=X_aug.shape[1] - 1)

    def f(params):
        return nll(params, X_aug, y)

    solver = optax.lbfgs()
    value_and_grad_fn = optax.value_and_grad_from_state(f)

    @eqx.filter_jit
    def step(carry, _):
        params, state = carry
        value, grad = value_and_grad_fn(params, state=state)
        updates, state = solver.update(
            grad, state, params, value=value, grad=grad, value_fn=f)
        params = optax.apply_updates(params, updates)
        return (params, state), value

    init_state = solver.init(params0)
    (paramsT, _), losses = lax.scan(
        step, (params0, init_state), xs=None, length=num_iters)
    return paramsT, losses


def predict_high_fidelity(
    params: Params,
    X_aug_train: jnp.ndarray,
    y_train: jnp.ndarray,
    x_test: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Predict y_H(x_test) posterior mean/variance given joint observations.
    """
    # Build test augmented inputs with fidelity = 1
    f1 = jnp.ones((x_test.shape[0], 1))
    X_aug_test = jnp.concatenate([x_test, f1], axis=1)

    gp = build_gp(params, X_aug_train)
    _, cond_gp = gp.condition(y_train, X_aug_test)
    return cond_gp.mean, cond_gp.variance


def main():
    key = jr.PRNGKey(0)
    X_aug, y, x_test, y_high_true_test = make_synthetic_mf_data(key)

    params, losses = train_mf_gp(X_aug, y, num_iters=200)

    mean_H, var_H = predict_high_fidelity(params, X_aug, y, x_test)

    rmse = jnp.sqrt(jnp.mean((mean_H - y_high_true_test) ** 2))
    print("Two-fidelity AR (Kennedy-O'Hagan) GP with tinygp")
    print(f"Train N: {X_aug.shape[0]} (low+high), x_dim: {X_aug.shape[1]-1}")
    print("Trained params (summary):")
    print(
        {
            "amp_L": float(jnp.exp(params["log_amp_L"])),
            "ls_L": jnp.exp(params["log_ls_L"]),
            "amp_D": float(jnp.exp(params["log_amp_D"])),
            "ls_D": jnp.exp(params["log_ls_D"]),
            "rho": float(params["rho_raw"]),
            "noise_L": float(jnp.exp(params["log_noise_L"])),
            "noise_H": float(jnp.exp(params["log_noise_H"])),
        }
    )
    print(f"Final NLL: {float(losses[-1]):.4f}")
    print(f"High-fidelity test RMSE (posterior mean): {float(rmse):.4f}")
    print(f"Posterior std (median): {float(jnp.median(jnp.sqrt(var_H))):.4f}")


if __name__ == "__main__":
    main()
