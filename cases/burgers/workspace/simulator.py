"""1D viscous Burgers equation solver — JAX FVM, vendored from PDEBench.

Solves:  u_t + (u^2/2)_x = (nu/pi) * u_xx
on x in [0, 1] with periodic boundary conditions and randomly generated
multi-mode initial conditions.

Numerical scheme:
- Cell-centered finite volume, MUSCL second-order reconstruction with van-Leer
  limiter, upwind flux, second-order Runge-Kutta in time, CFL-adaptive dt.
- Initial conditions: sum of up to 4 sinusoidal modes with random amplitudes
  and phases, occasionally |.|-rectified and/or windowed (matches PDEBench's
  `init_multi`).

Source: vendored and reorganized from
https://github.com/pdebench/PDEBench data_gen_NLE/{utils.py, BurgersEq/burgers_multi_solution_Hydra.py}
with the .loc[idx].set(...) -> .at[idx].set(...) typo fix from our fork.

LICENSE: The original PDEBench data_gen_NLE/ source is under NEC Laboratories
Europe's academic-only license (ACADEMIC OR NON-PROFIT ORGANIZATION
NONCOMMERCIAL RESEARCH USE ONLY). This file is a derivative work used for
academic research and inherits that license. Author of upstream code:
Makoto Takamoto (NEC Laboratories Europe). Do not redistribute outside
non-commercial research contexts.
"""
from __future__ import annotations

from math import ceil

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, nn, random, vmap


# ---------------------------------------------------------------------------
# Initial-condition generator (vendored from utils.init_multi)
# ---------------------------------------------------------------------------
def _init_multi(xc, numbers, k_tot=4, init_key=2022, num_choice_k=2):
    def _pass(carry):
        return carry

    def select_A(carry):
        def _abs(value):
            return jnp.abs(value)
        cond, value = carry
        value = lax.cond(cond == 1, _abs, _pass, value)
        return cond, value

    def select_W(carry):
        def _window(c):
            xx, val, xL, xR, trns = c
            val = 0.5 * (jnp.tanh((xx - xL) / trns) - jnp.tanh((xx - xR) / trns))
            return xx, val, xL, xR, trns
        cond, value, xx, xL, xR, trns = carry
        c = xx, value, xL, xR, trns
        xx, value, xL, xR, trns = lax.cond(cond == 1, _window, _pass, c)
        return cond, value, xx, xL, xR, trns

    key = random.PRNGKey(init_key)
    selected = random.randint(key, shape=[numbers, num_choice_k], minval=0, maxval=k_tot)
    selected = nn.one_hot(selected, k_tot, dtype=int).sum(axis=1)
    kk = jnp.pi * 2.0 * jnp.arange(1, k_tot + 1) * selected / (xc[-1] - xc[0])
    amp = random.uniform(key, shape=[numbers, k_tot, 1])
    key, _ = random.split(key)
    phs = 2.0 * jnp.pi * random.uniform(key, shape=[numbers, k_tot, 1])
    _u = amp * jnp.sin(kk[:, :, None] * xc[None, None, :] + phs)
    _u = jnp.sum(_u, axis=1)

    cond = random.choice(key, 2, p=jnp.array([0.9, 0.1]), shape=([numbers]))
    cond, _u = vmap(select_A, 0, 0)((cond, _u))
    sgn = random.choice(key, a=jnp.array([1, -1]), shape=([numbers, 1]))
    _u *= sgn

    key, _ = random.split(key)
    cond = random.choice(key, 2, p=jnp.array([0.9, 0.1]), shape=([numbers]))
    _xc = jnp.repeat(xc[None, :], numbers, axis=0)
    mask = jnp.ones_like(_xc)
    xL = random.uniform(key, shape=([numbers]), minval=0.1, maxval=0.45)
    xR = random.uniform(key, shape=([numbers]), minval=0.55, maxval=0.9)
    trns = 0.01 * jnp.ones_like(cond)
    cond, mask, _xc, xL, xR, trns = vmap(select_W, 0, 0)((cond, mask, _xc, xL, xR, trns))
    _u *= mask
    return _u


# ---------------------------------------------------------------------------
# FVM kernels (vendored from utils.{bc, limiting, Courant, Courant_diff})
# ---------------------------------------------------------------------------
def _bc_periodic(u, Ncell):
    _u = jnp.zeros(Ncell + 4)
    _u = _u.at[2:Ncell + 2].set(u)
    _u = _u.at[0:2].set(u[-2:])
    _u = _u.at[Ncell + 2:Ncell + 4].set(u[0:2])
    return _u


def _VLlimiter(a, b, c, alpha=2.0):
    return (
        jnp.sign(c)
        * (0.5 + 0.5 * jnp.sign(a * b))
        * jnp.minimum(alpha * jnp.minimum(jnp.abs(a), jnp.abs(b)), jnp.abs(c))
    )


def _limiting(u, Ncell, if_second_order):
    du_L = u[1:Ncell + 3] - u[0:Ncell + 2]
    du_R = u[2:Ncell + 4] - u[1:Ncell + 3]
    du_M = (u[2:Ncell + 4] - u[0:Ncell + 2]) * 0.5
    gradu = _VLlimiter(du_L, du_R, du_M) * if_second_order
    uL, uR = jnp.zeros_like(u), jnp.zeros_like(u)
    uL = uL.at[1:Ncell + 3].set(u[1:Ncell + 3] - 0.5 * gradu)
    uR = uR.at[1:Ncell + 3].set(u[1:Ncell + 3] + 0.5 * gradu)
    return uL, uR


def _courant(u, dx):
    return dx / (jnp.max(jnp.abs(u)) + 1.0e-8)


def _courant_diff(dx, epsilon=1.0e-3):
    return 0.5 * dx ** 2 / (epsilon + 1.0e-8)


# ---------------------------------------------------------------- call log
def _log_call(n_samples, **params):
    """Append one JSON line per simulate() call to $SIM_CALL_LOG, else
    sim_calls.jsonl beside this file.  Calls are logged, never capped
    (added 2026-11-21; the solver itself is unchanged)."""
    import json, os, time
    if os.environ.get("SIM_LOG_DISABLE") == "1":  # host-side golden generation only
        return
    path = os.environ.get("SIM_CALL_LOG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_calls.jsonl")
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps({"ts": time.time(), "phase": "start", "pid": os.getpid(),
                                 "n_samples": int(n_samples), **params}) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Public simulate() API
# ---------------------------------------------------------------------------
def simulate(
    nu: float = 0.01,
    seed: int = 2022,
    n_samples: int = 1,
    nx: int = 1024,
    t_final: float = 2.0,
    dt_save: float = 0.01,
    x_left: float = 0.0,
    x_right: float = 1.0,
    CFL: float = 0.25,
    show_steps: int = 100,
) -> dict:
    """Generate `n_samples` trajectories of 1D viscous Burgers.

    Parameters
    ----------
    nu : float
        Viscosity coefficient (PDEBench uses 0.001, 0.01, 0.1, 1.0).
    seed : int
        Seed for the random initial-condition generator. Same seed -> same
        ensemble. Different seeds -> independent ensembles.
    n_samples : int
        Number of independent trajectories to generate.
    nx : int
        Number of spatial cells (PDEBench default 1024).
    t_final : float
        Final simulation time (PDEBench default 2.0).
    dt_save : float
        Save interval (PDEBench default 0.01 -> 201 saved timesteps).

    Returns
    -------
    dict with keys:
        x : np.ndarray, shape (nx,)        spatial cell centers
        t : np.ndarray, shape (n_t,)        saved time values
        u : np.ndarray, shape (n_samples, n_t, nx)   solution field
    """
    _log_call(n_samples, nu=nu, seed=seed, nx=nx, t_final=t_final, dt_save=dt_save)
    dx = (x_right - x_left) / nx
    dx_inv = 1.0 / dx
    pi_inv = 1.0 / jnp.pi
    xe = jnp.linspace(x_left, x_right, nx + 1)
    xc = xe[:-1] + 0.5 * dx
    it_tot = ceil((t_final - 0.0) / dt_save) + 1
    tc = jnp.arange(it_tot) * dt_save

    @jax.jit
    def _flux(u_full):
        uL, uR = _limiting(u_full, nx, if_second_order=1.0)
        fL = 0.5 * uL ** 2
        fR = 0.5 * uR ** 2
        f_upwd = 0.5 * (
            fR[1:nx + 2]
            + fL[2:nx + 3]
            - 0.5 * jnp.abs(uL[2:nx + 3] + uR[1:nx + 2])
              * (uL[2:nx + 3] - uR[1:nx + 2])
        )
        f_upwd += (
            -nu * pi_inv
            * (u_full[2:nx + 3] - u_full[1:nx + 2]) * dx_inv
        )
        return f_upwd

    @jax.jit
    def _update(u, u_tmp, dt):
        u_full = _bc_periodic(u_tmp, nx)
        f = _flux(u_full)
        return u - dt * dx_inv * (f[1:nx + 1] - f[0:nx])

    def _pass(carry):
        return carry

    @jax.jit
    def _step(i, carry):
        u, t, dt, steps, tsave = carry
        dt_adv = _courant(u, dx) * CFL
        dt_dif = _courant_diff(dx, nu * pi_inv) * CFL
        dt = jnp.min(jnp.array([dt_adv, dt_dif, t_final - t, tsave - t]))

        def _do_update(c):
            u, dt = c
            u_half = _update(u, u, dt * 0.5)
            u_new = _update(u, u_half, dt)
            return u_new, dt

        u, dt = lax.cond(dt > 1.0e-8, _do_update, _pass, (u, dt))
        return u, t + dt, dt, steps + 1, tsave

    @jax.jit
    def _evolve(u):
        t = 0.0
        tsave = t
        steps = 0
        i_save = 0
        dt = 0.0
        uu = jnp.zeros([it_tot, u.shape[0]])
        uu = uu.at[0].set(u)

        def _cond(c):
            return c[0] < t_final

        def _body(carry):
            t, tsave, steps, i_save, dt, u, uu = carry

            def _save(c):
                u, tsave, i_save, uu = c
                uu = uu.at[i_save].set(u)
                return u, tsave + dt_save, i_save + 1, uu

            u, tsave, i_save, uu = lax.cond(
                t >= tsave, _save, _pass, (u, tsave, i_save, uu)
            )
            u, t, dt, steps, tsave = lax.fori_loop(
                0, show_steps, _step, (u, t, dt, steps, tsave)
            )
            return t, tsave, steps, i_save, dt, u, uu

        carry = (t, tsave, steps, i_save, dt, u, uu)
        t, tsave, steps, i_save, dt, u, uu = lax.while_loop(_cond, _body, carry)
        return uu.at[-1].set(u)

    u0 = _init_multi(xc, numbers=n_samples, k_tot=4, init_key=seed)
    uu = vmap(_evolve)(u0)

    return {
        "x": np.asarray(xc),
        "t": np.asarray(tc),
        "u": np.asarray(uu),
    }


if __name__ == "__main__":
    import time

    print("Smoke test: 2 samples, nx=128, Nu=0.01, t_final=0.5")
    t0 = time.time()
    out = simulate(nu=0.01, seed=2022, n_samples=2, nx=128,
                   t_final=0.5, dt_save=0.05)
    dt = time.time() - t0
    print(f"  shape u: {out['u'].shape}, x: {out['x'].shape}, t: {out['t'].shape}")
    print(f"  u range: [{out['u'].min():.4f}, {out['u'].max():.4f}]")
    print(f"  any NaN: {bool(np.isnan(out['u']).any())}")
    print(f"  elapsed: {dt:.2f}s")
