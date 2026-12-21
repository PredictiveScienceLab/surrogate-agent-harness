"""2D Diffusion-Reaction (FitzHugh-Nagumo) solver — vendored from PDEBench.

Solves the FitzHugh-Nagumo system on a square 2D domain with no-flux BCs:
    u_t = Du * Laplacian(u) + u - u^3 - k - v
    v_t = Dv * Laplacian(v) + (u - v)

Spatial discretization: 2nd-order centred finite differences on a uniform
50x50 grid. Time integration: scipy.integrate.solve_ivp with default
LSODA-like adaptive scheme (RK45 fallback).

Initial conditions: each (u0, v0) cell is sampled independently from a
standard normal, seeded by `seed`. Different `seed` -> different initial
conditions.

Source: vendored from
https://github.com/pdebench/PDEBench data_gen/src/sim_diff_react.py
(Simulator class, single-sample at a time). LICENSE: PDEBench is released
under the MIT license; this file inherits that license (see PDEBench's
top-level LICENSE.txt).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags


def _build_laplacian(Nx, Ny, dx, dy):
    """Build sparse 2D Laplacian with no-flux (Neumann) BCs."""
    main_diag = (
        -2 * np.ones(Nx) / dx ** 2 - 2 * np.ones(Nx) / dy ** 2
    )
    main_diag[0] = -1 / dx ** 2 - 2 / dy ** 2
    main_diag[-1] = -1 / dx ** 2 - 2 / dy ** 2
    main_diag = np.tile(main_diag, Ny)
    main_diag[:Nx] = -2 / dx ** 2 - 1 / dy ** 2
    main_diag[Nx * (Ny - 1):] = -2 / dx ** 2 - 1 / dy ** 2
    main_diag[0] = -1 / dx ** 2 - 1 / dy ** 2
    main_diag[Nx - 1] = -1 / dx ** 2 - 1 / dy ** 2
    main_diag[Nx * (Ny - 1)] = -1 / dx ** 2 - 1 / dy ** 2
    main_diag[-1] = -1 / dx ** 2 - 1 / dy ** 2

    left_diag = np.ones(Nx)
    left_diag[0] = 0
    left_diag = np.tile(left_diag, Ny)[1:] / dx ** 2

    right_diag = np.ones(Nx)
    right_diag[-1] = 0
    right_diag = np.tile(right_diag, Ny)[:-1] / dx ** 2

    bottom_diag = np.ones(Nx * (Ny - 1)) / dy ** 2
    top_diag = np.ones(Nx * (Ny - 1)) / dy ** 2

    return diags(
        [main_diag, left_diag, right_diag, bottom_diag, top_diag],
        [0, -1, 1, -Nx, Nx],
    )


def _generate_sample(
    seed: int,
    Du: float,
    Dv: float,
    k: float,
    t_final: float,
    Nt: int,
    Nx: int,
    Ny: int,
    x_left: float,
    x_right: float,
    y_bottom: float,
    y_top: float,
) -> np.ndarray:
    """Generate a single (u, v) trajectory. Returns shape (Nt, Ny, Nx, 2)."""
    dx = (x_right - x_left) / Nx
    dy = (y_top - y_bottom) / Ny

    rng = np.random.default_rng(seed)
    u0 = rng.standard_normal(Nx * Ny)
    v0 = rng.standard_normal(Nx * Ny)
    y0 = np.concatenate((u0, v0))

    lap = _build_laplacian(Nx, Ny, dx, dy)

    def rc_ode(t, y):
        u = y[:Nx * Ny]
        v = y[Nx * Ny:]
        react_u = u - u ** 3 - k - v
        react_v = u - v
        u_t = react_u + Du * (lap @ u)
        v_t = react_v + Dv * (lap @ v)
        return np.concatenate((u_t, v_t))

    t_eval = np.linspace(0.0, t_final, Nt)
    sol = solve_ivp(rc_ode, (0.0, t_final), y0, t_eval=t_eval)
    data = sol.y  # shape (2*Nx*Ny, Nt)

    sample_u = np.transpose(data[:Nx * Ny]).reshape(-1, Ny, Nx)
    sample_v = np.transpose(data[Nx * Ny:]).reshape(-1, Ny, Nx)

    return np.stack((sample_u, sample_v), axis=-1)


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


def simulate(
    Du: float = 1e-3,
    Dv: float = 5e-3,
    k: float = 5e-3,
    seed: int = 0,
    n_samples: int = 1,
    nx: int = 50,
    ny: int = 50,
    t_final: float = 50.0,
    n_t: int = 101,
    x_left: float = -1.0,
    x_right: float = 1.0,
    y_bottom: float = -1.0,
    y_top: float = 1.0,
) -> dict:
    """Generate `n_samples` independent FitzHugh-Nagumo trajectories.

    Parameters
    ----------
    Du, Dv : float
        Diffusion coefficients for u and v (PDEBench defaults 1e-3, 5e-3).
    k : float
        Reaction parameter (PDEBench default 5e-3).
    seed : int
        Seed for the first sample. Sample i uses seed = seed + i. So same
        seed -> same ensemble, different seeds -> independent ensembles.
    n_samples : int
        Number of independent (u, v) trajectories to generate.
    nx, ny : int
        Spatial grid size (PDEBench default 50).
    t_final : float
        Final time (PDEBench default 50.0).
    n_t : int
        Number of saved timesteps from t=0 to t=t_final (PDEBench default 501;
        case default 101 -> dt_save = 0.5).

    Returns
    -------
    dict with keys:
        x, y : np.ndarray, shape (nx,), (ny,)         spatial cell centers
        t : np.ndarray, shape (n_t,)                  saved time values
        u : np.ndarray, shape (n_samples, n_t, ny, nx, 2)
            Last axis: channel 0 = u, channel 1 = v.
    """
    _log_call(n_samples, seed=seed, nx=nx, ny=ny, t_final=t_final, n_t=n_t)
    dx = (x_right - x_left) / nx
    dy = (y_top - y_bottom) / ny
    xc = np.linspace(x_left + dx / 2.0, x_right - dx / 2.0, nx)
    yc = np.linspace(y_bottom + dy / 2.0, y_top - dy / 2.0, ny)
    tc = np.linspace(0.0, t_final, n_t)

    samples = np.zeros((n_samples, n_t, ny, nx, 2), dtype=np.float64)
    for i in range(n_samples):
        samples[i] = _generate_sample(
            seed=seed + i,
            Du=Du,
            Dv=Dv,
            k=k,
            t_final=t_final,
            Nt=n_t,
            Nx=nx,
            Ny=ny,
            x_left=x_left,
            x_right=x_right,
            y_bottom=y_bottom,
            y_top=y_top,
        )

    return {
        "x": xc,
        "y": yc,
        "t": tc,
        "u": samples,
    }


if __name__ == "__main__":
    import time

    print("Smoke test: 2 samples, nx=ny=32, t_final=5.0, n_t=11")
    t0 = time.time()
    out = simulate(n_samples=2, nx=32, ny=32, t_final=5.0, n_t=11, seed=2022)
    dt = time.time() - t0
    print(f"  shape u: {out['u'].shape}, x: {out['x'].shape}, t: {out['t'].shape}")
    print(f"  u range: [{out['u'].min():.4f}, {out['u'].max():.4f}]")
    print(f"  any NaN: {bool(np.isnan(out['u']).any())}")
    print(f"  elapsed: {dt:.2f}s")
