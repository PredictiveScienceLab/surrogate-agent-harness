"""2D Darcy flow (PDEBench "DarcyFlow") -- coefficient field a(x) -> steady state u(x).

Problem (PDEBench paper, App. D.4, Eqs. 13-14):
    -div( a(x) grad u(x) ) = beta   on (0,1)^2,      u = 0 on the boundary.

PDEBench obtains the steady state by time-marching  u_t - div(a grad u) = beta
from a random-field initial condition ("until reaching a steady state").  Their
released generator (data_gen/data_gen_NLE/ReactionDiffusionEq/
reaction_diffusion_2D_multi_solution_Hydra.py) uses Neumann boundaries and stops
at t = 1, which does NOT reach a steady state of Eq. 13-14.  This simulator
solves Eq. 13-14 directly: cell-centred 2nd-order finite volumes, arithmetic
face-averaged coefficient (as PDEBench), homogeneous Dirichlet via a half-cell
ghost, one sparse LU solve per sample.  It is the steady state PDEBench's
time-marching targets, with the initial condition's influence removed.

Coefficient model (PDEBench generator): a = sum of 5 Gaussian bumps
exp(-|x-x_m|^2 / s_m), centres x_m ~ U(0,L)^2, s_m = 0.5 L U(0,1); then
a = 1.0 where the sum exceeds its population mean, else 0.1.  PDEBench
thresholds at the mean of the whole generated batch; a per-sample generator
cannot, so the population mean is the constant `_THRESH` (Monte-Carlo, see
pilot/pilot_darcy.py).

Dependencies: numpy, scipy.  PDEBench is MIT; its data_gen_NLE solvers carry an
academic-use licence from NEC Laboratories Europe, the coefficient model here is
re-implemented from the paper's description and the source read, not copied.

Call log (note 213 rule 5, as amended 2026-11-21).  One *call* is one sample.  Every `simulate(...)`
appends a JSON line to the call log.  Calls are logged, never capped (2026-11-21):
    log    : $SIM_CALL_LOG, else <this directory>/sim_calls.jsonl
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

_HERE = Path(__file__).resolve().parent
_THRESH = 1.8533  # E[sum of 5 bumps] = 1.8533 +- 0.0028 (MC, 20000 draws; pilot/pilot_darcy.py)
_A_HI, _A_LO = 1.0, 0.1


# ---------------------------------------------------------------- metering
def _log_path() -> Path:
    return Path(os.environ.get("SIM_CALL_LOG", _HERE / "sim_calls.jsonl"))


def calls_used() -> int:
    p = _log_path()
    if not p.exists():
        return 0
    return sum(json.loads(l)["n_samples"] for l in p.read_text().splitlines() if l.strip())


def _meter(n_samples, params, wall_s=None, phase="start"):
    if os.environ.get("SIM_LOG_DISABLE") == "1":  # host-side golden generation only
        return
    p = _log_path()
    with open(p, "a") as f:
        f.write(json.dumps({"ts": time.time(), "phase": phase, "n_samples": n_samples if phase == "start" else 0,
                            "wall_s": wall_s, **params}) + "\n")


# ---------------------------------------------------------------- physics
def _coefficient(rng: np.random.Generator, xc: np.ndarray, L: float = 1.0) -> np.ndarray:
    xm = rng.uniform(0.0, L, size=5)
    ym = rng.uniform(0.0, L, size=5)
    s = 0.5 * L * rng.uniform(0.0, 1.0, size=5)
    s = np.maximum(s, 1e-12)
    r2 = (xc[:, None, None] - xm[None, None, :]) ** 2 + (xc[None, :, None] - ym[None, None, :]) ** 2
    field = np.exp(-r2 / s[None, None, :]).sum(-1)  # (ny, nx): axis0 = y, axis1 = x
    return np.where(field > _THRESH, _A_HI, _A_LO)


def _solve_steady(a: np.ndarray, beta: float, h: float) -> np.ndarray:
    n = a.shape[0]
    idx = np.arange(n * n).reshape(n, n)
    # face coefficients between neighbours (arithmetic mean); boundary faces use the cell value
    ax = 0.5 * (a[:, 1:] + a[:, :-1])
    ay = 0.5 * (a[1:, :] + a[:-1, :])
    diag = np.zeros((n, n))
    rows, cols, vals = [], [], []
    for coef, i0, i1 in ((ax, idx[:, :-1], idx[:, 1:]), (ay, idx[:-1, :], idx[1:, :])):
        i0, i1, c = i0.ravel(), i1.ravel(), coef.ravel() / h**2
        rows += [i0, i1]; cols += [i1, i0]; vals += [-c, -c]
        np.add.at(diag.ravel(), i0, c); np.add.at(diag.ravel(), i1, c)
    # Dirichlet u=0 on the cell-face boundary: flux a*(u_i - 0)/(h/2) -> 2a/h^2 on the diagonal
    bnd = np.zeros((n, n))
    bnd[0, :] += 1; bnd[-1, :] += 1; bnd[:, 0] += 1; bnd[:, -1] += 1
    dflat = diag.ravel() + (2.0 * a * bnd / h**2).ravel()
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
    A = A + sp.diags(dflat, format="csc")
    return splu(A).solve(np.full(n * n, beta)).reshape(n, n)


def simulate(seed: int = 0, n_samples: int = 1, nx: int = 128, beta: float = 1.0) -> dict:
    """Generate `n_samples` (a, u) pairs; sample i uses seed + i.

    Returns dict(x, y, a, u): a, u float64 of shape (n_samples, nx, nx), axis 1 = y, axis 2 = x.
    beta is the constant source (the problem is linear: u scales with beta, so the
    graded nRMSE does not depend on it).
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    params = dict(seed=seed, nx=nx, beta=beta)
    _meter(n_samples, params)
    t0 = time.perf_counter()
    h = 1.0 / nx
    xc = (np.arange(nx) + 0.5) * h
    A = np.zeros((n_samples, nx, nx)); U = np.zeros((n_samples, nx, nx))
    for i in range(n_samples):
        A[i] = _coefficient(np.random.default_rng(seed + i), xc)
        U[i] = _solve_steady(A[i], beta, h)
    _meter(n_samples, params, wall_s=time.perf_counter() - t0, phase="done")
    return {"x": xc, "y": xc, "a": A, "u": U}


if __name__ == "__main__":
    t0 = time.time()
    out = simulate(seed=0, n_samples=2, nx=32)
    print(out["a"].shape, out["u"].shape, f"u in [{out['u'].min():.4g}, {out['u'].max():.4g}]", f"{time.time() - t0:.2f}s")
