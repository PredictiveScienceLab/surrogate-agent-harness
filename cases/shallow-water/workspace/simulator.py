"""2D shallow water, radial dam break (PDEBench "2D shallow-water equation") via PyClaw.

    h_t + (hu)_x + (hv)_y = 0
    (hu)_t + (u^2 h + g h^2/2)_x + (uvh)_y = 0        (flat bottom, g = 1)
    (hv)_t + (uvh)_x + (v^2 h + g h^2/2)_y = 0

Domain [-2.5, 2.5]^2, 128 x 128 cells, T = 1, 100 steps (101 saved frames incl. t = 0).
Initial depth h = 2.0 inside radius r of the origin, 1.0 outside; zero momentum;
r ~ U(0.3, 0.7) is the ONLY thing that varies between samples.  Only h is saved
(PDEBench saves h only).  Same solver as PDEBench's data_gen/src/sim_radial_dam_break.py:
ClawSolver2D, shallow_roe_with_efix_2D Riemann solver, MC limiter, 3 waves,
extrapolation BCs.  Sample seed s draws r = default_rng(s).uniform(0.3, 0.7), as in
PDEBench's gen_radial_dam_break.py (their torch import, used only to build an unused
constant tensor, is dropped).  PDEBench is MIT; PyClaw is BSD.

Dependency: clawpack (PyClaw + Riemann, compiled Fortran; needs gfortran to build from sdist).

Call log (note 213 rule 5, as amended 2026-11-21).  One *call* is one sample (one trajectory).  Every
`simulate(...)` appends a JSON line to the call log.  Calls are logged, never capped (2026-11-21):
    log    : $SIM_CALL_LOG, else <this directory>/sim_calls.jsonl
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
R_LO, R_HI = 0.3, 0.7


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
    with open(_log_path(), "a") as f:
        f.write(json.dumps({"ts": time.time(), "phase": phase, "n_samples": n_samples if phase == "start" else 0,
                            "wall_s": wall_s, **params}) + "\n")


# ---------------------------------------------------------------- physics
def _import_pyclaw():
    """Import PyClaw without letting its default log config drop a pyclaw.log into the cwd
    (and chatter on stdout): import from a temp dir, then detach every file/stream handler."""
    import tempfile
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            from clawpack import pyclaw, riemann
        finally:
            os.chdir(cwd)
        for name in [""] + list(logging.root.manager.loggerDict):
            lg = logging.getLogger(name)
            for h in list(lg.handlers):
                if isinstance(h, logging.FileHandler):
                    h.close(); lg.removeHandler(h)
            if name.startswith(("pyclaw", "clawpack", "f2py", "plot", "data")):
                for h in list(lg.handlers):
                    if type(h) is logging.StreamHandler:
                        lg.removeHandler(h)
    return pyclaw, riemann


def _run_one(radius: float, nx: int, ny: int, T: float, n_t: int, grav: float = 1.0,
             h_in: float = 2.0, x0: float = 0.0, y0: float = 0.0) -> np.ndarray:
    pyclaw, riemann = _import_pyclaw()

    solver = pyclaw.ClawSolver2D(riemann.shallow_roe_with_efix_2D)
    solver.limiters = pyclaw.limiters.tvd.MC
    solver.num_waves = 3
    solver.num_eqn = 3
    solver.bc_lower[0] = solver.bc_upper[0] = pyclaw.BC.extrap
    solver.bc_lower[1] = solver.bc_upper[1] = pyclaw.BC.extrap
    domain = pyclaw.Domain([pyclaw.Dimension(-2.5, 2.5, nx, name="x"), pyclaw.Dimension(-2.5, 2.5, ny, name="y")])
    state = pyclaw.State(domain, solver.num_eqn)
    state.problem_data["grav"] = grav
    X, Y = state.p_centers
    r = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
    state.q[0] = h_in * (r <= radius) + 1.0 * (r > radius)
    state.q[1] = 0.0
    state.q[2] = 0.0
    sol = pyclaw.Solution(state, domain)
    frames = np.empty((n_t + 1, nx, ny), dtype=np.float64)
    frames[0] = state.q[0]
    for k in range(1, n_t + 1):
        solver.evolve_to_time(sol, k * T / n_t)
        frames[k] = state.q[0]
    return frames


def simulate(seed: int = 0, n_samples: int = 1, nx: int = 128, ny: int | None = None, T: float = 1.0,
             n_t: int = 100, radius=None, extended: bool = False) -> dict:
    """Generate `n_samples` trajectories; sample i uses seed + i (its radius is
    default_rng(seed + i).uniform(0.3, 0.7) unless `radius` is given).

    extended=False (default) is the PDEBench problem: only the radius varies.
    extended=True also draws, from the same per-sample generator AFTER the radius (so the
    radius is unchanged), the inner depth h_in ~ U(1.5, 2.5) and the dam centre
    (x0, y0) ~ U(-0.6, 0.6)^2 -- NOT part of PDEBench (their gen script has the inner-height
    draw commented out); added because the one-parameter PDEBench family is linearly learnable
    (pilot/pilot_results.json).

    Returns dict(x, y, t, radius, h_in, x0, y0, h): h has shape (n_samples, n_t + 1, nx, ny, 1)
    (axis order x, y as PyClaw/PDEBench store it; channel = depth h).
    """
    ny = nx if ny is None else ny
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    params = dict(seed=seed, nx=nx, ny=ny, T=T, n_t=n_t, radius=radius, extended=extended)
    _meter(n_samples, params)
    logging.getLogger("pyclaw").setLevel(logging.ERROR)
    logging.getLogger("clawpack").setLevel(logging.ERROR)
    t0 = time.perf_counter()
    radii, extra = [], []
    for i in range(n_samples):
        g = np.random.default_rng(seed + i)
        r = g.uniform(R_LO, R_HI) if radius is None else radius
        if radius is not None:
            g.uniform(R_LO, R_HI)  # keep the stream aligned with the default draw order
        radii.append(r)
        extra.append((g.uniform(1.5, 2.5), *g.uniform(-0.6, 0.6, size=2)) if extended else (2.0, 0.0, 0.0))
    radii, extra = np.array(radii), np.array(extra)
    H = np.stack([_run_one(float(r), nx, ny, T, n_t, h_in=float(e[0]), x0=float(e[1]), y0=float(e[2]))[..., None]
                  for r, e in zip(radii, extra)])
    _meter(n_samples, params, wall_s=time.perf_counter() - t0, phase="done")
    dx, dy = 5.0 / nx, 5.0 / ny
    return {"x": -2.5 + dx * (np.arange(nx) + 0.5), "y": -2.5 + dy * (np.arange(ny) + 0.5),
            "t": np.linspace(0.0, T, n_t + 1), "radius": radii, "h_in": extra[:, 0],
            "x0": extra[:, 1], "y0": extra[:, 2], "h": H}


if __name__ == "__main__":
    t0 = time.time()
    out = simulate(seed=0, n_samples=1, nx=32, n_t=10)
    print(out["h"].shape, f"h in [{out['h'].min():.4g}, {out['h'].max():.4g}]", f"{time.time() - t0:.2f}s")
