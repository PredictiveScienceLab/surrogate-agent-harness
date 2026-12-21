"""EngiBench Beams2D forward solver (half-MBB beam, linear-elastic FEM) -- thin wrapper.

Wraps `engibench.problems.beams2d` (EngiBench, IDEALLab/EngiBench, arXiv 2508.00831;
package licence GPL-3.0, read from the installed `licenses/LICENSE`). The FE
assembly and Cholesky solve are the package's own (`backend.calc_sensitivity`,
the same routine `Beams2D.simulate` calls); this wrapper only (a) builds the load
case from an integer column, (b) also returns the nodal displacement field that
the package computes internally but does not return, and (c) logs every call.

Problem: right half of an MBB beam on a 100 x 50 element grid (nelx x nely),
SIMP stiffness E(x) = Emin + x^3 (Emax - Emin), Emin=1e-9, Emax=1. Left edge
(the symmetry axis) is fixed in x, the bottom-right corner node is fixed in y.
A unit downward point load acts on the TOP edge at node column `load_col`
(0 = symmetry axis ... 100 = right end).

    simulate(design, load_col) -> dict
        design   : (ny, nx) = (50, 100) array of element densities in [0, 1]
                   (row 0 is the TOP of the beam), or a stack (n, 50, 100)
        load_col : int in 0..100, or int array of length n
    returns   compliance (n,)            c = f^T u  (= sum E(x) u_e^T KE u_e)
              disp       (n, 51, 101, 2) nodal (ux, uy), row 0 = top edge

Package quirk verified while building this (engibench 0.2.0):
`Beams2D.simulate(design, config={"forcedist": ...})` builds its solver State on
the FIRST call and silently ignores `forcedist` on later calls of the same
instance (only `reset()` rebuilds it); and a `forcedist` that is not a multiple
of 1/nelx can place the load on an x-dof. This wrapper avoids both by building
a fresh State per distinct load column.

Call log.  Every call appends one JSON line (n_samples = designs solved, wall
seconds) to $SIM_CALL_LOG, else `sim_calls.jsonl` beside this file.  Calls are
logged, never capped (2026-11-21).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

# Single-thread BLAS before numpy-heavy imports in child code is the caller's job.
from engibench.problems.beams2d.backend import State, calc_sensitivity, image_to_design

NELX, NELY = 100, 50
PENAL = 3.0
RMIN = 2.0  # only used by the package to build the (unused here) density filter
LOG_PATH = os.environ.get("SIM_CALL_LOG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_calls.jsonl")

_STATES: dict[int, State] = {}


def _state(col: int) -> State:
    if col not in _STATES:
        fd = col / NELX
        # package places the load at dof int(1 + 2*fd*nelx*(nely+1)); it must be odd (a y-dof)
        for _ in range(4):
            if int(1 + 2 * fd * NELX * (NELY + 1)) % 2 == 1:
                break
            fd += 1e-9
        _STATES[col] = State.new(NELX, NELY, RMIN, fd)
    return _STATES[col]


def simulate(design, load_col) -> dict:
    design = np.asarray(design, dtype=np.float64)
    single = design.ndim == 2
    if single:
        design = design[None]
    if design.shape[1:] != (NELY, NELX):
        raise ValueError(f"design must be (n, {NELY}, {NELX}); got {design.shape}")
    n = design.shape[0]
    cols = np.broadcast_to(np.asarray(load_col, dtype=int), (n,))
    if cols.min() < 0 or cols.max() > NELX:
        raise ValueError("load_col must be in 0..100")
    if np.min(design) < 0 or np.max(design) > 1:
        raise ValueError("design densities must lie in [0, 1]")
    t0 = time.perf_counter()
    comp = np.empty(n)
    disp = np.empty((n, NELY + 1, NELX + 1, 2))
    cfg = {"penal": PENAL, "nelx": NELX, "nely": NELY}
    for i in range(n):
        st = _state(int(cols[i]))
        x = image_to_design(design[i])
        ce = calc_sensitivity(x, st=st, cfg=cfg)
        comp[i] = ((st.Emin + x**PENAL * (st.Emax - st.Emin)) * ce).sum()
        u = st.u[:, 0].reshape(NELX + 1, NELY + 1, 2)  # node index = col*(nely+1)+row
        disp[i] = np.transpose(u, (1, 0, 2))
    if os.environ.get("SIM_LOG_DISABLE") != "1":  # host-side golden generation only
        try:
            with open(LOG_PATH, "a") as fh:
                fh.write(json.dumps({"ts": time.time(), "phase": "end", "pid": os.getpid(), "n_samples": n,
                                     "wall_s": time.perf_counter() - t0}) + "\n")
        except OSError:
            pass
    if single:
        return {"compliance": comp[0], "disp": disp[0]}
    return {"compliance": comp, "disp": disp}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    out = simulate(np.clip(rng.random((NELY, NELX)), 0.05, 1.0), 0)
    print("compliance", out["compliance"], "disp", out["disp"].shape)
