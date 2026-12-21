"""1-D Kuramoto-Sivashinsky (conservative form) on a periodic domain, via exponax.

    u_t + (1/2) (u^2)_x + u_xx + u_xxxx = 0 ,   x in [0, L), L = 64, 256 grid points, periodic.

Solver: exponax 0.2.1 `exponax.stepper.KuramotoSivashinskyConservative(1, 64.0, 256, dt, single_channel=True)`
(ETDRK2, 2/3 dealiasing, other arguments default) wrapped in `exponax.RepeatedStepper(stepper, 8)` with
dt = 0.2 / 8 = 0.025, so one saved frame is 8 solver steps = 0.2 time units.  exponax is MIT licensed
(Copyright (c) 2024 Felix Koehler).  Setup follows PDE-Refiner (Lippe et al., NeurIPS 2023) / APEBench
(Koehler et al., NeurIPS 2024): L = 64, 256 points, dt = 0.2.

Initial conditions: u0(x) = sum_{k=1}^{8} a_k sin(2 pi k x / L + phi_k), a_k ~ N(0, 1), phi_k ~ U(0, 2 pi),
rescaled to unit standard deviation.  Trajectories are then run for a hidden transient of 100 time units
(500 frames) so that every saved trajectory lies on the chaotic attractor; frame 0 is the first state after
the transient.  The returned initial condition is therefore NOT the low-mode sum.

`simulate(seed, n_samples, n_frames=110)` returns dict(x, t, u): u has shape (n_samples, n_frames, 256), float32,
axes (sample, time, x); t = 0, 0.2, 0.4, ...  Sample i of a call uses seed + i.  One sample = one call.

Call log (note 213 rule 5, as amended 2026-11-21).  Every `simulate(...)` appends a JSON line to the call log.  Calls are logged, never capped (2026-11-21):
    log    : $SIM_CALL_LOG, else <this directory>/sim_calls.jsonl
`n_frames` is capped at MAX_FRAMES so that one call cannot be stretched into an unbounded amount of data.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
L, N, DT_SAVE, N_SUB, WARMUP_TIME = 64.0, 256, 0.2, 8, 100.0
IC_MODES = (1, 8)
MAX_FRAMES = 400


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
_CACHE = {}


def _make_ic(seed: int, n: int) -> np.ndarray:
    x = np.arange(N) * L / N
    k = np.arange(IC_MODES[0], IC_MODES[1] + 1)
    U = np.empty((n, N))
    for i in range(n):
        g = np.random.default_rng(seed + i)
        a = g.normal(size=k.size)
        ph = g.uniform(0.0, 2.0 * np.pi, k.size)
        u = (a[:, None] * np.sin(2.0 * np.pi * k[:, None] * x[None] / L + ph[:, None])).sum(0)
        U[i] = u / u.std()
    return U


def _compiled(n_frames: int):
    if n_frames not in _CACHE:
        import exponax as ex
        import jax

        stepper = ex.RepeatedStepper(
            ex.stepper.KuramotoSivashinskyConservative(1, L, N, DT_SAVE / N_SUB, single_channel=True), N_SUB)
        n_warm = int(round(WARMUP_TIME / DT_SAVE))
        warm = jax.jit(jax.vmap(lambda u: ex.rollout(stepper, n_warm)(u)[-1]))
        roll = jax.jit(jax.vmap(ex.rollout(stepper, n_frames - 1, include_init=True)))
        _CACHE[n_frames] = (warm, roll)
    return _CACHE[n_frames]


def simulate(seed: int = 0, n_samples: int = 1, n_frames: int = 110) -> dict:
    """Generate `n_samples` trajectories of `n_frames` frames (dt = 0.2) on the attractor; sample i uses seed + i."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not 2 <= n_frames <= MAX_FRAMES:
        raise ValueError(f"n_frames must be in [2, {MAX_FRAMES}]")
    params = dict(seed=seed, n_frames=n_frames)
    _meter(n_samples, params)
    import jax.numpy as jnp

    t0 = time.perf_counter()
    warm, roll = _compiled(n_frames)
    out = []
    for i in range(0, n_samples, 256):  # chunk to bound memory
        u0 = jnp.asarray(_make_ic(seed + i, min(256, n_samples - i)), dtype=jnp.float32)[:, None, :]
        out.append(np.asarray(roll(warm(u0))[:, :, 0, :], dtype=np.float32))
    u = np.concatenate(out)
    _meter(n_samples, params, wall_s=time.perf_counter() - t0, phase="done")
    return {"x": np.arange(N) * L / N, "t": np.arange(n_frames) * DT_SAVE, "u": u}


if __name__ == "__main__":
    t0 = time.time()
    o = simulate(seed=0, n_samples=2, n_frames=12)
    print(o["u"].shape, f"u in [{o['u'].min():.3g}, {o['u'].max():.3g}]", f"{time.time() - t0:.2f}s")
