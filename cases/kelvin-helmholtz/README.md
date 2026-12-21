# kelvin-helmholtz

PDEBench 2D Compressible Navier-Stokes Kelvin-Helmholtz benchmark, vendored
from `pdebench/data_gen_NLE/CompressibleFluid/CFD_multi_Hydra.py` (branch
`fix/complete-loc-to-at-conversion`).

## Layout

- `bundle.yaml` — case metadata, correctness rule, timeout.
- `expected.yaml` — config consumed by the harness evaluator (params, metric,
  threshold, expected output shape).
- `PROMPT.md` — the user-facing prompt shown to the agent.
- `response.schema.json` — JSON schema the agent's response must satisfy.
- `analysis_baselines.yaml` — **analyst-only**, NOT shown to the agent. Holds
  the closest PDEBench paper reference baselines for post-hoc comparison
  (PDEBench does not separately tabulate the KH case).
- `workspace/simulator.py` — vendored JAX FVM solver, specialised to 2D
  KHI BCs (periodic in x, transmissive in y) with `init_mode_Multi="KHs"`
  random IC (HLLC + 2nd-order MUSCL + directionally-split viscosity).
- `workspace/requirements.txt` — solver dependencies (`jax`, `numpy<2`).
- `workspace/X_test.npy` — fixed held-out test inputs, shape `(n_test, 10, 1024, 1024, 4)`.
- `workspace/Y_test.npy` — fixed held-out test targets, shape `(n_test, 11, 1024, 1024, 4)`.

## Task framing

PDE: 2D compressible Navier-Stokes for primitive variables `(rho, vx, vy, p)`
on `(x, y) in [0, 1]^2` with KHI BCs (periodic in x, transmissive in y),
gamma-law EOS (`gamma=5/3`), near-inviscid (`eta=zeta=1e-8`). Per-trajectory
random Kelvin-Helmholtz IC ("KHs" mode): random density ratio
`dk ~ U(1/dkMx, dkMx)` and integer wave number `kk ~ randint(1, kmax)`,
sinusoidal interface perturbation amplitude `dl = 5e-3`.

Given the first 10 saved frames of `u(x, y, t)` (shape `(n, 10, 1024, 1024, 4)`),
predict frames 10..20 (shape `(n, 11, 1024, 1024, 4)`). Metric is PDEBench's
own nRMSE (`pdebench_nrmse`): per (sample, time step, channel), spatial RMSE of
the prediction over the spatial RMS of the target, averaged over all three.

## Layout

Output tensors carry an explicit channel axis: `(n_samples, n_t, nx, ny, 4)`.
The simulator returns the four channels stacked along the last axis in the
order `(density, velocity_x, velocity_y, pressure)`. The z-velocity component
is identically zero in this 2D KH setup and is dropped from the output.

## Resolution warning

`init_multi_HD_KH` seeds the instability with a sinusoidal interface
perturbation of amplitude `dl = 5e-3 * qLy = 0.005`. At resolutions
`nx < 128` (cell spacing > 0.0078) no grid point falls inside the wavy
interface band, so the IC has no x-variation and the KH instability does
not develop. **Smoke runs at nx < 128 will show zero evolution — this is
expected, not a bug.** At nx=128 the perturbation is marginally resolved
(~0.64 cells); nx=256 gives ~1.3 cells; the production nx=1024 gives
~5.1 cells, fully resolved.

## Test data

Test data is generated on Gautschi with a fixed master seed
(`BASE_SEED=99999`, different from PDEBench default `init_key=2022`) and
`n_test` trajectories sized to fit a one-day budget under SLURM array
sharding. See `notes/061-kh-case-internal.md` (analyst-only)
for the sizing rationale and timing extrapolations.

A single `simulate(n_samples=n_test, nx=1024, t_final=2.0)` call is
impractical on the current CPU profile (per-trajectory wall time
~4-5 hours at 1024², t_final=2.0). The generation driver is sharded as
parallel SLURM array tasks, each producing a chunk of trajectories with
per-task seeds offset by `3 * ARRAY_TASK_ID` (avoids rho/p/vx init-key
collisions; see 1D port's chunking convention).

## License

The vendored simulator inherits NEC Laboratories Europe's academic-only
license from PDEBench's `data_gen_NLE/`. Internal research use only; do
not redistribute the simulator or generated datasets outside non-commercial
research contexts.
