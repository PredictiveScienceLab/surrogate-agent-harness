---
schema_version: 1
kind: skill
id: neural-operator
name: neural-operator
description: Fit a JAX neural operator (FNO) from grid-field data with the shipped trainer `fno.py` (train, evaluate, export a model.py). Use when the INPUT is a field on a regular 1D/2D grid and the output is a field or trajectory (initial condition to solution, coefficient field to solution), or when the inputs are scalars and PCA+GP has plateaued on a grid-field output.
summary: FNO surrogates for spatial-field PDE outputs on regular grids.
role: leaf
---

# Neural Operator

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.


Fit a JAX-differentiable neural operator that maps an input field to an output
field on a regular grid. The architecture is the **Fourier Neural Operator (FNO)**,
and the skill ships a working trainer, `scripts/fno.py`.

## When to use this skill

- **The input is a field** on a regular 1D / 2D grid (an initial condition, the first
  frames of a trajectory, a coefficient field) and the output is a field or a
  trajectory on the same grid. **This is the first method to try for such a problem**,
  not a fallback: PCA + GP needs a handful of scalar inputs and has none here.
- **The inputs are scalar parameters** and the output is a grid field, PCA + GP has been
  tried, and it has plateaued above the threshold after growing the data. `fno.py`
  broadcasts the parameters over the grid (`--x-layout p`).

Data: operators want trajectories. A few hundred is a workable start for the 1D cases;
below about 100 expect a weak model whatever the settings.

## When NOT to use this skill

- **Scalar or low-dimensional outputs**: use `regression`. For a field or image *input*
  with a scalar output, reduce the input first (`encode_inputs.py` in the
  `surrogate-modeling` scripts), then `regression`.
- **Scalar inputs and a low-rank curve or field output** with little data:
  `dimensionality-reduction` + `regression` is more data-efficient. Try it first.
- **Irregular or unstructured meshes**: FNO assumes a regular grid.
- **3D grids**: `fno.py` covers 1D and 2D. Extend `_spectral` or write your own.

## Quick start

`fno.py` reads the collected-data directory that `surrogate-modeling`'s `run.py grow`
writes (`data_{train,val,test}/X.npy`, `Y_<name>.npy`, `meta.json`). No `data_def.py`.

```bash
mkdir -p neural_operator && cd neural_operator
cp $SKILLS_DIR/neural-operator/scripts/fno.py .

python fno.py train --data ../surrogate/surrogate_data --output <name> --out fno_run
python fno.py evaluate --run fno_run                  # test split, at the full grid
python fno.py export --run fno_run --to <directory that must hold model.py>
```

`export` writes `model.py` (`load_model()`, `predict(model, X)`,
`single_step_predict`), a copy of `fno.py`, the weights in `fno_model/`,
`loss_history.json`, and the test split as `X_test.npy` / `Y_test.npy`. `predict` takes
X in the case's own layout at any grid resolution, is JAX-differentiable, and calls no
simulator. Then run the deploy smoke test and `no_eval.py` (below).

**Smoke first, then the cluster.** Run two epochs locally at small size to see the
printed layout, mode and shapes
(`--epochs 2 --width 16 --stride 4 --max-minutes 2`). Real training is a GPU job:
submit it through `cluster-slurm`, with `--max-minutes` set below the job's time limit
so the best model is saved before the job is killed. Export after every training run
that improves validation, so a gradeable `model.py` always exists.

### Array layouts

Each of X and Y, per sample, is described by letters: `t` time (first), `s` one
spatial axis (one or two), `c` channel (last), `p` a vector of scalar parameters.

| Data | X per sample | Y per sample | Layouts | Mode |
|---|---|---|---|---|
| 1D trajectory from its first frames | `(10, 1024)` | `(190, 1024)` | `ts` / `ts` | rollout |
| 2D trajectory, channels | `(10, 128, 128, 1)` | `(91, 128, 128, 1)` | `tssc` / `tssc` | rollout |
| 2D coefficient field to solution | `(128, 128, 1)` | `(1, 128, 128, 1)` | `ssc` / `tssc` | oneshot |
| scalar parameters to a 1D trajectory | `(3,)` | `(50, 256)` | `p` / `ts` | oneshot |

`fno.py` infers the layouts when only one reading fits the shapes and stops with the
candidates when several do; then pass `--x-layout` / `--y-layout`. Time is the
**first** per-sample axis. Data stored another way: transpose it in your wrapper.

### The two modes

- **rollout** (default when X and Y both have a time axis and the same channels): the
  network maps the last `--history` frames to the next frame and is unrolled over the
  whole output. Training backpropagates through `--rollout-steps` unrolled steps
  (default 5) from random starting points along the trajectory.
- **oneshot**: one call maps the whole input to the whole output. For static maps, for
  scalar-parameter inputs, and worth trying for a short output (few frames).

### What to change, and when

`fno.py` is a baseline. It is short on purpose: read it, and change it when the
numbers say so. Its defaults (width 64, 12 modes, 4 blocks, 100 epochs, AdamW
$10^{-3}$ with cosine decay, relative $L_2$ loss) are a first run, not a tuned model
for your case. **Do not stop at the first run**: in an earlier controlled comparison,
agents handed model code tended to keep it unchanged and did worse than agents who
designed the formulation from the reference. Compare the validation score with the
case threshold after the first run and act on the gap:

| Symptom | Try |
|---|---|
| Single-step error small, rollout error large (`rollout_divergence`) | Raise `--rollout-steps` (10, 20, 50); it costs memory and time per step roughly in proportion |
| Plateau above threshold, plenty of data | `--width 128`, then `--modes 16` to `32`; more epochs |
| Plateau above threshold, little data | Collect more (`run.py grow`); do not grow the model |
| Sharp fronts or shocks smeared (`high_freq_error`) | More modes; train at full resolution (`--stride 1`) |
| Non-periodic boundaries, error concentrated at the edges | `--pad-frac 0.1` |
| Out of memory or too slow | `--stride 2` or `4` (prediction stays at the full grid; `--modes` is cut to half the coarse grid, so fine detail is not learned), smaller `--batch`, fewer `--rollout-steps`, shorter `--history` |
| Very large samples (for example $1024^2$ with several channels) | `--stride 4` or more and `--batch 2` to `4`; the whole split is loaded into memory, so check its size first |
| Channels with very different scales | Normalization is per channel already; check `config.json` `stats` |
| The metric that decides is per frame or per channel | `evaluate` prints a global nRMSE only; compute the case's metric on the validation split yourself |

The architecture, the loss and the reasoning behind the defaults are in
`$SKILLS_DIR/neural-operator/references/methods/fno.md`. A different operator, a
different loss, or a different formulation (predicting increments, pushforward
training, a learned time step) is yours to write: edit `fno.py` or start your own
file. What must hold is only the contract below.

## Contract for the final model

The harness imports `model.py` from the workspace and calls:

| Function | Signature | Returns |
|---|---|---|
| `load_model` | `()` | the model object |
| `predict` | `(model, X)` | Y in the case's layout, `(n, *Y per sample)` |

`predict` must be JAX-differentiable, must reload standalone (no training data), and
must not call the simulator or any part of it. `fno.py export` writes a `model.py`
that meets this.

## Files

| File | What |
|---|---|
| `scripts/fno.py` | Trainer: `train`, `evaluate`, `export`. Copy it and edit freely |
| `scripts/no_eval.py`, `scripts/no_doctor.py` | Evaluation and doctor for any trained `model.py` |
| `references/methods/fno.md` | Architecture, loss, defaults, pitfalls |

## FNO doctor (diagnostics)

An FNO is an X→Y predictor, so its doctor (`scripts/no_doctor.py`) **reuses the
shared universal checks** from `$SKILLS_DIR/surrogate-shared/diagnostics` — including the
`passthrough` hard gate, `overfit`/`underfit`, `plateau`, and residual diagnostics —
and **adds FNO-specific findings**: `loss_divergence` (bad init/normalization),
`rollout_divergence` (single-step OK but long-horizon unstable ⇒ train with a ≥50-step
autoregressive rollout loss), and `high_freq_error` (sharp features smeared ⇒ more
modes / Fourier-feature lift). These are the `fno.md` pitfalls table made executable;
see `$SKILLS_DIR/surrogate-shared/diagnostics/FAILURE_MODES.md`.

### Running the doctor — `no_eval.py`

The doctor is wired through `scripts/no_eval.py`, a **formulation-agnostic
evaluation layer**. It does **not** define the FNO: it evaluates whatever trained
`model.py` is in the workspace (the `fno.py export` output, or your own) and runs the
doctor.

After training, from the workspace:

```bash
cp $SKILLS_DIR/neural-operator/scripts/{no_eval.py,no_doctor.py} .
cp $SKILLS_DIR/surrogate-shared/diagnostics/{metric_doctor.py,thresholds.yaml} .
python no_eval.py --workspace . --threshold <case_nrmse_threshold> --spatial-axes 2
#   --spatial-axes: the axes of Y_test that are spatial, counting the sample axis as 0.
#   Time-first data (n, t, x) -> '2'; (n, t, x, y, c) -> '2,3'; no time axis (n, x) -> '1'.
#   exit 0 = advisory only; exit 2 = passthrough hard gate.
```

It writes `no_eval_metrics.json` + `no_doctor_report.json`.

**Thin contract** (`fno.py export` satisfies all three; your own model needs the first):
- **Required** (already the harness contract): `model.py` exposes `load_model()` and
  `predict(model, X)` returning the free-running rollout in original field space;
  `X_test.npy` / `Y_test.npy` present. → yields `nrmse`, `high_freq_error_frac`,
  gradient check.
- **Optional** `model.py: single_step_predict(model, X_test, Y_test)` (teacher-forced
  one-step predictions) → unlocks the `rollout_divergence` check.
- **Optional** `loss_history.json` (per-epoch losses) → unlocks the `loss_divergence`
  check.

`no_eval` computes whatever the available hooks allow; the doctor fires the findings
those metrics support (the universal checks + `high_freq_error` always apply).

FNO training is a GPU job — run it on Gautschi via the `cluster-slurm` skill, not the
local dev box.

## Requirements

`numpy`, `jax`, `jaxlib`, `optax`. Nothing else is needed by `fno.py`.

## Rules

- Use JAX (not PyTorch). For JAX performance, invoke the `jax-fast-code` skill.
- **Field inputs: start here.** **Scalar inputs: try PCA + GP first**, and switch only
  when it has plateaued above the threshold.
- **The first trained model is a baseline.** Read `evaluate`, `no_eval.py` and the
  case's own metric before deciding it is the answer.
- **Export early.** A gradeable `model.py` must exist before any long training run.
- Time axis first, channel axis last, in X and in Y.
- All randomness is seeded (`--seed`).
- `predict()` must be JAX-differentiable. The evaluator's autodiff check needs a
  nonzero gradient (a zero-vjp shim does not pass).
- Simulators are off-limits at inference time. See the project root
  `CLAUDE.md` → "Surrogates vs. simulators".
