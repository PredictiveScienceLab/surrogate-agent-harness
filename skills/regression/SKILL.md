---
schema_version: 1
kind: skill
id: regression
name: regression
description: Fit a JAX regression model from input-output data. Ships a working GP-ARD baseline (default) with a drop-in MLP fallback, plus a metric doctor. Use when you have X->y training data and need a differentiable predictor — scalar outputs, or PCA scores from a dimensionality-reduction run. No simulator needed.
summary: Fit models from data. Working GP baseline, drop-in MLP fallback, optional PCE.
role: leaf
---

# Regression

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

Fit a JAX regression model from input-output data. Differentiability is checked and reported.

**Ships with a working GP-ARD baseline.** You can run it immediately
without writing any code. Edit `model.py` and `train.py` only if you
want a different method.

## Quick start (works out of the box)

```bash
mkdir -p regression
cp $SKILLS_DIR/regression/scripts/{run,model,train}.py regression/
# Vendor the shared metric doctor so `evaluate` can diagnose its own metrics.
# (Optional in-repo — run.py also finds $SKILLS_DIR/surrogate-shared/diagnostics automatically —
#  but REQUIRED when the workspace is detached from the repo, e.g. an iar capsule.)
cp $SKILLS_DIR/surrogate-shared/diagnostics/{metric_doctor.py,thresholds.yaml} regression/
```

Create `regression/data_def.py`:
```python
data = {
    "X_train": "path/to/X_train.npy",
    "Y_train": "path/to/Y_train.npy",
    "X_val": "path/to/X_val.npy",
    "Y_val": "path/to/Y_val.npy",
    "X_test": "path/to/X_test.npy",
    "Y_test": "path/to/Y_test.npy",
}
```

### Shortcut for surrogate-modeling / DR outputs (`from_surrogate`)

Both the `surrogate-modeling` and `dimensionality-reduction` skills write the
same on-disk layout under their output directory:

```
<root>/
  data_train/  X.npy  Y_<output>.npy  meta.json
  data_val/    X.npy  Y_<output>.npy  meta.json
  data_test/   X.npy  Y_<output>.npy  meta.json
```

Point regression at either kind of root with one directive — X and Y for all
three splits are resolved automatically:

```python
data = {
    "from_surrogate": "../sm_run",     # s-m workspace OR a DR run dir
    "output": "y",                      # which Y_<name>.npy to read
                                        # (optional if there's only one output)
}
```

Explicit `X_*` / `Y_*` keys in `data` are not overwritten, so you can override
any individual split.

To recover field-space predictions after `predict` when the upstream is a DR
run, use the DR run's companion `decode.py`:

```python
from decode import decode
Z_pred = predict(model, X_new)
Y_pred = decode(Z_pred)              # JAX-differentiable
```

Run:
```bash
cd regression
python run.py --data data_def train      # fits GP with ARD, normalizes automatically
python run.py --data data_def evaluate --threshold <case_nrmse_threshold>
                                         # test metrics + automatic metric-doctor diagnosis
```

Pass the case's `nrmse_threshold` (from `expected.yaml`) to `evaluate` so the
doctor can tell you whether you are passing, plateauing, or overfitting.

That's it. The default GP with Matérn 5/2 ARD works for d ≤ 20 and
n_train up to a few thousand (exact GP scales as O(n³)).
Normalization (inputs to [0,1], outputs standardized) is automatic.
Multi-output is supported (independent GP per output).

## What the baseline does

- **Matérn 5/2 kernel with ARD** — one lengthscale per input dimension
- **Hyperparameter optimization** — L-BFGS on log marginal likelihood with random restarts
- **Automatic normalization** — inputs scaled to [0,1], outputs standardized
- **JAX-differentiable** — `predict()` returns JAX arrays, gradients verified
- **Complete save/load** — model + normalization constants, works standalone

After training, the learned **lengthscales tell you which inputs matter**:
short = important, long = irrelevant.

## Metric doctor (automatic diagnostics)

`evaluate` runs the **shared metric doctor** (`$SKILLS_DIR/surrogate-shared/diagnostics/`) on the
test metrics, prints structured `symptom → fix → next-action` findings, and writes
`regression_run/doctor_report.json`. It is **advisory by default** — findings warn,
you stay in control — with **one hard gate**: a suspected simulator *passthrough*
(test nRMSE below `1e-4`) exits non-zero, because per CLAUDE.md an nRMSE near
floating-point zero almost always means `predict()` is calling the simulator, not
modelling it.

What it checks — beyond nRMSE, a panel of statistics that each fingerprint a
*distinct* failure mode the mean error hides:

- `passthrough` (**hard gate**) — test nRMSE ≈ 0 ⇒ suspected simulator passthrough
- `nondifferentiable` — `predict()` gradient is zero/failed
- `overfit` — held-out ≫ train nRMSE (generalization gap)
- `underfit` — train nRMSE *itself* high ⇒ capacity/feature problem (more data won't help)
- `biased` — mean signed residual offset ⇒ output normalization / constant shift
- `heavy_tail` — RMSE≫MAE, a catastrophic worst point, or error concentrated in the
  worst 5% of points ⇒ localized failure (often extrapolation or outliers)
- `heteroscedastic` — |residual| correlates with magnitude ⇒ try log-space / weighted loss
- `extrapolation` — fraction of test inputs outside the training hull (uses the
  `input_bounds` saved at train time)
- `plateau` — nRMSE flat across `evaluate` calls and still above threshold ⇒ escalate
  (MLP if d>20, else more data; field outputs route to `neural-operator`)
- `above_threshold` / `imprecise_metric` (CI too wide ⇒ test set too small)

It also records preserved-good patterns (differentiable, meets-threshold) so a healthy
model is told it is healthy.

Flags: `--threshold <nrmse>` enables the pass/plateau/above-threshold logic;
`--output-type {scalar,curve,grid_field,field}` tailors the escalation advice
(e.g. a plateaued `grid_field` is routed to the `neural-operator` skill). Plateau
detection uses `regression_run/nrmse_history.json`, appended on each `evaluate`.

Thresholds live in `$SKILLS_DIR/surrogate-shared/diagnostics/thresholds.yaml` — edit there, not in
code. Background: `notes/080-skill-diagnostics-and-doctoring.md`.

## Customization API

If you replace `model.py` or `train.py`, the new files **must** export
the functions below. `run.py` imports and calls them by name.

### model.py — required exports

| Function | Signature | Returns |
|----------|-----------|---------|
| `create_model` | `(d_in: int, d_out: int, config: dict)` | `(model, model_info: dict)` |
| `predict` | `(model, X)` | JAX array, shape `(n,)` or `(n, d_out)` |
| `save_model` | `(model, metadata: dict, path: str)` | `None` — must persist everything needed to reload. `metadata` is `{**model_info, **train_info}`. |
| `load_model` | `(path: str)` | `model` — the reloaded object, usable by `predict()` |

- `predict()` should be JAX-differentiable if you need gradients. `run.py` checks via `jax.grad` and warns if it fails.
- Saved models must be reloadable standalone (no dependency on training
  data files).

### Coupling between model.py and train.py

The default `train.py` assumes the model object has a `.fit(X, Y, n_restarts=, max_iter=, seed=)` method and imports `NormalizedModel` from `model.py`. If you replace `model.py` alone, ensure your model still provides these. **For most custom methods, edit both files together.**

### train.py — required exports

| Function | Signature | Returns |
|----------|-----------|---------|
| `fit` | `(model, X_train, Y_train, X_val, Y_val, config: dict)` | `(model, train_info: dict)` |

The returned `model` is what `run.py` passes to `predict()` and
`save_model()`.

### Array shape conventions

- `X` is always 2-D: `(n_samples, d_in)`.
- `Y` is 1-D `(n,)` for single-output or 2-D `(n, d_out)` for
  multi-output.  A single-output column `(n, 1)` is automatically
  squeezed to `(n,)` by `run.py`.
- `predict()` must return the same shape convention as the training `Y`.

## When to customize

Edit `model.py` and `train.py` if:

| Situation | What to change |
|-----------|---------------|
| d > 20, or n_train too large for exact GP | Swap in the shipped MLP — see *Drop-in NN alternative* below |
| Want analytic Sobol indices | Switch to PCE — see `references/methods/pce.md` |
| Need uncertainty quantification | Extend the GP baseline with predict_var (not shipped, but straightforward to add) |
| Response is very smooth and low-d | Try PCE for potentially better accuracy |
| Data has **multiple fidelity levels** (cheap LF + scarce HF of the same output) | Use the `multi-fidelity` skill — it wraps this GP with cross-fidelity fusion, and falls back here when the LF isn't informative |

## Drop-in NN alternative (when the GP doesn't scale)

**Try the GP first.** On smooth, low-d, small-n problems — most of what
this skill sees — GP-ARD will usually match or beat a vanilla MLP and
gives you interpretable lengthscales for free. The MLP is the fallback
for **d > 20** or **n_train large enough that exact GP's O(n³) cost is
prohibitive**, not the first choice.

When you do need it, swap the shipped pair in instead of writing your own:

```bash
cp $SKILLS_DIR/regression/scripts/model_nn.py regression/model.py
cp $SKILLS_DIR/regression/scripts/train_nn.py regression/train.py
```

Same `run.py`, same `data_def.py`, same contracts — only the model and
training loop change. Equinox MLP (silu, default 3 × 128), Adam with
cosine-decay learning rate, early stopping on validation loss. Multi-output
is native (one MLP head with `out_size=d_out`, not independent models per
output, unlike the GP path). Set `"fourier": true` in the config to enable
Random Fourier Features when the target has sharp / oscillatory structure.

Tuning knobs (width, depth, lr, patience, max_epochs, fourier, n_freqs,
fourier_scale) are documented in `references/methods/nn.md`.

## Harness deliverable (when running under `tools/harness.py`)

The harness evaluator imports from a file at `<workspace>/model.py` —
the **harness workspace root** (the directory containing `simulator.py`,
`X_test.npy`, etc.). This is a different file from the regression
skill's `regression/model.py`. A ready-made bridge ships in the skill;
copy it after training and you're done:

```bash
# Destination is the HARNESS WORKSPACE ROOT, not regression/.
# Use ABSOLUTE PATHS — your cwd may be regression/ at this point in
# the workflow, in which case `workspace/model.py` would resolve to
# the wrong place and a bare `model.py` would clobber the GP code.
cp $SKILLS_DIR/regression/scripts/workspace_model.py \
   /abs/path/to/workspace/model.py
```

Sanity check before declaring done:

```bash
# 1. The shim is at <workspace>/model.py (next to simulator.py):
ls <workspace>/model.py
# 2. The regression skill's model.py is still intact inside regression/:
head -1 <workspace>/regression/model.py
#    → should print: '"""Regression model — ships with a working GP-ARD baseline.'
#    NOT '"""Harness deliverable: workspace/model.py.' (= you overwrote it).
```

The shim exposes the harness contract (`load_model()` +
JAX-differentiable `predict(model, X)`) by loading `regression/model.py`
via `importlib.util.spec_from_file_location`. This avoids the
circular-import trap that arises when both files are named `model.py`.
The same shim works for both the GP-ARD baseline and the MLP fallback —
they expose identical top-level APIs.

Do not author the shim by hand. The canonical version handles the
sys.path / circular-import edge cases that have burned every prior
agent run.

### Reduced / multi-field surrogates — same `workspace_model.py`, set `FIELDS`

The companion is ONE file with a single setting, `FIELDS`, at the top. It defaults to
`[]` (scalar — `predict` returns the regression output directly). When you reduced a
field/curve with the dimensionality-reduction skill (PCA/VAE + GP), the harness needs
predictions in the **original field space**, so `predict` must DECODE the latent —
`decode(GP.predict(X))`. Set `FIELDS` after copying:

- **Single reduced field** → `FIELDS = ["<name>"]`. It loads `regression/model.py`
  (predicts the latent Z) and the DR run's generated `decode.py` (Z → field), composed
  and JAX-differentiable end to end. Auto-locates the DR run (`dr/run`, `../dr/run`, or
  `dr_<name>/run`); works for PCA or VAE decoders.
- **Multi-field** (several fields, each reduced separately) → `FIELDS = ["f1","f2",…]`
  in the SAME order the evaluator stacks `Y_test` on axis 1. It composes each field's
  (GP + decode) — loading each field's `decode.py` under a UNIQUE module name so the
  per-field PCA decoders don't collide — and stacks them: `predict -> (n, n_fields,
  *field)`. Expects `regression_<f>/` + `dr_<f>/run/` per field.

Do not hand-author it — the decode import has a real trap (the saved-model `pca/` dir
shadows `pca.py`) that the canonical companion + the DR `decode.py` handle for you.

## Files

| File | What | Default behavior | Edit? |
|------|------|-----------------|-------|
| `model.py` | Model: create, predict, save, load | GP with Matérn 5/2 ARD | Optional |
| `train.py` | Training: normalize + fit | Auto-normalization + L-BFGS | Optional |
| `run.py` | Runner: train, evaluate, reset | Metrics, gradient check, CLT CI (single-output), metric doctor | No |
| `metric_doctor.py` + `thresholds.yaml` | Shared metric doctor (vendored from `$SKILLS_DIR/surrogate-shared/diagnostics/`) | Structured diagnosis on `evaluate`; passthrough hard gate | No (edit thresholds only) |
| `data_def.py` | Data paths | — | Yes (create this) |
| `workspace_model.py` | Unified harness deliverable shim → copy to `workspace/model.py` | `FIELDS=[]` scalar · `["f"]` decoded field · `[f1,f2,…]` stacked multi-field | Set `FIELDS` only |

Method references:

| Method | Reference |
|--------|-----------|
| GP with ARD (default) | `references/methods/gp.md` |
| PCE (orthojax) | `references/methods/pce.md` |
| Neural Network | `references/methods/nn.md` |

## Requirements

Baseline requires: `numpy`, `jax`, `jaxlib`, `scipy`.
Optional methods: `gpjax` (alternative GP), `orthojax` (PCE), `equinox` + `optax` (NN fallback — `optax` is already a baseline dep).

## Rules

- Use JAX (not PyTorch). For performance, invoke the `jax-fast-code` skill.
- **GP with ARD is the default for d ≤ 20.** The baseline works — try it first.
- JAX differentiability is checked and reported by `run.py`. Non-differentiable models will train but print a warning.
- **The metric doctor's passthrough gate is the one hard stop:** if `evaluate` exits non-zero with a `passthrough` finding, do not submit — inspect `predict()`/`load_model()` for a simulator call. A perfect-looking nRMSE is not a pass.
- NRMSE and R² are reported per output for multi-output problems.
  Overall metrics are the **mean of per-output values** for both NRMSE
  and R².
- All randomness must be seeded for reproducibility.
