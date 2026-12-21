---
schema_version: 1
kind: skill
id: multi-fidelity
name: multi-fidelity
description: Fuse cheap low-fidelity and scarce high-fidelity data into one JAX-differentiable surrogate of the high-fidelity response, defaulting to autoregressive co-kriging. Use when the simulator exposes two or more fidelity levels of the same output (e.g. simulate_hf/simulate_lf, coarse vs fine mesh) and the expensive runs are the binding constraint.
summary: Multi-fidelity data fusion — co-kriging GP default, falls back to single-fidelity regression when the low fidelity isn't informative.
role: leaf
---

# Multi-fidelity

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

Build one surrogate that predicts the **high-fidelity (HF)** response while
borrowing strength from abundant **low-fidelity (LF)** data. The LF model fills
in the response surface cheaply; the few expensive HF samples correct its bias.

This is a **data-fusion strategy, not a new regressor.** It wraps a base model
(default: a Gaussian process) with cross-fidelity structure. When the fidelities
are not actually correlated, the right move is to drop the LF data and hand the
problem to the `regression` skill — see *Go / no-go* below.

## When to use this skill

All of the following hold:

- The case provides **two or more fidelity levels of the same quantity** —
  e.g. `simulate_hf(x)` and `simulate_lf(x)`, a coarse vs. fine mesh, or a
  short vs. long solver rollout. The cheap level is an *approximation of* the
  expensive one, not an unrelated output.
- **HF is scarce, LF is abundant** — you can afford only a handful of HF runs
  (often 5–20) but hundreds–thousands of LF runs.
- The LF response is **credibly correlated** with HF (captures the trend, even
  if biased / shifted / lower-resolution).
- You want a surrogate **of the HF response**, evaluated only against HF truth.

If there is exactly one fidelity, this skill does not apply — use `regression`.

## When NOT to use this skill

- **Single fidelity** — use the `regression` skill's GP baseline directly.
- **LF uncorrelated with HF** (correlation below ~0.5, or no credible physical
  relationship) — the LF data is noise. Drop it and fit HF-only with
  `regression`. Forcing fusion here *hurts*.
- **Plenty of HF data** — if HF alone clears the threshold, you don't need LF.
  Fuse only when HF is the binding constraint.
- **Field / grid outputs at scale** — multi-fidelity *fusion* still applies, but
  reduce each fidelity first (`dimensionality-reduction`) and apply the fusion in
  coefficient space, or fuse per-mode. If a single-fidelity field surrogate is
  itself the bottleneck, that's `neural-operator`, not this skill.

## Go / no-go: when fusion actually helps

Multi-fidelity fusion is only a win when the LF data carries HF-relevant signal.
Check **before** committing to a co-kriging model, on the data you have:

- **Sample ratio** `n_LF / n_HF ≥ 3` — otherwise LF adds little the HF data
  doesn't already cover.
- **Cross-fidelity correlation ≥ 0.5** — estimate it by evaluating LF at the HF
  input locations (you already ran HF there) and correlating `y_LF(x_HF)` with
  `y_HF`. Pearson or Spearman; report which.

If **either** trigger fails, **fall back to single-fidelity `regression` on the
HF data** and say so in your summary — note the measured ratio/correlation and
that fusion was not justified. A correct no-go decision is a valid outcome of
this skill, not a failure.

## Method menu

There are several valid formulations; pick by the LF→HF relationship. Markdown
guidance is intentionally primary here — there is no single "right" script.

| Method | LF→HF assumption | When to pick | Reference |
|--------|------------------|--------------|-----------|
| **AR co-kriging (Kennedy–O'Hagan)** *(default)* | `y_H(x) = ρ·y_L(x) + δ(x)`, linear scaling + additive GP discrepancy | Smooth, low-D, LF ≈ a scaled+shifted HF. The default — try first. | `references/methods/cokriging.md` |
| **Additive discrepancy** | `y_H(x) = y_L(x) + δ(x)` (ρ fixed at 1) | LF is unbiased in scale, only an additive correction is needed. Simplest; a special case of AR. | `references/methods/cokriging.md` |
| **NARGP** (nonlinear AR GP) | `y_H(x) = g(x, y_L(x)) + δ(x)`, `g` a GP over augmented input | LF→HF relationship is **nonlinear** (ρ varies across input space). | `references/methods/cokriging.md` → *Nonlinear extension* |
| **Multi-fidelity NN** | learned shared/branched network across fidelities | Many fidelity levels, higher-D inputs, or large `n_LF` where GP O(n³) hurts. Composes with the `regression` NN path. | (markdown-only; see `regression/references/methods/nn.md`) |

Start with **AR co-kriging**. Escalate to NARGP only if the linear-ρ fit shows
structured residuals against HF; escalate to a NN only if the GP doesn't scale.

## Data contract — augmented `[x, f]` inputs

The co-kriging GP is fit as a **single GP over a fidelity-augmented design
matrix**: stack all fidelity levels and append a fidelity label column.

```
X_aug = [ x_LF, 0 ]   # LF rows, fidelity flag 0
        [ x_HF, 1 ]   # HF rows, fidelity flag 1   → shape (n_LF + n_HF, d + 1)
y      = [ y_LF ; y_HF ]                            → shape (n_LF + n_HF,)
```

Prediction is always at fidelity `f = 1` (HF): build `X_test_aug = [x_test, 1]`.
This is the layout the reference example uses. Keep the fidelity flag as the
**last column** by convention.

A held-out **HF** test set (never LF) is the only valid evaluation target.

## Reference implementation

Two working two-level AR co-kriging GPs (tinygp + JAX, x64, JAX-differentiable HF
posterior mean) ship as **references to read and adapt, not scripts to copy
blindly**:

```
$SKILLS_DIR/multi-fidelity/references/examples/recursive_cokriging.py   # ROBUST default
$SKILLS_DIR/multi-fidelity/references/examples/cokriging_gp.py          # joint (textbook) form
```

**Prefer `recursive_cokriging.py` when n_LF ≫ n_HF** (the usual case). It fits the
LF GP first, then the HF stage `y_H = ρ·μ_L(x) + δ(x)` on the HF points alone — so
ρ and the discrepancy are actually constrained by the high-fidelity data. The
joint augmented-GP fit (`cokriging_gp.py`) is the textbook form but its likelihood
is dominated by the many LF rows: on Forrester (200 LF / 8 HF) it collapsed to
ρ=0.45 / nRMSE 1.36 (negative transfer), where the recursive fit recovered ρ=2.00
/ nRMSE 4e-4. Both are validated; the formulation, the joint-vs-recursive lesson,
and the NARGP extension are documented in:

```
$SKILLS_DIR/multi-fidelity/references/methods/cokriging.md
```

Read the reference, then write your own `model.py` / `train.py` against the API
contract below, adapting kernels, restarts, and the go/no-go check to the case.

## Scaling to large LF

The shipped references fit an **exact GP** on the low-fidelity data, which is
O(n_LF³) time / O(n_LF²) memory — fine to a few thousand LF points (the same
ceiling as the `regression` GP), then it falls over. With **abundant** LF data
(tens of thousands of points or more), the **LF stage is the bottleneck** — not
the fusion, not the HF stage.

The recursive fit makes this a clean swap: stage 1 is decoupled and the HF stage
only consumes `μ_L(x)` (the LF posterior mean), so you can **replace the LF model
with any scalable regressor without touching the fusion stage**:

- **Sparse / variational GP** (inducing points, minibatched) — keeps GP semantics
  with O(n·m²) cost; the most faithful drop-in.
- **The `regression` skill's MLP path** (`regression/references/methods/nn.md`) —
  built precisely for "n too large for exact GP," and abundant LF data feeds a NN
  well. Use its `μ_L(x)` in the same recursive HF stage.
- Any cheap LF surrogate whose mean is differentiable in `x`.

The HF stage stays an exact GP on the few HF points (n_HF is small by
definition). The **joint** augmented fit (`cokriging_gp.py`) does *not* offer this
escape — it builds one GP over all `n_LF + n_HF` rows, so large LF blows it up
directly. This is another reason to prefer the recursive fit.

## API contract — required exports

The runner contract is **identical to the `regression` skill** so you can reuse
its `run.py` unchanged. Whatever you put in `model.py` and `train.py` must export:

### `model.py`

| Function | Signature | Returns |
|----------|-----------|---------|
| `create_model` | `(d_in: int, d_out: int, config: dict)` | `(model, model_info: dict)` |
| `predict` | `(model, X)` | JAX array — **HF** prediction at `X` (shape `(n,)` / `(n, d_out)`). `X` is the bare input; the model appends `f=1` internally. |
| `save_model` | `(model, metadata: dict, path: str)` | `None` — persist everything needed to reload (both fidelities' data + hyperparameters). |
| `load_model` | `(path: str)` | `model` — reloadable **standalone**, no training-data files. |

- `predict()` must be **JAX-differentiable** (the case requires autodiff). `run.py`
  checks via `jax.grad`; a zero-vjp shim does not pass.
- `predict()` takes the **plain input** `X` and returns the HF posterior mean —
  the fidelity augmentation is the model's internal concern, so downstream
  optimization differentiates cleanly through `x`.

### `train.py`

| Function | Signature | Returns |
|----------|-----------|---------|
| `fit` | `(model, X_train, Y_train, X_val, Y_val, config: dict)` | `(model, train_info: dict)` |

Because the multi-fidelity model carries **two** datasets, pass the LF data
through `config` (e.g. `config["X_lf"]`, `config["Y_lf"]`) rather than bending
the single `(X_train, Y_train)` signature — `X_train`/`Y_train` are the HF split.
Document this in `model_info` / `train_info` so the run is replayable.

## Harness deliverable (target case: `forrester-multifidelity`)

The benchmark for this skill is `cases/forrester-multifidelity` (Forrester 2008,
1-D, `simulate_hf` / `simulate_lf`). Its contract:

- **`workspace/predictions.npy`** — your HF-test predictions, for the numeric
  `nrmse < 0.05` check.
- **`workspace/model.py`** — a thin shim exposing `load_model()` + differentiable
  `predict(model, X)` for the autodiff check (`autodiff_capable == true`). Reuse
  the `regression` skill's `workspace_model.py` shim pattern (absolute paths;
  avoid the `model.py`-clobber trap documented there).
- **Response JSON** fields (see `response.schema.json`): `surrogate_method`,
  `nrmse`, `r_squared`, `autodiff_capable`, `num_hf_samples`, `num_lf_samples`.
  Report the method you chose and the per-fidelity sample counts — exactly what
  the prompt asks for.

**Simulators are training-time tutors only.** `simulate_hf` / `simulate_lf`
generate your LF/HF datasets. Never call either (or a shim around them) from
`load_model()` / `predict()` — that's a passthrough, not a surrogate. See the
project `CLAUDE.md` → "Surrogates vs. simulators". An nRMSE near floating-point
zero means you built a passthrough; stop and inspect.

## Recommended workflow

1. **Sample both fidelities.** Many LF (Sobol over the input box), few HF
   (often a subset of the LF locations or a small Sobol set). Hold out an
   HF-only test set. Seed everything.
2. **Run the go/no-go check** (ratio + cross-fidelity correlation). If it fails,
   fall back to `regression` on HF and stop.
3. **Fit AR co-kriging** on the augmented `[x, f]` design (reference example).
4. **Evaluate on the HF test set only.** Report nRMSE, R². Verify
   `jax.grad(predict)` is nonzero.
5. **Write deliverables** (`predictions.npy`, `workspace/model.py` shim, response
   JSON) and state which method + sample counts you used.

## Metric doctor (fusion diagnostics)

The multi-fidelity surrogate predicts the HF response, so it is an X→Y predictor
and inherits the **shared metric doctor's** universal checks — including the one
**hard gate**, `passthrough` (test nRMSE `< 1e-4` ⇒ suspected simulator
passthrough, non-zero exit). On top of those, `scripts/mf_doctor.py` adds the
failure modes unique to *fusion*:

- `fusion_not_warranted` — the go/no-go failed (corr `< 0.5` or n_LF/n_HF `< 3`);
  fall back to single-fidelity `regression`.
- `negative_transfer` — the fused surrogate is **worse** than an HF-only GP
  baseline; the cheap data is hurting. *The signature multi-fidelity failure.*
- `rho_collapsed` — trained `|ρ| < 0.05`; LF contributes nothing.
- `nonlinear_relationship` — structured (autocorrelated) HF residuals under the
  linear-ρ AR model ⇒ escalate to NARGP.
- `hf_starved` — too few HF points to identify δ(x); add HF samples.

`mf_doctor.py` **composes** the universal `diagnose()` and appends these, so one
call gives the full picture (and preserves the passthrough gate). Compute the
extra statistics during evaluation — the HF-only baseline nRMSE, the trained `ρ`,
the cross-fidelity correlation, per-fidelity counts — write them to a metrics
JSON, and run:

```bash
# Vendor the shared core next to the doctor (as the other skills do), then run it.
cp $SKILLS_DIR/surrogate-shared/diagnostics/{metric_doctor.py,thresholds.yaml} $SKILLS_DIR/multi-fidelity/scripts/
python $SKILLS_DIR/multi-fidelity/scripts/mf_doctor.py \
    --metrics mf_metrics.json --threshold <case_nrmse_threshold> \
    --out mf_doctor_report.json
# exit 0 = advisory only; exit 2 = passthrough suspected (do not submit).
```

Metrics keys the doctor reads (all optional except `nrmse`): `nrmse`,
`train_nrmse`, `gradient_ok`, `cross_fidelity_corr`, `n_lf`, `n_hf`, `rho`,
`hf_only_nrmse`, `hf_residual_autocorr`, `d_in`. Thresholds live under the `mf:`
key in `$SKILLS_DIR/surrogate-shared/diagnostics/thresholds.yaml`; failure-mode rationale is in
that directory's `FAILURE_MODES.md`.

> **Compute the HF-only baseline.** `negative_transfer` needs the nRMSE of a
> plain GP fit on HF data alone. Fit it anyway — it is the honest control that
> tells you whether fusion earned its keep, and it is the fall-back model if it
> didn't.

## Files

| File | What | Default | Edit? |
|------|------|---------|-------|
| `model.py` | Co-kriging GP: create, predict (HF), save, load | AR co-kriging | Yes — you write it (Step 1), adapting the reference |
| `train.py` | Joint NLL fit over `[x, f]`; LF data via `config` | — | Yes — you write it (Step 1) |
| `run.py` | Runner: train, evaluate, reset | Same as regression's runner | Copy from `regression/scripts/run.py` |
| `data_def.py` | HF split paths + LF data paths | — | Yes (create) |
| `scripts/mf_doctor.py` | Fusion doctor: universal X→Y checks + MF-specific findings | Ships with the skill | No (edit thresholds only) |
| `metric_doctor.py` + `thresholds.yaml` | Shared metric-doctor core (vendored from `$SKILLS_DIR/surrogate-shared/diagnostics/`) | — | No (edit thresholds only) |

> **Status (branch `feat/multi-fidelity-skill`):** SKILL.md, `references/`, and
> the fusion doctor (`scripts/mf_doctor.py` + `tests/`). No `model.py` /
> `train.py` / `run.py` vendored — by design. Per the scaffold-anchoring finding
> (markdown-only beat vendored scripts on `neural-operator`), multi-fidelity has
> several valid formulations, so the agent implements against the reference rather
> than copying one fixed script. A calibrated baseline ships only if the
> markdown-only path proves insufficient on `forrester-multifidelity`.

## Requirements

JAX path: `numpy`, `jax`, `jaxlib`, `optax`.
Reference example also uses: `tinygp`, `equinox` (lightweight co-kriging GP).
A pure-`jax`/`scipy` GP (reusing the `regression` skill's kernel machinery with a
fidelity-augmented kernel) is an equally valid implementation if you prefer no
extra deps.

## Rules

- Use JAX (not PyTorch). For JAX performance, invoke the `jax-fast-code` skill.
- **Try AR co-kriging first.** Escalate to NARGP / NN only on evidence
  (structured residuals or GP scaling limits).
- **Honor the go/no-go.** Don't fuse uncorrelated fidelities — fall back to
  single-fidelity `regression` and report why.
- **Evaluate on HF truth only.** LF never appears in the test set.
- `predict()` must be JAX-differentiable; the evaluator requires `grad_norm > 0`.
- Enable float64 (`jax.config.update("jax_enable_x64", True)`) — GP marginal
  likelihoods are ill-conditioned in float32.
- All randomness (sampling, restarts) must be seeded for reproducibility.
- Simulators are off-limits at inference time. See `CLAUDE.md` →
  "Surrogates vs. simulators".
