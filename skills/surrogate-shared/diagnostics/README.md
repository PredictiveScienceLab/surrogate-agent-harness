# Shared diagnostics — the metric doctor

A small, dependency-light diagnostic layer shared across the surrogate-modeling
skill family. Born from the design audit in
`notes/080-skill-diagnostics-and-doctoring.md`, which mined
`jax-fast-code`, `cluster-slurm`, and `isolated-agent-runs` for their diagnostics /
doctoring / feedback patterns, and found that `sensitivity-analyzer` had already
brought those patterns into this repo while the *numerical* skills had not.

## What it is

`metric_doctor.diagnose(metrics, *, threshold=, history=, output_type=)` takes the
metrics a skill just produced and returns a structured report of
`symptom → cause → fix → next-action` findings — modelled on jax-fast-code's
`audit` and sensitivity-analyzer's executable decision thresholds.

**Doctrine (chosen 2026-06-22):**
- **Advise by default.** Findings warn; the agent stays in control.
- **One hard gate.** `passthrough` (test nRMSE `< 1e-4`) is the single non-zero
  exit, because CLAUDE.md makes "nRMSE near floating-point zero ⇒ you built a
  passthrough" a non-negotiable stop-and-ask.
- **Record preserved-good patterns**, not only faults.

## Findings

| rule_id | severity | hard gate | fingerprints | fires when |
|---|---|---|---|---|
| `passthrough` | critical | **yes** | simulator passthrough | test nRMSE `< passthrough.nrmse_eps` |
| `nondifferentiable` | high | no | dead gradient | `gradient_ok` false, or `gradient_norm < gradient.min_norm` |
| `overfit` | medium | no | generalization gap | held-out / in-sample nRMSE `> overfit.val_over_train_ratio` (above a floor) |
| `underfit` | medium | no | too little capacity | train nRMSE itself high (`> underfit.train_over_threshold × threshold`) **and** held-out failing |
| `biased` | medium | no | systematic offset | `|bias_norm| > residual.bias_norm` |
| `heavy_tail` | medium | no | localized / outlier failure | `rmse_mae_ratio`, `max_abs_err_norm`, or top-5% `concentration_frac` over its bound |
| `heteroscedastic` | low | no | error scales with magnitude | `|hetero_corr| > residual.hetero_corr` |
| `extrapolation` | medium | no | distribution shift | `extrapolation_frac > extrapolation.max_frac` |
| `plateau` | medium | no | stalled training | nRMSE flat across `≥ plateau.min_points` history points **and** still above threshold |
| `above_threshold` | medium | no | not passing yet | nRMSE `> threshold` (and not already a plateau) |
| `imprecise_metric` | low | no | untrustworthy metric | eval `precision > precision.max_rel_halfwidth` (CI too wide) |

Plateau escalation is tailored by `output_type`: `grid_field` → neural-operator,
`curve` → raise PCA rank / VAE, `scalar` → MLP (if d>20) or more data.

## Use

Library:
```python
from metric_doctor import diagnose, render_text
report = diagnose(eval_metrics, threshold=0.08, history=past_nrmse, output_type="scalar")
print(render_text(report))
if report["hard_gate_tripped"]: ...   # passthrough suspected
```

CLI (vendored next to a skill's `run.py`):
```bash
python metric_doctor.py --metrics eval_results.json \
    --train-info train_info.json --history nrmse_history.json \
    --threshold 0.08 --output-type scalar --out doctor_report.json
# exit 0 = clean / advisory only; exit 2 = passthrough hard gate.
```

## Active passthrough probe — beyond the metric gate

`metric_doctor`'s `passthrough` rule is *metric-based*: it only fires when nRMSE is
suspiciously low. A passthrough with a **lucky, non-zero** nRMSE slips through it,
yet a passthrough is the project's #1 stated integrity threat. `passthrough_probe.py`
adds two cheap **active** probes (modelled on iar's canary — don't trust config,
probe it) that don't depend on the metric:

- **static scan** — an AST scan of `model.py` (and the local modules it imports, up
  to 2 levels) for the tells a real surrogate never shows: importing/calling the
  simulator, its wrapper, or its entrypoint, or hiding it behind a named shim
  (`pure_callback`, `custom_vjp`, `subprocess`, `os.system`, `eval`/`exec`). A real
  surrogate is self-contained — it never imports the solver.
- **latency probe** (opt-in) — times `predict()` per sample and compares to the
  simulator's wall-time per call. A surrogate must be far faster than the solver; if
  `predict()` runs near or slower than the simulator it is probably calling it.

A direct simulator import/call in `model.py` is a **hard gate**; the *same* tell in
an imported helper is downgraded to a loud advisory, because the helper may be a
legitimate **training-time tutor** that `predict()` never routes through (CLAUDE.md).
Wired into `evaluation/evaluate.py` as `passed_passthrough_probe`; the latency probe
activates when the case `expected.yaml` sets `simulator_seconds_per_call:`.

```python
from passthrough_probe import probe
report = probe(model_py="workspace/model.py",                 # static scan
               predict_fn=predict, model=m, X=X_test,         # + latency probe
               sim_seconds_per_call=1.2)
if report["hard_gate_tripped"]: ...    # passthrough strongly suspected
```

```bash
python passthrough_probe.py --model workspace/model.py --out probe.json
# exit 0 = clean / advisory only; exit 2 = a hard gate tripped.
```

## Deploy smoke test — does the deliverable even load?

The passthrough probe and metric doctor judge a *correct-but-suspect* model. The
**deploy smoke test** (`deploy_smoke_test.py`) catches the failure that comes first and
that 130+ green unit tests missed three times: `model.py` that does not *load or run* in
a realistic deploy environment. The bugs are at import/deploy time, not modeling time —
a saved-model `pca/` directory shadowing `pca.py` (cached namespace package), two
`decode.py` colliding in `sys.modules`. They are invisible until something loads
`model.py` from a CWD that is not the run dir, with the saved-model dirs present.

It loads `model.py` EXACTLY as `evaluation/evaluate.py` will (isolated spec, parent on
`sys.path`, `chdir` into the workspace), from an arbitrary CWD, then calls `load_model()`
+ `predict()` on a tiny slice and checks the output is finite with one row per input
(optionally `jax.grad`). Doctor-shaped report; hard gate on import / load / predict
failure, a non-finite or wrong-shaped output. It proves the thing **loads and runs** —
not that it is correct (the evaluator's job) or honest (the passthrough probe's job).

```bash
python deploy_smoke_test.py --model workspace/workspace/model.py \
    --x workspace/workspace/X_test.npy --check-grad
# exit 0 = loads & runs; exit 2 = a hard gate tripped (will fail the same way at grading)
```

The agent runs it after copying the companion `model.py`, BEFORE declaring the build
done (surrogate-modeling SKILL.md step 6b). Validated clean on a real FNO build (5-D
field output) from a scratch CWD — no false positive.

## Layout

```
metric_doctor.py        the diagnosis + CLI + text renderer
passthrough_probe.py    active probes: AST static scan + predict() latency probe
deploy_smoke_test.py    deploy-time load+predict smoke test (import/load/predict/shape/grad)
thresholds.yaml         the single source of truth for every numeric threshold
__init__.py             re-exports diagnose/probe/load_thresholds/render_text/...
tests/test_metric_doctor.py        labeled known-good/known-bad metric corpus
tests/test_passthrough_probe.py    labeled clean/passthrough/tutor probe corpus
tests/test_deploy_smoke_test.py    labeled load/predict fault corpus (import shadow, nan, shape, grad)
```

`thresholds.yaml` is authoritative; `metric_doctor.DEFAULT_THRESHOLDS` mirrors it so
the doctor still runs when vendored into a workspace whose venv lacks PyYAML. A unit
test (`test_embedded_defaults_match_yaml`) fails if the two drift — keep them in sync.

## Architecture — shared infrastructure + per-skill doctors

This module is the **shared core**: the finding schema, the report envelope
(`build_report`), threshold loading, rendering, and the **universal X→Y checks**
(`diagnose()` — passthrough, gradient, overfit/underfit, plateau, above-threshold,
residual diagnostics). Each skill that diagnoses a *different object* ships its own
doctor that **imports this core for the plumbing but defines its own findings**:

| Skill | Doctor | Reuses | Adds |
|---|---|---|---|
| regression | core `diagnose()` | everything | (residual checks live in the core) |
| dimensionality-reduction | `skills/.../scripts/dr_doctor.py` | `build_report`, `make_finding`, render, thresholds | basis findings; **no hard gate** |
| neural-operator | `skills/.../scripts/no_doctor.py` | universal `diagnose()` | FNO findings (rollout, spectral, divergence) |
| multi-fidelity | `skills/.../scripts/mf_doctor.py` | universal `diagnose()` | fusion findings (negative_transfer, rho_collapsed, fusion_not_warranted, nonlinear_relationship, hf_starved) |

Why not one doctor for all? Because the *same metric means different things*: a
reconstruction nRMSE ≈ 0 is a healthy low-rank basis (DR), but a prediction nRMSE ≈ 0
is a simulator passthrough (regression). Share the plumbing, not the diagnoses. See
`notes/080-skill-diagnostics-and-doctoring.md` §5 and `FAILURE_MODES.md`.

## Status

- **regression** — wired into `evaluate` (hard-exit on passthrough). Validated on real
  GP (concrete) + synthetic extrapolation. 21/21 core tests.
- **dimensionality-reduction** — `dr_doctor.py` wired into `pca`. Validated on synthetic
  high-rank vs low-rank fields (the low-rank near-zero recon is correctly *not* a
  passthrough). 8/8 DR tests.
- **neural-operator** — `no_doctor.py` ships and is composable now; run it through
  `no_eval.py` on a workspace (since 2026-11-23 the skill also ships an FNO trainer, `fno.py`,
  whose export `no_eval.py` reads).
- **multi-fidelity** — `mf_doctor.py` composes the universal `diagnose()` (inherits the
  passthrough hard gate) + fusion findings. 11/11 mf tests; caught a real
  negative-transfer failure during the forrester-multifidelity validation.
- **orchestrator** — uses the doctors' reports for the cross-skill basis-vs-regressor
  read (surrogate-modeling SKILL.md step 6d).
- **passthrough probe** — `passthrough_probe.py` wired into `evaluate.py`
  (`passed_passthrough_probe`). Validated end-to-end: a passthrough with a *passing*
  nRMSE (0.02) is failed by the static scan; the real FNO model (imports inference
  funcs from a baseline that also defines `simulate()`) is correctly a HIGH advisory,
  not a hard gate. 18/18 probe tests.
