# Failure modes → solutions (doctoring reference)

The doctoring knowledge base for the surrogate-skill family. Every statistic the
doctors compute maps to a failure mode and at least one prose solution. The
machine-readable form of each row is a `make_finding(...)` call in the relevant
doctor; this file is the human-readable index and rationale.

Architecture (see `notes/080-skill-diagnostics-and-doctoring.md` §5):
**shared infrastructure + reusable universal checks (in `skills/surrogate-shared/diagnostics`)
+ a per-skill doctor for specialized statistics.** A finding's *semantics* belong to
the skill; only the report plumbing is shared. Advise-by-default; the **one hard
gate** is `passthrough`, and it belongs only to the X→Y predictor skills.

---

## Universal — any X→Y predictor (regression, neural-operator, the final surrogate)

| Finding | Statistic | Failure mode | Solution |
|---|---|---|---|
| `passthrough` **(HARD GATE)** | test nRMSE `< 1e-4` | predict() is calling the simulator, not modelling it | Stop. Audit `predict()`/`load_model()` for any simulator call (direct, `pure_callback`, `custom_vjp`, subprocess). A perfect nRMSE is not a pass (CLAUDE.md). |
| `nondifferentiable` | gradient norm ≈ 0 / grad check fails | gradients can't flow through predict() | Remove `np`/`.item()`/host hops and any `stop_gradient`/zero-vjp shim; keep predict pure-JAX. |
| `overfit` | held-out / train nRMSE `> 3×` — but for **interpolating models** (train nRMSE `< 0.01`, e.g. an exact GP) compares **test vs val** instead, since train nRMSE → 0 makes the train ratio meaningless | generalization gap | More data (grow), regularization / weight decay, or less capacity. |
| `underfit` | train nRMSE itself high | too little capacity / weak features | Add capacity (MLP, more modes), add features, check inputs drive the output. **More data won't help.** |
| `plateau` | nRMSE flat across cycles, still failing | the current method has saturated | Escalate by output type: scalar→MLP (if d>20) or more data; curve→PCA rank/VAE; **grid field→neural-operator**. |
| `above_threshold` | nRMSE `>` case threshold | not passing yet (still improving) | Grow + refit, re-measure to see if it's improving or plateaued. |
| `imprecise_metric` | eval CI half-width / nRMSE `> 0.25` | test set too small to trust the metric | Enlarge the test set before treating nRMSE as pass/fail. |

### Active passthrough probes — catch a passthrough the metric gate misses

`passthrough` above is *metric-based*: it only fires when nRMSE is suspiciously
low. A passthrough with a **lucky, non-zero** nRMSE (the simulator behind a noisy
`custom_vjp`, or solved on a subsampled grid) sails through it. `passthrough_probe.py`
adds two cheap **active** probes that don't depend on the metric — modelled on iar's
canary (don't trust config, probe it). Wired into `evaluation/evaluate.py`
(`passed_passthrough_probe`). A direct simulator tell in `model.py` is a hard gate;
the same tell in an *imported helper* is a loud advisory (the helper may be a
training-time tutor `predict()` never calls — see the calibration note below).

| Finding | Probe | Hard gate | Failure mode | Solution |
|---|---|---|---|---|
| `sim_import` | static AST scan | **yes** (in model.py) | model imports `simulator` / `simulator_wrapper` / the sim entrypoint | Delete the import. predict()/load_model() must be self-contained trained weights + pure JAX. |
| `sim_call` | static AST scan | **yes** (in model.py) | model calls `simulate()` / `collect_data()` / `run_simulation()` | Replace the simulator call with the trained forward pass. A shim around it still doesn't pass. |
| `latency_passthrough` | latency probe | **yes** | predict() is **slower** than the simulator (speedup < 1) | A surrogate can't be slower than the solver it replaces — audit predict() for a passthrough. |
| `solver_import` | static AST scan | no | imports a PDE/FEM solver lib (`fenics`, `dolfin`, `fipy`, …) | Confirm it's only grid/coordinate helpers, not equation evaluation. |
| `shim` | static AST scan | no | uses `pure_callback` / `custom_vjp` / `io_callback` | Confirm it wraps model math, not a host-side solver call. A low grad norm alongside is a red flag. |
| `subprocess_shim` | static AST scan | no | shells out (`subprocess.*`, `os.system`, `eval`/`exec`) | A surrogate has no reason to spawn a process at inference — confirm no solver subprocess. |
| `slow_inference` | latency probe | no | predict() < `latency_min_speedup`× (default 10×) faster than the sim | Optimize the predict path (jit/vmap — jax-fast-code) or confirm it does no solver-scale work. |

The latency probe needs a simulator-cost reference, so it is **opt-in**: set
`simulator_seconds_per_call:` in the case `expected.yaml`. The static scan always runs.

### Residual diagnostics — any predictor with point residuals
| Finding | Statistic | Failure mode | Solution |
|---|---|---|---|
| `biased` | mean residual / std(y) `> 0.10` | systematic offset | Check output normalization / a constant shift in predict(); a consistent sign = shifted conditional mean. |
| `heavy_tail` | RMSE/MAE, max-error, or top-5% concentration high | a few points carry the error | Inspect the worst points — usually extrapolation, label noise, or under-covered regions. Don't trust the mean there. |
| `heteroscedastic` | corr(\|resid\|, \|y\|) `> 0.40` | error scales with magnitude | Model in log space, use a relative/weighted loss, or a variance-aware model. |
| `extrapolation` | frac of test inputs outside train hull `> 0.20` | distribution shift | Cover the test region with training data, or restrict the claimed domain. Out-of-hull error is not a fit problem. |

---

## Dimensionality-reduction — diagnoses the BASIS (no hard gate)

Reconstruction error has *different semantics*: a reconstruction nRMSE ≈ 0 is **good**
(genuinely low-rank data), never a passthrough — unless the rank is large.

| Finding | Statistic | Failure mode | Solution |
|---|---|---|---|
| `recon_floor` | val reconstruction nRMSE `> 0.05` | basis too coarse; this is the floor for ANY downstream model | Raise `--variance`/rank. If the floor plateaus as rank grows, the data isn't low-rank: more data or VAE. |
| `recon_generalization_gap` | val/train reconstruction nRMSE `> 3×` | basis fits train fields but not held-out (rank ≫ data, or dist-shift) | Lower the variance target/rank, or collect more fields. |
| `rank_inflated` | rank `> 0.5 × n_train` | basis is data-starved; downstream inputs are noisy | Trim components (lower variance target) or add data. If intrinsic dim really is high, PCA is inefficient — VAE. |
| `per_field_imbalance` | worst-field / median-field nRMSE `> 3×` | one field swamps a shared basis | Give that field its own PCA rank, or fix per-field scaling. |

---

## Neural-operator (FNO) — diagnoses the OPERATOR/dynamics

Ported from `skills/neural-operator/references/methods/fno.md`. Wired once the FNO
runner exists (it currently ships markdown only); the check pack lives in
`skills/neural-operator/scripts/no_doctor.py`.

| Finding | Statistic | Failure mode | Solution |
|---|---|---|---|
| `loss_divergence` | training loss grows in epoch 1 | inputs not normalized / spectral init too large | Normalize inputs; init spectral weights at `1/(in·out)` scale. |
| `mode_starved` | train loss plateaus high | too few Fourier modes for the problem | Increase `n_modes`, then `width`. |
| `spectral_overfit` | train loss low, val nRMSE high | too many modes for the data | Lower `n_modes`, add weight decay, more data. |
| `rollout_divergence` | single-step OK, rollout nRMSE blows up | trained single-step, evaluated long-horizon | Train with autoregressive rollout loss (≥ 50 steps). |
| `high_freq_error` | error concentrated in high-frequency content / sharp features smeared | spectral path can't resolve high freqs | `jifty` Fourier-feature lift, or more modes. |
| `nondifferentiable` | gradient norm ≈ 0 | non-differentiable custom layer / detach | Remove `stop_gradient`/`custom_vjp`; the pure FNO path is differentiable. (universal) |

(FNO also inherits the universal `passthrough`, `overfit`, `plateau`, `above_threshold`,
and residual checks via the shared core — it is an X→Y predictor.)

---

## Multi-fidelity — diagnoses the FUSION

The multi-fidelity surrogate predicts the **high-fidelity** response, so it is an
X→Y predictor: `skills/multi-fidelity/scripts/mf_doctor.py` **composes** the universal
`diagnose()` (inheriting the `passthrough` hard gate, `overfit`, `underfit`, residual
checks, ...) and appends the failure modes unique to fusing two fidelity levels. The
signature ones — `negative_transfer` and `rho_collapsed` — catch the way fusion fails
silently: the model looks fine, but you would have done better ignoring the cheap data.

| Finding | Statistic | Failure mode | Solution |
|---|---|---|---|
| `fusion_not_warranted` | corr(LF@HF, HF) `<` 0.5 **or** n_LF/n_HF `<` 3 | the go/no-go check failed — the LF data isn't informative/abundant enough to fuse | Drop LF; fit HF-only with the `regression` skill. A correct no-go is a valid outcome. |
| `negative_transfer` | MF HF-test nRMSE `>` HF-only GP baseline | the cheap LF data is *actively hurting* accuracy | Fall back to single-fidelity `regression`; or if the fidelities really are related, switch the linear-ρ AR form to NARGP. |
| `rho_collapsed` | trained \|ρ\| `<` 0.05 | LF contributes nothing — an HF-only GP in disguise | Re-examine LF coverage if go/no-go passed; otherwise treat the problem as single-fidelity. |
| `nonlinear_relationship` | lag-1 autocorr of HF residuals (ordered by input) `>` 0.5 | the LF→HF map isn't a constant scaling; AR1 is too weak | Escalate AR co-kriging → NARGP: a GP over `[x, μ_L(x)]`. See `multi-fidelity/references/methods/cokriging.md`. |
| `hf_starved` | n_HF `<` max(5, 2·(d+1)) | discrepancy GP δ(x) underdetermined; predictions collapse toward ρ·LF | Add HF samples (the expensive but necessary ones), ideally where LF and HF most disagree. More LF won't help. |

(Multi-fidelity also inherits every universal X→Y check via the shared core. The
positive `positive_transfer` is recorded when the fused surrogate beats the HF-only
baseline.) Thresholds live under the `mf:` key in `thresholds.yaml`.
