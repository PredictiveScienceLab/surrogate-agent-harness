# Autoregressive co-kriging GP (Kennedy–O'Hagan)

The default multi-fidelity formulation. A worked, runnable implementation is in
`../examples/cokriging_gp.py` — read it alongside this note.

## Model

Two fidelity levels, low `L` and high `H`. The autoregressive (AR1) assumption:

```
y_L(x) ~ GP(0, k_L(x, x'))
y_H(x) = ρ · y_L(x) + δ(x),    δ ~ GP(0, k_δ(x, x')),  δ ⊥ y_L
```

- `ρ` (scalar) — how much of the LF signal carries into HF (the linear scaling).
- `δ(x)` — the additive **discrepancy**: structure HF has that LF lacks.
- Setting `ρ = 1` recovers the simpler **additive discrepancy** model
  `y_H = y_L + δ`; setting `δ = 0` says HF is just scaled LF.

## Joint covariance

Stack observations `z = [y_L; y_H]`. The AR assumption induces a block kernel:

```
Cov(y_L, y_L) = k_L
Cov(y_L, y_H) = ρ · k_L
Cov(y_H, y_H) = ρ² · k_L + k_δ
```

Implement this as **one GP over augmented inputs** `X̃ = [x, f]`, `f ∈ {0, 1}`,
with a custom kernel that switches on the fidelity flags of its two arguments:

| `(f₁, f₂)` | kernel value |
|------------|--------------|
| `(0, 0)`   | `k_L(x₁, x₂)` |
| `(0, 1)` / `(1, 0)` | `ρ · k_L(x₁, x₂)` |
| `(1, 1)`   | `ρ² · k_L(x₁, x₂) + k_δ(x₁, x₂)` |

`k_L` and `k_δ` are ordinary stationary kernels (RBF/Matérn) with **ARD**
lengthscales. See `TwoFidelityARKernel.evaluate` in the example.

## Noise

Use **per-fidelity** observation noise: a diagonal that takes `noise_L` on LF
rows and `noise_H` on HF rows (HF is usually quieter). In the example this is
`diag = where(f == 0, noise_L, noise_H)`.

## Training

Fit the hyperparameters by minimizing the negative log marginal likelihood under
`jax_enable_x64` with JAX-native L-BFGS (`optax.lbfgs`) — the right tool for the
smooth, low-dim GP NLL surface — using random restarts on the ARD lengthscales.

**Prefer the RECURSIVE (Le Gratiet) fit, not the joint augmented-GP fit, whenever
n_LF ≫ n_HF.** Two ways to fit the same AR model:

- *Joint* — one GP over all `[x, f]` rows, all hyperparameters (incl. ρ and the
  discrepancy) optimized together. This is what `examples/cokriging_gp.py` shows
  and it is the textbook form, but its marginal likelihood is **dominated by the
  many LF rows**: the optimizer perfects the LF fit and leaves ρ / the discrepancy
  nearly unconstrained by the few HF points.
- *Recursive* — (1) fit the LF GP on LF data; (2) fit the HF stage
  `y_H = ρ·μ_L(x) + δ(x)` on the HF points alone, with `μ_L` the LF posterior mean
  and ρ initialised by least squares of `y_H` on `μ_L(x_H)`. The HF stage now
  actually *sees* the HF data. See `examples/recursive_cokriging.py`.

This is not a stylistic choice — on the Forrester benchmark (200 LF, 8 HF) the
joint fit collapsed to **ρ = 0.45, HF-test nRMSE 1.36** (worse than an HF-only GP
baseline → `negative_transfer`), while the recursive fit recovered **ρ = 2.00,
nRMSE 4e-4**. If you must use the joint fit, watch the `mf_doctor` `rho_collapsed`
/ `negative_transfer` findings closely.

Recursive also scales: stage 1 is an exact GP only here, but because the HF stage
consumes just `μ_L(x)`, you can swap stage 1 for a sparse/variational GP or the
`regression` NN path when n_LF is large — see SKILL.md → *Scaling to large LF*.
The joint fit cannot (it forms one GP over all `n_LF + n_HF` rows).

## Prediction

Always predict at HF: build `X_test_aug = [x_test, 1]` and condition the joint GP
on all training rows (both fidelities). Return the posterior **mean** as the
point prediction; the **variance** is free UQ if the case wants it. The posterior
mean is a smooth function of `x_test`, so `jax.grad` flows through `predict` —
this is what satisfies the autodiff requirement.

## Go / no-go (recap from SKILL.md)

Before fitting, confirm fusion is justified: `n_LF / n_HF ≥ 3` **and**
cross-fidelity correlation `≥ 0.5` (correlate `y_LF` evaluated at the HF input
locations against `y_HF`). If not, drop LF and fit HF-only with `regression`.

## Diagnosing the fit

- **`ρ ≈ 0`** after training ⇒ LF contributes nothing; you effectively have an
  HF-only GP. Reconsider whether fusion was warranted (go/no-go should have
  caught this).
- **Structured residuals** of the HF posterior mean vs. HF truth (a pattern, not
  noise) ⇒ the linear-ρ assumption is too weak. Escalate to NARGP.
- **Ill-conditioned / NaN NLL** ⇒ ensure float64 and a small jitter on the
  diagonal; check ARD lengthscales aren't collapsing.

## Nonlinear extension (NARGP)

When the LF→HF map is nonlinear (ρ effectively varies across the input space),
replace the linear `ρ · y_L(x)` with a GP over an **augmented input that includes
the LF prediction**:

```
y_H(x) = g( x, y_L(x) ) + δ(x),    g ~ GP
```

Train in two stages: (1) fit the LF GP on LF data; (2) fit `g` on HF data using
features `[x, μ_L(x)]`, where `μ_L` is the LF posterior mean. Predict by pushing
`x` through the LF GP, then through `g`. Differentiability is preserved because
both stages are GP posterior means. Use NARGP only when the AR1 residual check
above shows the linear assumption failing — it has more parameters and is easier
to overfit with very few HF points.

## Beyond two fidelities

For ≥ 3 levels, chain the AR recursion (`y_k = ρ_{k-1}·y_{k-1} + δ_k`) or move to
a linear model of coregionalization (LMC). Out of scope for the 2-level default;
note it in your summary if a case needs it.
