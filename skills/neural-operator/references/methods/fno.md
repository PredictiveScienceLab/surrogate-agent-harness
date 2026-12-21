# Fourier Neural Operator (FNO)

Implementation reference for the FNO architecture used by this skill.
`scripts/fno.py` implements what is described here (1D and 2D). Read this
before changing it, or before writing your own operator: it says what each
choice is for and when the default is wrong.

How the names here map to `fno.py` flags: `n_modes` is `--modes`, `width` is
`--width`, the number of Fourier blocks is `--depth`, `proj_hidden` is `--proj`,
`padding` is `--pad-frac` (a fraction of the grid, not a point count),
`initial_step` is `--history`, `t_train` is `--rollout-steps`. `fno.py`'s default
`--rollout-steps` is 5, which is cheap and often too short: see below.

The defaults below are starting points that work well on typical 1D/2D
PDE rollout problems on regular grids. Treat them as priors, not as
required values — tune per the guidance in "When the defaults are wrong"
and "Common pitfalls" sections.

## Concept

FNO learns an operator `G: a(x) → u(x)` between function spaces by
operating in Fourier space. Each Fourier block:

1. Lifts a per-grid-point feature vector through a **spectral
   convolution**: FFT → keep first `n_modes` low-frequency Fourier
   coefficients → multiply by learned complex weights → zero-pad
   high modes → inverse FFT.
2. Adds a **pointwise linear** (1×1 convolution along spatial axes)
   that captures features the truncated spectral path misses.
3. Applies a smooth activation (GELU).

Stacking 4–6 such blocks between a **lifting** layer (input channels →
`width`) and a **projection** layer (`width` → output channels) gives
the full FNO. The spectral path captures global correlations; the
pointwise path handles local details and discontinuities.

## Architecture (1D)

```
Input:    (batch, n_x, in_channels)          # channel-last
   │
   ▼
Lifting:  Linear(in_channels → width)        # applied pointwise
   │
   ▼
[ FourierBlock ] × 4
   │   x ─→ FFT_x ─→ truncate(n_modes) ─→ W_spectral ─→ pad ─→ iFFT_x ─→ s
   │   x ─→ Linear(width, width)                                       ─→ p
   │   y = GELU(s + p)
   ▼
Projection: Linear(width → 128) → GELU → Linear(128 → out_channels)
   │
   ▼
Output:   (batch, n_x, out_channels)
```

For 2D, replace `FFT_x` with `rfft2` and truncate `(modes_y, modes_x)`.
For 3D, use `rfftn` over the spatial axes.

## Channel-last layout (IMPORTANT)

Inside the network the layout is **channel-last**: `(batch, n_x[, n_y], channels)`.
Frames that the network sees together are stacked into the channel axis.

On disk, the data this skill reads is **time-first, channel-last**:

```
1D, time-dependent:    (n, n_t, n_x)  or  (n, n_t, n_x, n_channels)
2D, time-dependent:    (n, n_t, n_x, n_y, n_channels)
2D, steady:            (n, n_x, n_y, n_channels)
```

`fno.py` converts between the two (`to_canonical`, `_frames_to_channels`).

Pick one convention up front and apply it consistently from data loading
through `predict()`. Mixed conventions inside the model are a frequent
source of silent bugs.

## Hyperparameters (starting points)

| Param | Value | Notes |
|-------|-------|-------|
| `n_modes` | 12 | Per spatial dimension. More modes ⇒ more capacity + slower + more prone to overfit. Typical range 8–16; choose so `n_modes / n_x ≈ 0.01–0.02`. |
| `width` | 64 | Lifting / block channel width. Range 32–128. Increase before increasing modes. |
| `depth` | 4 | Number of FourierBlocks. More than 6 rarely helps. |
| `proj_hidden` | 128 | Hidden width of the two-layer projection MLP. |
| `padding` | 2 | Zero-pad spatial axes by this many cells before FFT to mitigate periodic-FFT artifacts on non-periodic data. Set 0 for genuinely periodic data; 2 is a safe default otherwise. |
| `activation` | `jax.nn.gelu` | Smooth, works better than ReLU for spectral methods. |

## Time-dependent outputs: rollout strategy

For a PDE rollout `u(t_0..t_N) ← u(t_{-k+1}..t_0)`, two options:

### Autoregressive (recommended, what the baseline uses)

Train the FNO to predict **one timestep ahead** from an `initial_step`-frame
window. At inference, scan the predictor forward N times.

```python
# Inputs:  (B, n_x, initial_step) — last initial_step frames stacked as channels
# Output:  (B, n_x, 1)              — next frame
# At inference, slide the window forward and call N times.
```

Training loss: error between the **rollout sequence** and ground truth, not
just the single-step prediction (`fno.py` uses a relative $L_2$ per sample). Backpropagation through the rolled-out
sequence is what gives stability.

Use `jax.lax.scan` with `jax.checkpoint` (rematerialization) over the
rollout steps to bound memory.

Typical starting points:
- `initial_step` — set to whatever input window the case provides (often 10).
- `t_train` — rollout horizon used during training. Long enough that the
  loss reflects stability (≥ 50 steps for stiff problems); too long burns
  memory and wall time.
- `t_eval` — full rollout horizon at evaluation. Almost always > `t_train`.

### One-shot (alternative)

Treat time as a separate channel/axis and predict all N output frames
in a single FNO call. Simpler, but typically less accurate and harder
to scale to long horizons. Use only if `n_t` is small (~20 or fewer).

## Training protocol

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Schedule | Cosine decay with linear warmup (warmup ≈ 5% of steps) |
| Batch size | 20 (scale to GPU memory; larger is usually fine) |
| Epochs | 100–500 depending on dataset size and convergence |
| Loss | MSE on autoregressive rollout (or relative-L2 per sample) |

**Normalization:**
- Compute per-channel mean / std on the training set.
- Standardize inputs and outputs in training. Save the constants with the model
  (`fno.py` keeps them in `config.json` under `stats`).
- `predict()` must de-normalize internally so its output is in the original
  physical space (the evaluator expects original-space outputs).

**Early stopping:** monitor val nRMSE; stop if no improvement for 30 epochs.

**Gradient sanity:** the evaluator runs `jax.grad(sum(predict(model, x)))`
and requires `grad_norm > 0` and finite. A `custom_vjp` that returns zeros
will fail. Do not gate the spectral conv on input values in a way that
detaches gradients (the FFT path is naturally differentiable — don't
break it).

## JAX implementation tips

- Use `jnp.fft.rfft` (real-to-complex) on the spatial axis; the input is real.
  The output has `n_x // 2 + 1` modes; truncate to `n_modes ≤ n_x // 2`.
- Spectral weights are complex. Store as a real-valued tensor with a
  trailing size-2 axis `(in_ch, out_ch, n_modes, 2)` and convert via
  `jax.lax.complex(w[..., 0], w[..., 1])` in the forward pass —
  Optax handles real tensors more cleanly than complex ones.
- The spectral multiplication is an einsum: `"bix,iox->box"` (batch,
  in_ch, mode) × (in_ch, out_ch, mode) → (batch, out_ch, mode).
- Pad the truncated-mode output back to full FFT length with `at[..., :n_modes].set(...)`
  on a zero tensor before `irfft`.
- **JIT** the whole train step; **vmap** is implicit in batched einsums.
- For autoregressive rollout, write the step function as `(params, x_window, grid) → next_frame`,
  scan it with `jax.lax.scan`, and `jax.checkpoint` the body to control memory.
- Set `JAX_ENABLE_X64=False` for FNO training — float32 is fine and ~2× faster.
- For GPU runs, use `cluster-slurm` skill — local CPU is unsuitable for FNO training.

## Common pitfalls

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Loss diverges in first epoch | Inputs not normalized, or spectral weight init too large | Normalize, init spectral weights with `1 / (in_ch * out_ch)` scale |
| Loss plateaus high | Too few Fourier modes for the problem | Increase `n_modes`, then `width` |
| Loss plateaus low, val nRMSE high | Overfitting (typical for FNO with too many modes and small data) | Lower `n_modes`, add weight decay, get more training data |
| Predictions oscillate / ring | Mode truncation aliasing on non-periodic data | Add zero-padding (`padding=2`) before FFT |
| Single-step OK, rollout diverges | Trained on single-step but evaluated on long rollout | Train with autoregressive rollout loss (≥ 50 steps) |
| Sharp shocks smeared | Spectral path can't resolve high-freq features | Use `jifty` Fourier-features lift, or add more modes |
| Gradient check fails (zero norm) | Custom non-differentiable layer or detach | Remove `stop_gradient` / `custom_vjp`; the pure FNO path is differentiable end-to-end |

## When the defaults are wrong

| Problem | Adjust |
|---------|--------|
| 2D / 3D output | Use `rfftn` over spatial axes, modes per axis. Total spectral params scale as `width² × ∏ modes_i`. |
| Multi-channel output (e.g., (ρ, v, p) for CFD) | Set `out_channels = n_channels`. Per-channel normalization. Single FNO is fine for ≤ ~5 channels. |
| Non-periodic boundary | Increase `padding` (4–8). Or change to FNO+ with boundary-aware variants (out of scope). |
| n_x large (e.g., 4096) | Lower `n_modes` proportionally — `n_modes/n_x ≈ 0.01` is typical. |
| Sharp features / shocks | Add `jifty`-style Fourier feature embedding in the lift layer. Or switch to a CNN+ResNet hybrid (out of scope). |
| Few training samples (< 200) | Don't use FNO — fall back to PCA + GP via `surrogate-modeling`. |

## What NOT to use FNO for

- Scalar outputs from scalar inputs (use the `regression` skill).
- Few training samples (< 200) — PCA + GP wins.
- Unstructured meshes — FNO assumes a regular grid.
- Problems where PCA captures ≥ 99% variance with ≤ 20 components — PCA + GP
  is more data-efficient and gives uncertainty.

## Diagnostics — make your model legible to `no_eval`

The pitfalls table above is executable: `scripts/no_eval.py` evaluates your trained
model and runs the FNO doctor (`no_doctor.py`). It never sees your architecture or
loss — it only reads metrics. To unlock the full diagnosis, expose two **optional**
hooks (the formulation stays yours):

| Pitfall (table above) | Doctor finding | Hook that unlocks it |
|---|---|---|
| Loss diverges in first epoch | `loss_divergence` | save `loss_history.json` (per-epoch mean losses) |
| Single-step OK, rollout diverges | `rollout_divergence` | `model.py: single_step_predict(model, X_test, Y_test)` → teacher-forced one-step preds |
| Sharp features smeared | `high_freq_error` | (none — computed from `predict`'s residual spectrum) |
| Loss plateaus high / low + val high | `underfit` / `overfit` | (universal — from `nrmse`) |
| Gradient check fails | `nondifferentiable` | (universal — `no_eval` runs `jax.grad` on `predict`) |

`single_step_predict` should feed the **true** preceding frames at each step (teacher
forcing) and return predictions aligned with `Y_test`; the free-running rollout is just
your `predict`. Without these hooks the doctor still runs — it just reports the
universal checks plus `high_freq_error`. See the SKILL.md "Running the doctor" section.

## Sources

- Z. Li et al., *Fourier Neural Operator for Parametric PDEs*, ICLR 2021.
