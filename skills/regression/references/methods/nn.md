# Neural Network (drop-in MLP fallback)

The MLP is the fallback when GP-ARD doesn't scale — **not the first choice**.
On smooth, low-d, small-n problems the GP baseline will usually match or beat
a vanilla MLP and gives you interpretable lengthscales for free. Reach for the
MLP when **d > 20** or when **n_train is large enough that exact GP's O(n³)
cost is prohibitive**.

## Swap it in

The scripts ship working. No code-writing required:

```bash
cp skills/regression/scripts/model_nn.py regression/model.py
cp skills/regression/scripts/train_nn.py regression/train.py
```

`run.py` and `data_def.py` are unchanged. The contracts (`create_model`,
`predict`, `save_model`, `load_model`, `fit`) are the same as the GP path,
so the runner picks up the swap transparently.

## What ships

- **Architecture**: Equinox `MLP`, smooth activation (`silu`).
- **Optimizer**: Adam with cosine-decay learning rate.
- **Loss**: MSE on standardized outputs.
- **Normalization**: inputs scaled to [0, 1], outputs standardized — same
  scheme as the GP baseline, computed from the training split only.
- **Early stopping**: on validation loss with configurable patience.
- **JAX-differentiable** `predict()`; gradients are checked and reported
  by `run.py`.
- **Multi-output is native**: one MLP head with `out_size=d_out`. No
  independent-model loop (unlike the GP path).
- **Optional Fourier features** for sharp / oscillatory targets — a
  Gaussian random projection followed by `[cos, sin]`, fed to the MLP.

## Config knobs

Pass via `--config some_config.json` to `run.py`. All keys are optional.

| Key            | Default | Notes |
|----------------|---------|-------|
| `width`        | 128     | Hidden layer width |
| `depth`        | 3       | Number of hidden layers |
| `lr`           | 1e-3    | Initial learning rate (cosine-decayed to 0 over `max_epochs`) |
| `max_epochs`   | 2000    | Hard cap |
| `patience`     | 100     | Early-stop after this many epochs of no val improvement |
| `batch_size`   | 256     | Clipped to `n_train` for very small datasets |
| `seed`         | 42      | Shuffling + init |
| `fourier`      | false   | Enable Random Fourier Features prefix |
| `n_freqs`      | 64      | Number of Fourier frequencies (output is `2 * n_freqs`) |
| `fourier_scale`| 1.0     | Bandwidth of the Gaussian projection; larger = higher-frequency basis |

Start with the defaults. If val loss plateaus high, try wider/deeper before
chasing the lr or batch size.

## Multi-output

Just set `d_out > 1` in your data (`Y` of shape `(n, d_out)`); the MLP head
adjusts automatically. NRMSE and R² are still reported per output by `run.py`
and overall metrics are the mean across outputs. This is a perk over the GP
path, which trains independent GPs per output.

## Fourier features

If the target has sharp features or high-frequency structure (the classic NN
spectral-bias failure mode), turn them on:

```json
{"fourier": true, "n_freqs": 64, "fourier_scale": 4.0}
```

The MLP then sees `2 * n_freqs` random-Fourier features instead of raw inputs.
Tune `fourier_scale` to match the characteristic frequency of the target —
small scale ≈ smooth basis, large scale ≈ rapidly varying basis. If
unsure, sweep `fourier_scale ∈ {1, 2, 4, 8}` on a validation split.

## Spot-checking the choice

After training, look at `train_info` in `model_info.json`:

- `epochs_ran` near `max_epochs` and val loss still falling → raise
  `max_epochs` or `patience`.
- `best_epoch == 0` → lr is too high, or the model overfit immediately
  (try smaller width/depth or more data).
- `val_nrmse` worse than the GP baseline on the same data → you are
  almost certainly in GP territory. Switch back.

## Rules

- **Normalize inputs to [0, 1] and standardize outputs** — `train_nn.py`
  does this for you; do not re-normalize upstream.
- **Use smooth activations** (silu, tanh) — not ReLU. The shipped MLP
  uses silu.
- Seed everything.
