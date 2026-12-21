# Neural Operator Surrogates (FNO and variants)

> **Note:** This is background/conceptual reference only. The current `run.py` supports only `scalar_continuous` inputs. Functional-input workflows require externally prepared data.

Detailed implementation guide for neural operator surrogates. Read this when outputs are high-dimensional fields and PCA reduction is insufficient.

## When to Use

- Output is a spatial field (2D or 3D) with high-dimensional variation.
- PCA requires too many components (field variation is not low-rank).
- The problem has multi-scale structure that PCA misses.
- You have enough training data (hundreds to thousands of samples).

## Concept: Fourier Neural Operator (FNO)

FNO learns a mapping between function spaces by operating in Fourier space. Each layer:
1. Takes the FFT of the input.
2. Multiplies by learned weights in Fourier space (keeping only the low-frequency modes).
3. Takes the inverse FFT.
4. Adds a local linear transform (like a 1×1 convolution).
5. Applies a nonlinear activation.

This captures global correlations efficiently through the Fourier modes while the local path handles fine details.

## Principles

1. **FNO is resolution-independent** — trained on one grid, can be evaluated on another (within limits). This is a key advantage over PCA+GP/NN.
2. **The number of Fourier modes kept is a hyperparameter.** Start with modes=12–16 for each spatial dimension. More modes = more expressiveness but slower and more memory.
3. **FNO works best for problems on regular grids.** For unstructured meshes, consider graph neural operators or interpolate to a regular grid.
4. **Stack 4–6 Fourier layers.** More than 6 rarely helps and increases training cost.
5. **Use a lifting layer** at the input (project input features to a higher channel dimension) and a **projection layer** at the output.

## Architecture

```
Input grid function: (batch, nx, ny, d_in)
  → Lifting: Linear(d_in, width)           → (batch, nx, ny, width)
  → FourierLayer × 4–6                     → (batch, nx, ny, width)
  → Projection: Linear(width, d_out)       → (batch, nx, ny, d_out)
```

Each FourierLayer:
```
x → FFT → truncate to k modes → learned spectral weights → iFFT → add Linear(x) → activation
```

## Packages

### JAX: custom implementation or jax-cfd patterns

No single dominant JAX FNO library. Implement from the reference architecture:

```python
import jax
import jax.numpy as jnp
import equinox as eqx

class SpectralConv2d(eqx.Module):
    weights: jnp.ndarray  # (in_channels, out_channels, modes1, modes2, 2) for complex

    def __init__(self, in_ch, out_ch, modes1, modes2, *, key):
        scale = 1 / (in_ch * out_ch)
        self.weights = scale * jax.random.normal(key, (in_ch, out_ch, modes1, modes2, 2))

    def __call__(self, x):
        # x: (in_ch, nx, ny)
        x_ft = jnp.fft.rfft2(x)
        # Multiply relevant modes by learned weights
        # ... (truncate, multiply, pad, ifft)
        pass  # see reference implementations
```

### PyTorch: neuraloperator package

> **Background only — not compliant with this skill's JAX-only rule.**

```python
from neuralop.models import FNO

model = FNO(
    n_modes=(16, 16),
    hidden_channels=64,
    in_channels=d_in,
    out_channels=d_out,
    n_layers=4,
)
```

The `neuraloperator` package (https://github.com/neuraloperator/neuraloperator) is the reference PyTorch implementation from the original FNO authors.

## Training Protocol

1. **Data format**: pairs of (input_field, output_field) on a regular grid.
2. **If inputs are scalar parameters** (not fields): broadcast the parameters to every grid point as constant channels, or use a parameter-conditioned architecture.
3. **Loss**: MSE or relative L2 loss on the output field.
4. **Optimizer**: Adam, lr=1e-3 with cosine decay.
5. **Batch size**: 8–32 depending on field resolution and GPU memory.
6. **Epochs**: 500–1000 with early stopping.

## When NOT to Use FNO

- **Few training samples** (< 100): FNO needs substantial data. Use PCA+GP instead.
- **Scalar outputs**: massive overkill. Use GP or NN.
- **Irregular/unstructured meshes**: FNO assumes regular grids. Use graph neural operators or interpolate.
- **Low-rank outputs**: if PCA captures 95% variance with r < 20, PCA+GP/NN is simpler and more data-efficient.

## Common Pitfalls

- **Too many Fourier modes.** Overfitting and slow training. Start with 12–16 per dimension.
- **Not enough data.** FNO is a neural network — it needs data. 100+ samples minimum, 500+ preferred.
- **Applying FNO to scalar-input problems.** Use a simpler method. FNO shines when both input and output are fields.
- **Ignoring the local path.** The 1×1 convolution (linear transform) in each layer is essential. It handles features the Fourier path misses.
