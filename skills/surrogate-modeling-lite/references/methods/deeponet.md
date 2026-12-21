# DeepONet Surrogates

> **Note:** This is background/conceptual reference only. The current `run.py` supports only `scalar_continuous` inputs. Functional-input workflows require externally prepared data.

Detailed implementation guide for DeepONet-based surrogates. Read this when inputs are functional or when the output is a function that can't be adequately reduced by PCA.

## When to Use

- **Functional inputs**: the input is itself a function (e.g., a time-varying forcing profile, a spatially-varying boundary condition). DeepONet's branch net encodes the functional input.
- **Complex curve/field outputs**: when PCA requires too many components (the output variation is not low-rank) or the mapping from parameters to PCA coefficients is hard to learn.
- **Operator learning**: you're learning a mapping from one function space to another.

## Concept

DeepONet learns an operator G: u → G(u)(y), where:
- u is the input function (encoded at sensor locations).
- y is the coordinate where you evaluate the output.
- G(u)(y) is the output value at coordinate y.

Architecture:
```
Branch net: u(x₁), u(x₂), ..., u(x_m) → [b₁, b₂, ..., b_p]
Trunk net:  y → [t₁, t₂, ..., t_p]
Output:     G(u)(y) = Σ bᵢ tᵢ + bias
```

For **parametric** (non-functional) inputs, the branch net takes scalar parameters instead of function evaluations. This makes DeepONet a flexible architecture even when inputs aren't functions.

## Principles

1. **The branch net encodes the input; the trunk net encodes the output coordinate.** Keep this separation clean — don't mix them.
2. **Sensor locations for the branch net must be fixed across all training samples.** If your input functions are sampled on different grids, interpolate to a common grid first.
3. **The trunk net should be smooth.** Use `tanh` or `silu` activations. The trunk effectively learns a basis for the output space.
4. **Start with moderate width (128) and depth (4 layers) for both nets.** DeepONet is more sensitive to training protocol than architecture size.
5. **Train on random (input, coordinate, value) triples**, not on full output grids per sample. This enables efficient batching and generalizes better.
6. **Normalize inputs and outputs** as with any NN surrogate.

## Architecture

### Unstacked DeepONet (default)

```
Branch: MLP(d_input, width, depth) → (p,)
Trunk:  MLP(d_coord, width, depth) → (p,)
Output: dot(branch_out, trunk_out) + bias
```

where p is the latent dimension (number of basis functions). Start with p=64–128.

### Modified DeepONet for Parametric Inputs

When inputs are scalar parameters (not functions), the branch net simplifies:

```
Branch: MLP(n_params, width, depth) → (p,)
Trunk:  MLP(d_coord, width, depth) → (p,)
```

This is equivalent to learning a parameter-dependent basis expansion.

## Packages

### JAX: custom implementation (recommended for control)

```python
import equinox as eqx
import jax
import jax.numpy as jnp

class DeepONet(eqx.Module):
    branch: eqx.nn.MLP
    trunk: eqx.nn.MLP
    bias: jnp.ndarray

    def __init__(self, d_input, d_coord, p=64, width=128, depth=4, *, key):
        k1, k2 = jax.random.split(key)
        self.branch = eqx.nn.MLP(d_input, p, width, depth, activation=jax.nn.silu, key=k1)
        self.trunk = eqx.nn.MLP(d_coord, p, width, depth, activation=jax.nn.tanh, key=k2)
        self.bias = jnp.zeros(())

    def __call__(self, u, y):
        """u: input params/function values, y: output coordinate(s)."""
        b = self.branch(u)    # (p,)
        t = self.trunk(y)     # (p,)
        return jnp.dot(b, t) + self.bias
```

### PyTorch: DeepXDE

> **Background only — not compliant with this skill's JAX-only rule.**

```python
import deepxde as dde
```

DeepXDE provides pre-built DeepONet architectures. Convenient but less control.

## Training Protocol

1. **Data format**: triples (u_i, y_j, G(u_i)(y_j)) where i indexes samples and j indexes output coordinates.
2. **Batch construction**: for each training step, sample a mini-batch of (sample, coordinate) pairs. Don't use all coordinates for all samples in every batch.
3. **Loss**: MSE on the triples.
4. **Optimizer**: Adam, lr=1e-3, with cosine decay or ReduceLROnPlateau.
5. **Training schedule**: train for 10k–100k steps depending on data size.
6. **Latent dimension p**: start with 64. If accuracy is insufficient, increase to 128 or 256.

## Spectral Bias

The trunk net learns basis functions for the output space. If outputs have
sharp spatial/temporal features, use `jifty` (`packages/jifty/`) for the trunk:
FourierFeaturesLayer as the first layer, or MLPRWF/MLPModified throughout.

## Common Pitfalls

- **Inconsistent sensor locations.** Branch net expects fixed-size, fixed-location inputs. Interpolate if needed.
- **Training on full grids only.** Random coordinate sampling during training is more efficient and generalizes better.
- **Too small latent dimension.** If p is too small, the trunk can't represent the output variation. Increase p before adding layers.
- **Ignoring the bias term.** The bias captures the mean output level. Without it, the dot product must do extra work.
- **Not normalizing output coordinates.** If y ranges over [0, 86400] (seconds), normalize to [0, 1] for the trunk net.
