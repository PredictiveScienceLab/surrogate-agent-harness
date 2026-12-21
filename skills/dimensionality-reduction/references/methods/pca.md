# PCA / POD (Principal Component Analysis)

The default method. Use this first.

## Concept

Stack all training samples into a matrix Y (n × p), center it, compute SVD:
```
Y_centered = Y - mean(Y, axis=0)
U, S, Vt = svd(Y_centered, full_matrices=False)
```

Keep the first r rows of Vt as the basis. Encode: Z = Y_centered @ Vt[:r].T.
Decode: Y_reconstructed = Z @ Vt[:r] + mean.

## Implementation in JAX

```python
import jax.numpy as jnp
import numpy as np

class PCAReducer:
    def __init__(self, rank):
        self.rank = rank
        self.mean = None
        self.basis = None  # (rank, p)

    def fit(self, Y_train):
        Y_flat = Y_train.reshape(Y_train.shape[0], -1)
        self.mean = np.mean(Y_flat, axis=0)
        Y_centered = Y_flat - self.mean
        _, S, Vt = np.linalg.svd(Y_centered, full_matrices=False)
        self.basis = jnp.array(Vt[:self.rank])
        self.mean_jax = jnp.array(self.mean)
        self.singular_values = S
        return self

    def encode(self, Y):
        Y_flat = jnp.array(Y.reshape(Y.shape[0], -1))
        return (Y_flat - self.mean_jax) @ self.basis.T

    def decode(self, Z):
        return Z @ self.basis + self.mean_jax
```

Both encode and decode are differentiable through JAX.

## Choosing rank

Use `prepare.py`'s `rank_for_variance(S, target)`:
- 95% variance is a reasonable starting point.
- 99% for high-accuracy targets.
- The `run.py pca --variance ...` path uses this directly.
- The `pca.py` CLI instead scans ranks against a validation NRMSE target and reports cumulative variance for each rank.

## Principles

- **Center the data** before SVD. Always subtract the training mean.
- **Fit only on training data.** Never include val/test.
- **Save the basis, mean, and singular values** — needed for reconstruction and auditing.
- **Check the reconstruction NRMSE** — this is the accuracy limit of the reduced representation.

## Large fields (p >> n)

When output fields are very large (e.g., 3D velocity/pressure on a fine mesh,
p = millions), `pca.py` automatically uses the **method of snapshots**: it
computes the n × n Gram matrix (tiny when n = 100–500 simulations) instead
of the p × p covariance. This gives exact results. The current implementation loads data into memory via np.load().

**Memory considerations for very large p (conceptual — not yet implemented in `pca.py`):**

The PCA basis V has shape (rank × p). For rank=20 and p=70 million, that's ~11 GB.
Strategies for future large-field support:

- **Encode is cheap** with method of snapshots: only U (n × n) and S are needed.
- **Decode needs V.** Memory-mapped files (`np.memmap`) could enable streaming.
- If only encoding is needed (to produce Z_train), V can be skipped entirely.

Note: the current `pca.py` loads all data into memory via `np.load()`.

## Advanced: Neural eigenfunctions (unsupported/experimental)

When V (rank × p) is too large to hold in memory or to use in JAX, the
discrete basis vectors can be replaced by neural network approximations.

**Key idea:** Each row V_k of the basis matrix is a function φ_k(x,t)
sampled on the simulation mesh. If the mesh points have known spatial
coordinates (x,y,z) and time values (t), we can fit a small MLP to
approximate φ_k as a continuous function:

```
φ_k_nn: (x, y, z, t) → scalar       # learned approximation of basis vector k
mean_nn: (x, y, z, t) → scalar       # learned approximation of the mean field
```

**Workflow:**

1. Run method of snapshots → get U, S (tiny), and discrete V (huge, on disk).
2. For each basis vector k = 1..rank:
   - Training data: mesh coordinates as inputs, V_k values as targets.
   - Fit a small MLP (e.g., 3×64, silu activation) in JAX.
   - This is a simple regression — fast, embarrassingly parallel across k.
3. Fit the mean field the same way.
4. Discard the discrete V. The neural networks are the basis.

**Decode with neural basis:**

```python
def decode_neural(z, x_coords, t, phi_networks, mean_network):
    """z: (rank,) coefficients. x_coords: (n_points, 3). t: scalar or (n_points,).
    Returns: (n_points,) field values."""
    inputs = jnp.column_stack([x_coords, jnp.full((x_coords.shape[0], 1), t)])
    y = mean_network(inputs)
    for k in range(len(phi_networks)):
        y = y + z[k] * phi_networks[k](inputs)
    return y
```

**Benefits:**

- **Memory**: r small networks instead of a rank × p matrix.
- **JAX-differentiable**: gradients flow through the neural basis functions.
- **Resolution-independent**: evaluate at any (x,t), not just original mesh points.
  The surrogate can predict on a finer or coarser mesh than the training data.
- **Continuous**: the basis functions are smooth, which regularizes the reconstruction.

**Overcoming spectral bias with jifty:**

Standard MLPs suffer from spectral bias — they learn low-frequency components
first and struggle with high-frequency details. Physical fields often have sharp
gradients (boundary layers, shocks, interfaces) that standard networks miss.

If the `jifty` library is available in your environment, use it to build networks that
learn high-frequency patterns. It provides:

- **FourierFeaturesLayer**: Random Fourier feature mapping (Tancik et al. 2020).
  Maps inputs through sin/cos of random projections to inject high-frequency content.
- **MLPRWF**: MLP with Random Weight Factorization (Wang et al. 2023).
  Factorizes weights as g·v to improve training dynamics.
- **MLPModified**: Enhanced MLP with U/V input mixing for complex PDE solutions.

Example — fitting a neural basis function with Fourier features + RWF:

```python
import jax
from jifty import FourierFeaturesLayer, MLPRWF, MLPModified

key = jax.random.PRNGKey(0)
k1, k2 = jax.random.split(key)

# Option 1: Fourier features → standard MLP
fourier = FourierFeaturesLayer(in_size=4, num_fourier_features=64, key=k1, scale=5.0)
# fourier maps (x,y,z,t) → 128-dim feature vector
# Follow with a small MLP on the features

# Option 2: MLPRWF (RWF throughout)
phi_k = MLPRWF(in_size=4, out_size=1, width_size=64, depth=4, key=k2)

# Option 3: MLPModified (U/V mixing + optional RWF)
phi_k = MLPModified(in_size=4, out_size=1, width_size=64, depth=4, key=k2)
```

All are Equinox modules — JAX-differentiable and composable.

**Limitations:**

- Fitting the networks adds a step (but each is a small, fast regression).
- Approximation error: the neural φ_k are not exact — there's a fitting error
  on top of the PCA truncation error. Use enough capacity to make this negligible.
- The encode operation still uses U and S (exact, tiny) — no neural approximation needed.

This approach connects PCA/POD with neural implicit representations (NeRF-style).
It is particularly relevant for spatiotemporal fields from CFD simulations
where the mesh has millions of points but the variation across runs is low-rank.

## Spatiotemporal PCA — recommended for time-dependent fields

When each simulation run produces a time-varying spatial field (e.g., CFD
with velocity/pressure at many timesteps on a mesh), PCA should operate on
the **full spatiotemporal snapshot per run**.

### The key idea

**Assumption:** All runs for a given field share a common mesh/node ordering
and a common time grid (same `n_timesteps`). If not, align or resample first.

For each run i and each physical field, flatten the entire time history into
a single vector:

```
snapshot_i = [field(t_0), field(t_1), ..., field(t_T)]
           = shape (n_t * n_nodes,)
```

The PCA data matrix Y has shape `(n_runs, n_t * n_nodes)`. Each row is one
run's complete spatiotemporal evolution.

```python
import numpy as np

# n_runs=120, n_timesteps=1168, n_nodes=1456
Y = np.zeros((n_runs, n_timesteps * n_nodes))
for i in range(n_runs):
    # field_data[i] has shape (n_timesteps, n_nodes)
    Y[i] = field_data[i].flatten()

# Standard PCA
Y_centered = Y - Y.mean(axis=0)
U, S, Vt = np.linalg.svd(Y_centered, full_matrices=False)
Z = U[:, :rank] * S[:rank]  # PCA scores, shape (n_runs, rank)
```

### Why this is correct

Each PCA basis vector (row of Vt) has shape `(n_t * n_nodes,)` and can be
reshaped to `(n_t, n_nodes)`. It represents a **spatiotemporal mode** — a
coupled pattern of spatial and temporal variation. This:

- **Captures temporal correlations** between timesteps, yielding better
  compression than timestep-by-timestep PCA
- Produces PCA scores Z with shape `(n_runs, rank)` — one coefficient
  vector per run, not per timestep
- Lets the downstream surrogate map `design_params -> Z` without needing
  time as an input variable

### Concrete example: CFD velocity field

- 120 simulation runs, each with 1168 timesteps, 1456 spatial nodes
- Per-run vector length: 1168 * 1456 = 1,700,608
- PCA matrix: (120, 1_700_608)
- Method of snapshots computes 120 x 120 Gram matrix (trivial)
- Typical rank needed: 10-30 modes capture > 95% variance
- Surrogate input: 10 design parameters -> 10-30 PCA coefficients (tractable for standard GP)

### Wrong approach: timestep-level PCA

```python
# WRONG: treating each timestep as a separate PCA sample
pca_input = []
for run in runs:
    for t in timesteps:
        pca_input.append(field_at_run_t)
# Result: 120 * 1168 = 140,160 samples of shape (1456,)
# This loses run identity, ignores temporal correlation, and creates
# too many rows for the standard full-GP workflow (O(n^3) is not viable at n=140K).
# The surrogate must then learn z(params, t) — a much harder problem.
```

### Reconstruction at specific timesteps

After decoding the full spatiotemporal vector, reshape to access individual
timesteps:

```python
Y_full = Z_pred @ Vt[:rank] + mean       # (n_new, n_t * n_nodes)
Y_field = Y_full.reshape(-1, n_t, n_nodes)  # [run, timestep, node]
# Y_field[0, 500, :] gives run 0 at timestep 500
```

## Common Pitfalls

- Including test data in SVD (data leakage).
- Using too few components (high reconstruction floor).
- Not saving PCA artifacts (breaks reproducibility).
- **Treating each timestep as a separate PCA sample** for time-dependent data
  (loses temporal structure, creates too many rows for GP, forces time into
  the regression input).
