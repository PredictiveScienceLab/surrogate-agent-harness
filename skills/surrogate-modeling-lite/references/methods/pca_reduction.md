# PCA/POD Reduction for Curve and Field Outputs

This method composes two skills:
1. **`dimensionality-reduction`** skill — reduces curves/fields to scalar coefficients via PCA
2. **`surrogate-modeling`** skill (this skill) — builds a surrogate on the coefficients

## Architecture: one GP per physical field

When the data has multiple physical fields (velocity, pressure, displacement),
**build a separate PCA + GP surrogate for each field**:

```
Field 1 (velocity):    PCA → Z_vel (rank_vel)     → GP_vel(X) → Z_vel_pred
Field 2 (pressure):    PCA → Z_pres (rank_pres)   → GP_pres(X) → Z_pres_pred
Field 3 (displacement): PCA → Z_disp (rank_disp)  → GP_disp(X) → Z_disp_pred
```

Each field gets its own PCA rank (some fields need more modes than others)
and its own GP with its own ARD lengthscales. This is better than a single
PCA on all fields concatenated because:

- Each field's PCA rank is tuned independently (pressure may need rank 20,
  displacement only rank 5)
- Each GP learns which input parameters matter for that specific field
  (ARD lengthscales may differ between velocity and displacement)
- Debugging is easier — you see which field the surrogate struggles with

## The GP must use ARD

**Always use Gaussian Process regression with Automatic Relevance Determination
(ARD) — one lengthscale per input dimension.** This is critical because:

- ARD discovers which inputs matter. With 10 input parameters, the GP may
  find that only 3-4 actually influence a given PCA coefficient. The others
  get large lengthscales (irrelevant) automatically.
- Without ARD (isotropic kernel), the GP treats all inputs equally and
  wastes capacity fitting noise in irrelevant dimensions.
- The learned lengthscales are interpretable: short = important, long = irrelevant.

Use **Matérn 5/2 kernel with ARD** as the default. See the `regression` skill for GP fitting.

For multiple PCA coefficients of the same field, use a **multi-output GP
with shared ARD lengthscales** if possible. This learns one set of
lengthscales across all coefficients of that field — more data-efficient
than fitting separate GPs. If not possible, fit independent GPs per
coefficient but still use ARD in each.

## Workflow

### Step 1: Run PCA per field (dimensionality-reduction skill)

The surrogate-modeling workspace already has a nested per-split layout
(`data_train/X.npy`, `Y_<field>.npy`, `meta.json`, repeated for `data_val/`
and `data_test/`). DR's `from_surrogate` directive consumes that layout
directly — no concat/index-file plumbing required. Point DR at the
workspace root and select which output to reduce:

```python
# In a fresh reduction/ dir, set up data_def.py with one DataSpec per field:
from prepare import DataSpec

# Run separate PCA per physical field
data_spec = DataSpec(
    name="velocity",
    from_surrogate="../sm_run",
    output="velocity",            # which Y_<name>.npy to reduce
    feature_shape=(4368,),
)
```

Then for each field:

```bash
python run.py --data data_def pca --variance 0.99 --output-dir pca_velocity
python run.py --data data_def pca --variance 0.99 --output-dir pca_pressure
python run.py --data data_def pca --variance 0.99 --output-dir pca_displacement
```

**Always run separate PCA per field** (see "Architecture" above).
Each field gets its own rank and its own downstream GP. DR honors the
upstream train/val/test partition automatically and mirrors the upstream
`X.npy` into each per-split dir of the DR run, so the chain composes:
`surrogate-modeling → dimensionality-reduction → regression`.

**Remote data (cluster):** When the data is too large to transfer, PCA
runs on the cluster. Download only the small files — the DR run dir
itself is the regression skill's input:
```
Download from cluster:
  pca_velocity/pca/                          ← basis, mean, singular values
  pca_velocity/data_train/X.npy              ← inputs (mirrored from upstream)
  pca_velocity/data_train/Y_velocity.npy     ← (n_train, rank) latents
  pca_velocity/data_train/meta.json
  pca_velocity/data_val/...                  ← same layout
  pca_velocity/data_test/...                 ← when test split present
  pca_velocity/dr_manifest.json              ← typed manifest
  pca_velocity/decode.py                     ← `from decode import decode; Y = decode(Z)`
  pca_velocity/report.json                   ← reconstruction metrics

Stays on cluster:
  The raw Y data (TBs)
```

### Step 2: Build GP surrogates on PCA coefficients

For each field, use the **regression** skill to fit a GP on the PCA
latents. The regression skill consumes the DR run dir through the same
`from_surrogate` directive — no manual loading required:

```python
# regression/data_def.py
data = {
    "from_surrogate": "../pca_velocity",   # the DR run dir
    "output": "velocity",                   # name preserved through the chain
}
```

Regression then resolves `X_train`/`Y_train` (and val/test) from the
nested layout. See the regression skill for fitting details.

In `model.py`, implement a GP with ARD (Matern 5/2, one lengthscale per input):

```pseudocode
# model.py — use GPJax or implement GP with ARD
import gpjax as gpx
import jax.numpy as jnp

d_in = <number of input parameters>

kernel = gpx.kernels.Matern52(
    active_dims=list(range(d_in)),
    lengthscale=jnp.ones(d_in),  # ARD: one per input
)
```

The PCA latents (shape `(n_split, rank)`) are stored as
`Y_<field>.npy` in each `data_<split>/` dir of the DR run. The
regression skill loads them automatically via `from_surrogate`; the
multi-output GP fits all `rank` coefficients with shared ARD lengthscales.

### Step 3: Fit model with the regression skill

Use the `regression` skill to fit a model to the PCA coefficients. Each field's GP is independent.

### Step 4: Predict and decode

Each PCA run ships a companion `decode.py` next to its `dr_manifest.json`,
so decoding a field is two lines:

```pseudocode
# In each PCA run directory:
from decode import decode

# Predict PCA coefficients per field via the regression skill
Z_vel_pred = predict_vel(X_new)
Z_pres_pred = predict_pres(X_new)
Z_disp_pred = predict_disp(X_new)

# Decode each field — JAX-differentiable
Y_vel = decode(Z_vel_pred)     # using pca_velocity/decode.py
Y_pres = decode(Z_pres_pred)   # using pca_pressure/decode.py
Y_disp = decode(Z_disp_pred)   # using pca_displacement/decode.py
```

If you prefer to load the basis manually, the lower-level
`pca.load_pca` / `pca.decode_pca` are still exported. The companion
`decode.py` is just a thin wrapper that pre-loads the basis from the
run directory.

## Spatiotemporal fields — CRITICAL for time-dependent simulations

When simulation outputs are time-varying fields (e.g., velocity,
pressure, or displacement at many timesteps), **the PCA input must be the
full spatiotemporal snapshot per run, not individual timesteps.**

### How to prepare data

**Assumption:** All runs for a given field share a common mesh/node ordering
and a common time grid (same `n_timesteps`). If not, align or resample first.

For each run and each physical field, flatten the entire time history into
one vector:

```python
import numpy as np

# n_runs=120, n_timesteps=1168, n_nodes=1456
Y = np.zeros((n_runs, n_timesteps * n_nodes))
for i in range(n_runs):
    field_data = load_field(run=i)            # shape (n_timesteps, n_nodes)
    Y[i] = field_data.flatten()               # flatten full time history
```

PCA matrix shape: `(n_runs, n_t * n_nodes)`.
PCA scores shape: `(n_runs, rank)` — one coefficient vector per run.

### The surrogate regression input is design parameters ONLY

After spatiotemporal PCA, the regression maps:
```
X (n_runs, d_params) -> Z (n_runs, rank)
```

**Time is NOT an input variable.** The time dynamics are captured in the PCA
basis vectors themselves. Each basis vector, reshaped to `(n_t, n_nodes)`,
is a spatiotemporal mode.

This means:
- GP input dimension is just `d_params` (e.g., 10), not `d_params + 1`
- Only `n_runs` training rows (e.g., 120), not `n_runs * n_timesteps` (e.g., 140K)
- GP with ARD is tractable on 120 x 10 — not viable for the standard full-GP
  workflow on 140K x 11 (O(n^3))

### Wrong approach (do NOT do this)

```python
# WRONG: treating each timestep as a separate sample
X_regression = []
Z_regression = []
for run in runs:
    for t in timesteps:
        X_regression.append([*design_params[run], t])  # params + time as input
        Z_regression.append(pca_encode(field_at_t))    # per-timestep PCA
# Result: 140K rows, 11D input — not viable for standard full-GP workflow
```

### Reconstruction at specific timesteps

Decode the full spatiotemporal vector, then reshape:
```python
Y_full = Z_pred @ V + mean                       # (n_new, n_t * n_nodes)
Y_field = Y_full.reshape(-1, n_t, n_nodes)       # [run, timestep, node]
# Access specific timestep: Y_field[run_idx, timestep_idx, :]
```

## Key points

- **One GP per field, not one GP for all PCA coefficients concatenated.**
  Each field has different physics, different rank, different relevant inputs.

- **Always ARD.** The GP must have one lengthscale per input dimension.
  Without ARD, the surrogate cannot discover which inputs matter.

- **PCA reconstruction NRMSE is the floor.** Check `report.json` before
  building the surrogate. If the floor is above your target, increase
  PCA rank or add more simulation data.

- **Use the surrogate's train/val split for PCA.** The `from_surrogate`
  directive honors the upstream split automatically. Test data is held
  out from the PCA fit and rank selection.

- **Run separate PCA per physical field.** Do not pass multiple distinct
  physical fields (velocity, pressure, displacement) into a single PCA run.
  The `--n-fields` flag in `pca.py` is for normalizing contiguous
  components/sub-blocks within a single PCA input (e.g., u, v, w components
  of velocity), not for combining separate physical fields. See the
  dimensionality-reduction skill's SKILL.md.

- **For time-dependent fields, use spatiotemporal PCA.** Flatten the full
  time history per run into one vector. The surrogate input is design
  parameters only — no time variable. See the dimensionality-reduction
  skill for the full rationale and data preparation details.


## Neural eigenfunctions for fast field evaluation

When the output is a large field (millions of DOFs), the standard
PCA decode (`Y = Z @ V + mean`) requires storing and multiplying
by the V matrix (rank × p), which may be too large for memory and
too slow for real-time evaluation.

**Solution:** Represent each PCA eigenfunction as a small neural network
`φ_k(x,y,z,t)` using `jifty` (pre-installed). At inference:

```python
from jifty import MLPRWF, FourierFeaturesLayer

# Decode at arbitrary spatial/temporal points:
# y(x,t) = mean_nn(x,t) + Σ z_k * φ_k_nn(x,t)
```

This gives:
- **Fast evaluation**: small networks, no huge matrix multiply
- **Resolution-independent**: evaluate at any (x,t), not just the original mesh
- **Memory-efficient**: r small networks instead of rank × p matrix
- **JAX-differentiable**: gradients flow through the neural eigenfunctions

Use `FourierFeaturesLayer` or `MLPRWF` from `jifty` to overcome spectral
bias when fitting the eigenfunctions. See `references/methods/pca_reduction.md`
and the dimensionality-reduction skill's PCA reference for details.