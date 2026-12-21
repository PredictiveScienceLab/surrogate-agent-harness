---
schema_version: 1
kind: skill
id: dimensionality-reduction
name: dimensionality-reduction
description: Reduce high-dimensional outputs (curves, fields, multi-field) to a compact representation with PCA (deterministic) or a VAE, and report a reconstruction floor. Use when the thing you must predict is a curve or spatial field rather than a scalar, BEFORE fitting a regressor. JAX-native.
summary: Reduce high-dimensional data to low-dimensional representations.
role: leaf
---

# Dimensionality Reduction

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

Reduce high-dimensional data to a compact, approximately invertible, JAX-differentiable representation.

## Two Paths

### Path 1: PCA (deterministic — no agent involvement)

PCA has one correct implementation. It is fully scripted:

```bash
mkdir -p reduction
cp $SKILLS_DIR/dimensionality-reduction/scripts/{_dr_internals,prepare,run,pca}.py reduction/
```

Create `reduction/data_def.py`, then:

```bash
cd reduction
python run.py --data data_def pca                    # 95% variance (default)
python run.py --data data_def pca --variance 0.99    # 99% variance
```

One call, done. Reports reconstruction NRMSE on held-out test data.
If NRMSE is high, first increase rank / variance target. If error plateaus even at high rank, collect more data or try a VAE.

### Consuming a surrogate-modeling workspace (`from_surrogate`)

When the data already lives in a `surrogate-modeling` workspace
(`data_train/`, `data_val/`, `data_test/`, each with `X.npy`,
`Y_<name>.npy`, `meta.json`), point `DataSpec` at the root and pick which
output to reduce. The known train/val/test partition is honored
automatically, and the DR run mirrors the upstream `X.npy` files into its
own per-split dirs so a downstream skill can consume the DR run via the
same `from_surrogate` directive:

```python
data_spec = DataSpec(
    name="velocity_field",
    from_surrogate="../sm_run",
    output="velocity",        # which Y_<name>.npy to reduce
                              # (optional if there's only one output)
    feature_shape=(64, 64, 3),
)
```

### Honoring an externally-managed split (raw-Y mode)

When loading from a flat `Y.npy` and you already have your own
train/val/test indices, pass them so the DR run honors the split:

```python
data_spec = DataSpec(
    name="curves",
    data_path="Y.npy",
    feature_shape=(200,),
    train_indices_path="train_indices.npy",
    val_indices_path="val_indices.npy",
    test_indices_path="test_indices.npy",   # optional
)
```

Or via CLI overrides:

```bash
python run.py --data data_def pca \
    --train-indices train_indices.npy \
    --val-indices val_indices.npy \
    --test-indices test_indices.npy
```

When test indices are given, `data_test/` is written and a `test_nrmse`
field appears in `dr_manifest.json`.

### Path 1b: Streaming PCA (massive fields that don't fit in memory)

When individual samples are too large for RAM (e.g., 1.4M nodes x 1162
timesteps per run), use the streaming variant. It computes an n x n Gram
matrix by loading one sample at a time — memory is O(block_size * p + n^2),
not O(n * p).

```bash
mkdir -p reduction
cp $SKILLS_DIR/dimensionality-reduction/scripts/{_dr_internals,prepare,pca,pca_streaming}.py reduction/
```

Create a loader config JSON (see `scripts/examples/fsi_loader_config.json`), then:

```bash
cd reduction
python pca_streaming.py --loader-config loader_config.json --target-nrmse 0.001 --output-dir pca_run
```

Supports HDF5 fields, .npy directories, holdout encoding via cross-Gram
(no separate pass), SLURM chunking for cluster execution, and multi-process
parallel Gram assembly.

### Path 2: VAE (agent-driven — Karpathy-style iteration)

Use only when PCA is insufficient. The agent designs the encoder/decoder:

```bash
mkdir -p reduction
cp $SKILLS_DIR/dimensionality-reduction/scripts/{_dr_internals,prepare,run,pca,reducer}.py reduction/
```

Then iterate:

```bash
cd reduction
python run.py --data data_def pca              # baseline: see what PCA achieves
# Edit reducer.py first, then:
python run.py --data data_def vae-train        # train VAE (edit reducer.py first!)
# edit reducer.py (change architecture, latent dim, training)
python run.py --data data_def vae-train        # retrain after edits
```

Files:

| File | What | Editable? |
|------|------|-----------|
| `pca.py` | PCA: fit, encode, decode, save, load | **No** |
| `pca_streaming.py` | Streaming PCA for massive fields (Gram-based) | **No** |
| `reducer.py` | VAE: create, fit, encode, decode, save, load | **Yes** (VAE path only) |
| `prepare.py` | Public API (re-exports from `_dr_internals.py`) | **No** |
| `_dr_internals.py` | Metrics, data spec, normalization | **No** |
| `dr_manifest.py` | Writes `dr_manifest.json` + `decode.py` for downstream skills | **No** |
| `run.py` | Commands: pca, vae-train, reset | **No** |

## Output layout and DR manifest

Every successful PCA run writes the same nested layout under `--output-dir`
— the same shape `surrogate-modeling` produces, so downstream skills
consume DR output and surrogate-modeling output through the same
`from_surrogate` directive:

```
reduction_run/
  pca/                          # mean, basis, singular values, scales (load via load_pca)
  data_train/  X.npy  Y_<output>.npy  meta.json    # latents replace raw Y at Y_<output>.npy
  data_val/    X.npy  Y_<output>.npy  meta.json
  data_test/   X.npy  Y_<output>.npy  meta.json    # only when test split is present
  report.json                   # full DR report (rank scan, NRMSE, EV)
  dr_manifest.json              # decoder pointer + reconstruction metrics
  decode.py                     # `from decode import decode; Y = decode(Z)`
```

The `Y_<output>.npy` files hold the latent codes (shape `(n_split, rank)`),
not the raw field. The original output name is preserved so a downstream
`from_surrogate` consumer's `output:` selector works unchanged across the
chain. `X.npy` is mirrored from the upstream surrogate-modeling workspace
when one is provided.

`dr_manifest.json` is the typed sidecar that records the decoder, rank, and
reconstruction metrics — see `references/dr_manifest.md` for the schema.
It is not required for regression to read the data; the nested layout is
the data contract.

Method references:

| Method | Reference |
|--------|-----------|
| PCA / POD | `references/methods/pca.md` |
| VAE | `references/methods/vae.md` |

## Spatiotemporal fields — CRITICAL for time-dependent simulations

Flatten the full time history per run into one vector for PCA. Time is NOT
a regression input. See `references/methods/pca.md` for the full protocol.

**Key rules:**
- One flattened spatiotemporal vector per run: `snapshot_i = [field(t_0), ..., field(t_T)]`
- PCA matrix shape: `(n_runs, n_t * n_nodes)`. Coefficients are per-run.
- Do NOT subsample spatial points or timesteps.
- Do NOT treat each timestep as a separate sample — this creates too many rows for GP.
- For massive fields, use `pca_streaming.py` (Path 1b above) which computes an
  `n_runs × n_runs` Gram matrix without loading the full data matrix.

## Multi-component normalization within a single PCA input

**When a single PCA input contains multiple contiguous components or
sub-blocks with different units (e.g., velocity components u, v, w in m/s
within one vector field), each component block MUST be normalized to unit
variance before PCA or VAE.** Without this, PCA modes are dominated by
the largest-scale component and smaller-scale components get almost no
representation.

The normalization is: divide each component block by its standard deviation
(computed on the training split over all entries of that block, including
time if present). After decode, multiply back by the same scales.

**Note:** For surrogate modeling with multiple distinct physical fields
(velocity, pressure, displacement), the recommended workflow is
**separate PCA per physical field** (see "Downstream use" below), not
one PCA on all fields concatenated. The `n_fields` parameter is for
normalizing contiguous components/sub-blocks **within a single PCA input**
(e.g., the 3 components of a velocity vector field).

**Via `run.py`:** set `n_fields` in `data_def.py` and normalization is automatic:

```python
# Velocity field with 3 components (u, v, w):
data_spec = DataSpec(
    name="velocity",
    data_path="Y_velocity.npy",
    feature_shape=(4368,),        # 1456 nodes * 3 components
    n_fields=3,                   # u, v, w components
)

# Different-sized sub-blocks within one PCA input:
data_spec = DataSpec(
    name="fluid_field",
    data_path="Y_fluid.npy",
    feature_shape=(12000000,),
    n_fields=4,
    field_sizes=[5000000, 5000000, 1000000, 1000000],
)
```

**Via `pca.py` directly:** pass `--n-fields` and optionally `--field-sizes`:

```bash
# Velocity with 3 equal-sized components:
python pca.py --data Y_velocity.npy --val-data Y_velocity_val.npy --n-fields 3 --target-nrmse 0.001

# Different-sized sub-blocks:
python pca.py --data train.npy --val-data val.npy --n-fields 4 --field-sizes 5000000,5000000,1000000,1000000
```

**If writing your own PCA code** (e.g., for cluster execution),
you must normalize manually:

```python
# Compute scale per component block on training split only
for each block:
    scale[block] = std(training samples, all entries of that block including time)

# Before SVD
Y_normalized = Y_centered / scales

# After decode
Y_reconstructed = (Z @ Vt) * scales + mean
```

## Downstream use: separate reduction per field

When reducing multi-field data for a downstream surrogate, prefer
**running PCA separately on each physical field** rather than on the
concatenated vector:

```bash
python pca.py --data Y_velocity.npy --target-nrmse 0.001 --output-dir pca_velocity
python pca.py --data Y_pressure.npy --target-nrmse 0.001 --output-dir pca_pressure
python pca.py --data Y_displacement.npy --target-nrmse 0.001 --output-dir pca_displacement
```

This produces separate Z scores per field, each with its own optimal
rank. The downstream surrogate then builds a separate model per field
(see the `surrogate-modeling` skill's `pca_reduction.md`).

**Important:** `--n-fields` / `field_sizes` assume each component block
occupies a contiguous segment in the flattened vector:
`[block_0][block_1][block_2]...`. If your data has interleaved components
(e.g., `(n_points, n_components)` flattened in C order), reshape it to
contiguous blocks first.

## Basis doctor (automatic diagnostics)

`pca` runs the **DR doctor** (`scripts/dr_doctor.py`, on the shared
`$SKILLS_DIR/surrogate-shared/diagnostics` core) on the reconstruction metrics and writes
`dr_doctor_report.json`. It diagnoses the **basis**, not an X→Y predictor — so it
has **no hard gate** and none of the regression checks. Crucially, a reconstruction
nRMSE ≈ 0 is read as a *good, genuinely low-rank* basis, **not** a passthrough (that
semantic belongs to the predictor skills).

Findings (each with a prose fix): `recon_floor` (basis too coarse — the floor for
any downstream model), `recon_generalization_gap` (fits train fields but not held-out
⇒ rank ≫ data or dist-shift), `rank_inflated` (rank a large fraction of n ⇒
data-starved basis), `per_field_imbalance` (one field swamps a shared basis); a
`basis_adequate` positive when the basis is good. Full table:
`$SKILLS_DIR/surrogate-shared/diagnostics/FAILURE_MODES.md`.

When vendoring DR scripts into a workspace, also copy the doctor:
```bash
cp $SKILLS_DIR/surrogate-shared/diagnostics/{metric_doctor.py,thresholds.yaml} dr/
cp $SKILLS_DIR/dimensionality-reduction/scripts/dr_doctor.py dr/
```

## Requirements

Required: `jax`, `jaxlib`, `numpy`.
VAE path: `equinox`, `optax`.
Streaming PCA: `h5py` (for HDF5 fields).

## Rules

- Use JAX (not PyTorch). For JAX performance, invoke the `jax-fast-code` skill.
- The reduction must be **approximately invertible**: decode(encode(Y)) ≈ Y. Reconstruction NRMSE measures the quality.
- The reduction must be **differentiable**: gradients flow through encode and decode.
- Fit only on training data. Never include val/test in the fitting.
- **Start with PCA.** Switch to VAE only if PCA needs too many components.
- **Set `n_fields` when a single PCA input contains multiple contiguous components/blocks that require separate normalization** (e.g., u, v, w components of a velocity field).

## Non-Goals (v1)

- Non-invertible methods (UMAP, t-SNE) — cannot reconstruct.
- Probabilistic PCA.
- ~~Streaming / online updates~~ — addressed by `pca_streaming.py` (Path 1b).
