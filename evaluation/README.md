# Evaluation Library

Centralized metric implementations for surrogate-skill benchmarks.

## Purpose

- **Consistent metrics** across all cases
- **Standardized formulas** (e.g., NRMSE = RMSE / std, not RMSE / range)
- **Enforced evaluation** via harness (agents can't bypass or miscompute)
- **Single source of truth** for metric definitions

## Modules

### `metrics.py` — Scalar Regression Metrics

Standard metrics for scalar-output surrogates:

| Metric | Function | When to use |
|--------|----------|-------------|
| **RMSE** | `rmse(y_true, y_pred)` | Absolute error in original units |
| **NRMSE** | `nrmse(y_true, y_pred, normalization="std")` | Normalized error, **most common** (gate typically < 0.05) |
| **R²** | `r2(y_true, y_pred)` | Fraction of variance explained |
| **MAE** | `mae(y_true, y_pred)` | Mean absolute error (robust to outliers) |
| **Max Error** | `max_error(y_true, y_pred)` | Worst-case error |

**Example:**
```python
from evaluation.metrics import nrmse, r2

nrmse_val = nrmse(Y_test, Y_pred)  # 0.024
r2_val = r2(Y_test, Y_pred)        # 0.9994

passed = nrmse_val < 0.05  # True
```

### `field_metrics.py` — Field/Curve Output Metrics

For surrogates that output curves, spatial fields, or spatiotemporal fields:

| Metric | Function | When to use |
|--------|----------|-------------|
| **Median Field RMSE** | `median_field_rmse(y_true, y_pred, n_fields)` | SubQ: 18 flux fields |
| **NRMSE per Field** | `nrmse_per_field(y_true, y_pred, field_names)` | FSI: 7 field components |
| **Field Reconstruction Error** | `field_reconstruction_error(y_true, y_pred)` | PCA-reduced field outputs |
| **Temporal Fidelity** | `temporal_fidelity_check(y_pred, t_min, t_max)` | Check time domain coverage |
| **Per-Timestep Error** | `per_timestep_error(y_true, y_pred)` | Error vs time analysis |

**Example (SubQ case):**
```python
from evaluation.field_metrics import median_field_rmse, temporal_fidelity_check

# 18 flux fields, each with 200 timesteps
# Y_test shape: (n_test, 18, 200)
median_rmse = median_field_rmse(Y_test, Y_pred, n_fields=18)  # 0.00085

# Check 24-hour coverage
covers_domain = temporal_fidelity_check(Y_pred, t_min=0, t_max=86400)  # True

passed = (median_rmse < 0.001) and covers_domain
```

**Example (FSI case):**
```python
from evaluation.field_metrics import nrmse_per_field

field_names = ["velocity_x", "velocity_y", "velocity_z",
               "pressure", "displacement_x", "displacement_y", "displacement_z"]

# Y_test shape: (n_test, 7, n_spatial_nodes)
results = nrmse_per_field(Y_test, Y_pred, field_names=field_names)
# {
#   "velocity_x": 0.023,
#   "velocity_y": 0.031,
#   "pressure": 0.045,
#   ...
#   "mean": 0.033,
#   "max": 0.045
# }

passed = results["max"] < 0.05  # All fields under threshold
```

### `autodiff.py` — Autodifferentiation Checks

All cases require `autodiff_capable=true`. Verify that surrogates support JAX/PyTorch gradients:

| Function | Purpose |
|----------|---------|
| `check_gradients(predict_fn, x_test, backend)` | Check if gradients are finite |
| `gradient_norm(predict_fn, x_test)` | Compute gradient L2 norm |
| `check_gradient_per_input(...)` | Gradient w.r.t. each input dimension |
| `finite_difference_gradient(...)` | Validate autodiff via finite differences |

**Example:**
```python
from evaluation.autodiff import check_gradients, gradient_norm
import jax.numpy as jnp

# Wrap model prediction for autodiff
def predict_scalar(x):
    return jnp.sum(model.predict(x[None, :]))

x_test = X_test[0]  # Single test sample

# Check if autodiff works
finite, norm, grad = check_gradients(predict_scalar, x_test, backend="jax")

if finite:
    print(f"Autodiff OK: grad_norm={norm:.2f}")
    print(f"Gradient per input: {grad}")
else:
    print("Autodiff FAILED")

passed = finite and norm > 1e-6  # Non-zero finite gradient
```

## Model Contract (agent's `model.py`)

The evaluator does not consume saved `predictions.npy`. It imports the agent's
model directly and calls `predict` itself. The agent must produce a single
entrypoint file:

```
{workspace}/workspace/model.py
```

### Required exports

```python
def load_model() -> M:
    """Return a JAX pytree M. NO arguments.

    The evaluator chdir's into {workspace}/workspace/ before calling this,
    so relative paths like "./regression/regression_run/model" resolve
    correctly. Use Path(__file__).parent for robustness.
    """

def predict(model: M, X: jax.Array) -> jax.Array:
    """Pure JAX. Differentiable w.r.t. X. Y is in the evaluator's ORIGINAL
    output space (e.g., the full decoded field, not PCA scores)."""
```

### Contract requirements

- `M` may be any JAX pytree (recommended for composition with future capability
  hooks like calibration or posterior sampling).
- `predict` MUST be JAX-differentiable w.r.t. `X` — the evaluator runs
  `jax.grad` on a scalar reduction of `predict(model, X)` as an autodiff
  sanity gate. Non-finite gradients fail the case.
- `predict` MUST return outputs in the original problem space. If the agent
  composed PCA + GP, `predict` must include the decode step.
- `X_test.npy` and `Y_test.npy` must be saved alongside `model.py` in
  `{workspace}/workspace/`.

### Example wrapper (PCA + GP composition)

```python
# {workspace}/workspace/model.py
import sys
from pathlib import Path
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "regression"))
sys.path.insert(0, str(_HERE / "dr"))

import model as _reg              # regression/model.py
from pca import load_pca, decode_pca

def load_model():
    gp  = _reg.load_model(str(_HERE / "regression" / "regression_run" / "model"))
    pca = load_pca(str(_HERE / "dr" / "run" / "pca"))
    return {"gp": gp, "pca": pca}

def predict(model, X):
    Z = _reg.predict(model["gp"], X)   # latent scores
    return decode_pca(model["pca"], Z) # back to original field space
```

### Future capability hooks (not required today)

Additional optional exports the evaluator may consume as new metrics land:

- `predict_with_grad(model, X)` — return `(Y, dY/dX)` if the model has a
  cheaper closed-form gradient than autodiff.
- `posterior_sample(model, X, key, n)` — for calibration / uncertainty
  metrics.

These are NOT required by the current minimal API.

## Usage Patterns

### Pattern 1: Import specific metrics

```python
from evaluation.metrics import nrmse, r2
from evaluation.autodiff import check_gradients

nrmse_val = nrmse(Y_test, Y_pred)
passed_nrmse = nrmse_val < 0.05

finite, grad_norm, _ = check_gradients(predict_fn, x_test[0])
passed_autodiff = finite

overall_passed = passed_nrmse and passed_autodiff
```

### Pattern 2: Import via top-level module

```python
import evaluation as ev

nrmse_val = ev.nrmse(Y_test, Y_pred)
median_rmse = ev.median_field_rmse(Y_test, Y_pred, n_fields=18)
finite, norm, _ = ev.check_gradients(predict_fn, x_test[0])
```

### Pattern 3: Used by harness (automated)

```python
# evaluation/harness.py
from evaluation.metrics import nrmse
from evaluation.field_metrics import median_field_rmse
from evaluation.autodiff import check_gradients

def evaluate_case(case_config, predictions, test_data):
    results = {}
    
    for metric_spec in case_config["metrics"]:
        if metric_spec["name"] == "nrmse":
            results["nrmse"] = nrmse(test_data, predictions)
            results["passed_nrmse"] = results["nrmse"] < metric_spec["threshold"]
        elif metric_spec["name"] == "median_field_rmse":
            results["median_rmse"] = median_field_rmse(
                test_data, predictions, n_fields=metric_spec["n_fields"]
            )
            results["passed_median_rmse"] = results["median_rmse"] < metric_spec["threshold"]
    
    return results
```

## Case Configuration

Each case specifies metrics via `expected.yaml`:

```yaml
# cases/branin-surrogate/expected.yaml
autodiff_capable: true
nrmse_threshold: 0.02
```

```yaml
# cases/subq-peptide-pk-surrogate/expected.yaml
autodiff_capable: true
num_flux_fields: 18
temporal_domain_seconds: [0, 86400]
median_validation_rmse_threshold: 0.001
```

```yaml
# cases/fsi-field-surrogate/expected.yaml
autodiff_capable: true
nrmse_threshold: 0.05
field_components:
  - velocity_x
  - velocity_y
  - velocity_z
  - pressure
  - displacement_x
  - displacement_y
  - displacement_z
```

## Adding New Metrics

1. Add implementation to appropriate module (`metrics.py`, `field_metrics.py`, etc.)
2. Add docstring with Args, Returns, Example
3. Export from `__init__.py`
4. Document in this README
5. Write test in `evaluation/tests/`

## Design Principles

- **Pure functions**: All metrics are pure functions (no side effects)
- **NumPy in, float/dict out**: Accept NumPy arrays, return Python scalars or dicts
- **Degenerate case handling**: Gracefully handle edge cases (zero variance, division by zero)
- **Explicit normalization**: NRMSE normalization method is explicit (default: "std")
- **Shape flexibility**: Accept both 1D and 2D arrays where reasonable
- **Comprehensive docstrings**: Every function has Args, Returns, Examples

## Dependencies

- `numpy` (core)
- `jax` (optional, for autodiff checks)
- `torch` (optional, for PyTorch autodiff checks)
- `scipy` (optional, for advanced metrics like KS statistic)
