"""Centralized evaluation library for surrogate-skill benchmarks.

This library provides standardized metric implementations used across all cases.
Metrics are imported by the evaluation harness and case-specific scripts.

Usage:
    from evaluation.metrics import nrmse, r2, rmse
    from evaluation.field_metrics import median_field_rmse
    from evaluation.autodiff import check_gradients
"""

__version__ = "1.0.0"

# Expose core metrics at top level
from evaluation.metrics import (
    rmse,
    nrmse,
    r2,
    mae,
    mape,
    max_error,
)

from evaluation.field_metrics import (
    median_field_rmse,
    nrmse_per_field,
    field_reconstruction_error,
)

from evaluation.autodiff import (
    check_gradients,
    gradient_norm,
)

__all__ = [
    # Scalar metrics
    "rmse",
    "nrmse",
    "r2",
    "mae",
    "mape",
    "max_error",
    # Field metrics
    "median_field_rmse",
    "nrmse_per_field",
    "field_reconstruction_error",
    # Autodiff
    "check_gradients",
    "gradient_norm",
]
