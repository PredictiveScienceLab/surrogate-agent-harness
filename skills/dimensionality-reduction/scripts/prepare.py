"""Dimensionality reduction infrastructure — API surface.

DO NOT READ _dr_internals.py unless something breaks. The interfaces:

  DataSpec   — describe the data (path, feature_shape, n_fields)
  compute_field_scales / normalize_fields / denormalize_fields — multi-field handling

PCA path: just run `python pca.py --data ... --n-fields 7`. No need to read anything.
VAE path: create data_def.py with DataSpec, implement reducer.py.
"""

try:
    from _dr_internals import (
        # Types for data_def.py
        DataSpec,

        # Multi-field normalization
        compute_field_scales,
        normalize_fields,
        denormalize_fields,

        # Used by run.py (agent doesn't call directly)
        reconstruction_nrmse,
        per_field_nrmse,
        per_sample_reconstruction_error,
        explained_variance_ratio,
        singular_value_spectrum,
        rank_for_variance,
        ReductionResult,
    )
except ImportError:
    from ._dr_internals import (
        DataSpec,
        compute_field_scales,
        normalize_fields,
        denormalize_fields,
        reconstruction_nrmse,
        per_field_nrmse,
        per_sample_reconstruction_error,
        explained_variance_ratio,
        singular_value_spectrum,
        rank_for_variance,
        ReductionResult,
    )
