"""Metrics for field-output surrogates (curves, spatial fields, spatiotemporal fields).

For cases where the surrogate output is a curve (time series), spatial field,
or spatiotemporal field (e.g., FSI, SubQ PK, oscillator).
"""

import numpy as np
from typing import List, Optional, Tuple
from evaluation.metrics import rmse, nrmse


def pdebench_nrmse(y_true: np.ndarray, y_pred: np.ndarray,
                   initial_step: int = 0,
                   time_axis: int = 1,
                   has_channel: bool = True) -> float:
    """PDEBench per-channel-normalised nRMSE.

    Matches the reduction in PDEBench's `models/metrics.py:metric_func`
    (err_nRMSE branch). The canonical PDEBench layout is

        y_true.shape == y_pred.shape == (B, T, *spatial, C)

    with time at axis 1 and channels last. This is also what every
    PDEBench dataset on disk uses and what every case PROMPT.md specifies.
    The function normalises the input layout internally, so callers do
    not need to transpose.

    Args:
        y_true: Ground truth.
        y_pred: Predictions, same shape as y_true.
        initial_step: Number of initial time frames to drop before
            computing the metric. Use 0 if the arrays already cover only
            the prediction window.
        time_axis: Position of the time axis in the input arrays. Default
            1 (PDEBench convention). Use -2 for channel-last-with-time-
            second-to-last layouts produced by some FNO pipelines. Negative
            values are accepted and resolved against `ndim` before the
            channel axis is checked.
        has_channel: Whether the input has an explicit trailing channel
            axis. Default True. Set False for 1D scalar problems whose
            test arrays are stored as `(B, T, X)` with implicit C=1
            (e.g. PDEBench advection-1d, burgers-1d, reacdiff-1d). In
            that case a singleton channel axis is added internally.

    Returns:
        Scalar float averaged over samples, prediction-window timesteps,
        and channels.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )

    # Expand implicit channel axis first so the time_axis indexing below
    # remains consistent with the user-facing shape.
    if not has_channel:
        y_true = y_true[..., None]
        y_pred = y_pred[..., None]

    if y_true.ndim < 3:
        raise ValueError(
            "pdebench_nrmse expects at least (B, T, C) after channel "
            f"expansion; got ndim={y_true.ndim}"
        )

    # Move the time axis to position -2 so the rest of the reduction can
    # treat axes 1..-3 as spatial. Resolve negative time_axis values.
    ta = time_axis if time_axis >= 0 else y_true.ndim + time_axis
    if ta == 0 or ta >= y_true.ndim - 1:
        raise ValueError(
            f"time_axis={time_axis} must point at a non-batch, non-channel "
            f"axis of an ndim={y_true.ndim} array."
        )
    if ta != y_true.ndim - 2:
        y_true = np.moveaxis(y_true, ta, -2)
        y_pred = np.moveaxis(y_pred, ta, -2)

    # Trim initial frames along the (now second-to-last) time axis.
    if initial_step:
        slicer = (slice(None),) * (y_true.ndim - 2) + (slice(initial_step, None), slice(None))
        y_true = y_true[slicer]
        y_pred = y_pred[slicer]

    # Spatial axes = everything between batch (axis 0) and (T, C) (last two).
    spatial_axes = tuple(range(1, y_true.ndim - 2))
    err_mean = np.sqrt(np.mean((y_pred - y_true) ** 2, axis=spatial_axes))  # (B, T, C)
    norm = np.sqrt(np.mean(y_true ** 2, axis=spatial_axes))                  # (B, T, C)
    # Guard against zero-norm channels at a given timestep.
    ratio = err_mean / np.where(norm > 0, norm, 1.0)
    per_tc = np.mean(ratio, axis=0)  # (T, C)
    return float(np.mean(per_tc))


def median_field_rmse(y_true: np.ndarray, y_pred: np.ndarray, n_fields: int) -> float:
    """Median RMSE across multiple fields.

    Used in SubQ case: 18 flux fields, each with time-dependent values.
    Compute RMSE per field, then return the median.

    Args:
        y_true: Ground truth fields, shape (n_samples, n_features) where
                n_features = n_fields * n_timesteps (flattened)
                OR shape (n_samples, n_fields, n_timesteps)
        y_pred: Predicted fields, same shape as y_true
        n_fields: Number of distinct fields

    Returns:
        Median RMSE across all fields as a scalar float

    Example:
        SubQ case: 18 flux fields, each with 200 timesteps
        y_true shape: (n_test, 18, 200) or (n_test, 3600)
        median_field_rmse(y_true, y_pred, n_fields=18) → 0.00085
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    # Reshape to (n_samples, n_fields, -1) if flattened
    if y_true.ndim == 2:
        n_samples = y_true.shape[0]
        n_features = y_true.shape[1]
        if n_features % n_fields != 0:
            raise ValueError(f"n_features {n_features} not divisible by n_fields {n_fields}")
        n_per_field = n_features // n_fields
        y_true = y_true.reshape(n_samples, n_fields, n_per_field)
        y_pred = y_pred.reshape(n_samples, n_fields, n_per_field)

    # Compute RMSE per field
    rmse_per_field = []
    for field_idx in range(n_fields):
        y_true_field = y_true[:, field_idx, :]
        y_pred_field = y_pred[:, field_idx, :]
        rmse_val = rmse(y_true_field, y_pred_field)
        rmse_per_field.append(rmse_val)

    return float(np.median(rmse_per_field))


def nrmse_per_field(y_true: np.ndarray, y_pred: np.ndarray,
                    field_names: Optional[List[str]] = None,
                    normalization: str = "std") -> dict:
    """NRMSE computed separately for each field component.

    Used in FSI case: 7 field components (velocity_xyz, pressure, displacement_xyz).

    Args:
        y_true: Ground truth fields, shape (n_samples, n_fields, ...)
        y_pred: Predicted fields, same shape
        field_names: Optional names for each field (for reporting)
        normalization: Normalization method ("std", "range", "mean")

    Returns:
        Dictionary mapping field name/index → NRMSE value
        Also includes "mean", "median", "max" aggregate statistics

    Example:
        FSI case with 7 field components:
        {
            "velocity_x": 0.023,
            "velocity_y": 0.031,
            "pressure": 0.045,
            ...
            "mean": 0.033,
            "median": 0.031,
            "max": 0.045
        }
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if y_true.ndim < 2:
        raise ValueError(f"Expected at least 2D array (n_samples, n_fields, ...), got {y_true.ndim}D")

    n_fields = y_true.shape[1]

    if field_names is None:
        field_names = [f"field_{i}" for i in range(n_fields)]
    elif len(field_names) != n_fields:
        raise ValueError(f"field_names length {len(field_names)} != n_fields {n_fields}")

    results = {}
    nrmse_values = []

    for i, name in enumerate(field_names):
        y_true_field = y_true[:, i]
        y_pred_field = y_pred[:, i]
        nrmse_val = nrmse(y_true_field, y_pred_field, normalization=normalization)
        results[name] = nrmse_val
        nrmse_values.append(nrmse_val)

    # Aggregate statistics
    results["mean"] = float(np.mean(nrmse_values))
    results["median"] = float(np.median(nrmse_values))
    results["max"] = float(np.max(nrmse_values))
    results["min"] = float(np.min(nrmse_values))

    return results


def field_reconstruction_error(y_true: np.ndarray, y_pred: np.ndarray,
                                metric: str = "frobenius") -> float:
    """Reconstruction error for high-dimensional field outputs.

    Useful when outputs are PCA-reduced and then reconstructed.
    Measures how well the reconstructed field matches the true field.

    Args:
        y_true: True fields, shape (n_samples, n_features)
        y_pred: Reconstructed fields, same shape
        metric: Error metric
            - "frobenius": Frobenius norm of difference matrix
            - "relative_frobenius": ||Y_true - Y_pred||_F / ||Y_true||_F
            - "mean_relative": mean relative error per sample

    Returns:
        Reconstruction error as a scalar float
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    diff = y_true - y_pred

    if metric == "frobenius":
        return float(np.linalg.norm(diff, ord='fro'))
    elif metric == "relative_frobenius":
        true_norm = np.linalg.norm(y_true, ord='fro')
        if true_norm < 1e-12:
            return 0.0 if np.linalg.norm(diff, ord='fro') < 1e-12 else float('inf')
        return float(np.linalg.norm(diff, ord='fro') / true_norm)
    elif metric == "mean_relative":
        # Mean of per-sample relative errors
        sample_errors = np.linalg.norm(diff, axis=1) / (np.linalg.norm(y_true, axis=1) + 1e-12)
        return float(np.mean(sample_errors))
    else:
        raise ValueError(f"Unknown metric: {metric}")


def temporal_fidelity_check(y_pred: np.ndarray, t_min: float, t_max: float,
                            timestamps: Optional[np.ndarray] = None) -> bool:
    """Check that predicted time series covers the required temporal domain.

    Args:
        y_pred: Predicted time series, shape (n_samples, n_timesteps) or
                (n_samples, n_fields, n_timesteps)
        t_min: Required minimum time
        t_max: Required maximum time
        timestamps: Optional array of actual timestamps, shape (n_timesteps,)
                   If None, assume uniform spacing over [t_min, t_max]

    Returns:
        True if temporal domain is covered, False otherwise

    Example:
        SubQ case requires full 24-hour coverage: t_min=0, t_max=86400
    """
    y_pred = np.asarray(y_pred)

    # Extract n_timesteps from shape
    if y_pred.ndim == 2:
        n_timesteps = y_pred.shape[1]
    elif y_pred.ndim == 3:
        n_timesteps = y_pred.shape[2]
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {y_pred.shape}")

    if timestamps is None:
        # Assume uniform spacing from 0 to some endpoint
        # Just check that we have enough timesteps (heuristic)
        # More robust would be to check actual timestamps in data
        return n_timesteps >= 2  # At least start and end
    else:
        timestamps = np.asarray(timestamps)
        if len(timestamps) != n_timesteps:
            raise ValueError(f"timestamps length {len(timestamps)} != n_timesteps {n_timesteps}")

        actual_t_min = float(np.min(timestamps))
        actual_t_max = float(np.max(timestamps))

        # Check if required domain is covered (with small tolerance)
        tol = 1e-6 * (t_max - t_min)
        return (actual_t_min <= t_min + tol) and (actual_t_max >= t_max - tol)


def per_timestep_error(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute RMSE at each timestep (for time series).

    Useful for identifying when in time the surrogate error is highest.

    Args:
        y_true: True time series, shape (n_samples, n_timesteps) or
                (n_samples, n_fields, n_timesteps)
        y_pred: Predicted time series, same shape

    Returns:
        RMSE per timestep, shape (n_timesteps,)

    Example:
        error_vs_time = per_timestep_error(y_true, y_pred)
        plt.plot(timestamps, error_vs_time)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if y_true.ndim == 2:
        # (n_samples, n_timesteps)
        errors = []
        for t in range(y_true.shape[1]):
            err = rmse(y_true[:, t], y_pred[:, t])
            errors.append(err)
        return np.array(errors)
    elif y_true.ndim == 3:
        # (n_samples, n_fields, n_timesteps)
        # Average across fields
        errors = []
        for t in range(y_true.shape[2]):
            err = rmse(y_true[:, :, t], y_pred[:, :, t])
            errors.append(err)
        return np.array(errors)
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {y_true.shape}")
