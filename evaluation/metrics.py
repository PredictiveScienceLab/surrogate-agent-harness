"""Standard regression metrics.

All functions accept numpy arrays and return Python floats.
Designed for deterministic surrogate evaluation (no uncertainty quantification).
"""

import numpy as np
from typing import Union


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true

    Returns:
        RMSE as a scalar float

    Examples:
        >>> y_true = np.array([1.0, 2.0, 3.0])
        >>> y_pred = np.array([1.1, 2.1, 2.9])
        >>> rmse(y_true, y_pred)
        0.1
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray,
          normalization: str = "std") -> float:
    """Normalized Root Mean Squared Error.

    NRMSE = RMSE / scale, where scale is typically std(y_true).

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true
        normalization: How to normalize RMSE.
            - "std": divide by std(y_true) [DEFAULT]
            - "range": divide by (max(y_true) - min(y_true))
            - "mean": divide by mean(y_true)
            - "iqr": divide by IQR(y_true)

    Returns:
        NRMSE as a scalar float. Value < 0.05 typically indicates excellent fit.

    Notes:
        - Returns 0.0 if std/range is near-zero and RMSE < 1e-12
        - Returns inf if std/range is near-zero and RMSE > 1e-12
        - Most cases use normalization="std" (default)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    rmse_val = rmse(y_true, y_pred)

    if normalization == "std":
        scale = float(np.std(y_true))
    elif normalization == "range":
        scale = float(np.ptp(y_true))  # peak-to-peak
    elif normalization == "mean":
        scale = float(np.abs(np.mean(y_true)))
    elif normalization == "iqr":
        scale = float(np.percentile(y_true, 75) - np.percentile(y_true, 25))
    else:
        raise ValueError(f"Unknown normalization: {normalization}")

    # Handle degenerate case (constant y_true)
    if scale < 1e-12:
        return 0.0 if rmse_val < 1e-12 else float('inf')

    return rmse_val / scale


def nrmse_per_output(y_true: np.ndarray, y_pred: np.ndarray,
                     normalization: str = "std") -> dict:
    """Mean of PER-OUTPUT normalized RMSE for multi-output tabular surrogates.

    For each output column j, computes RMSE_j / scale_j (scale = std of that
    column by default), then returns the mean across outputs plus the
    per-output breakdown. This is the metric defined in the autoinjector
    PROMPT:

        nrmse = mean_over_outputs( rmse(y[:, j]) / std(y_true[:, j]) )

    It differs from the global `nrmse` (single RMSE / single std over the whole
    array) whenever the outputs live on different scales — there the global std
    is dominated by the largest-magnitude output, so global nRMSE understates
    error on the small-magnitude outputs. Per-output normalization weights every
    output equally.

    Args:
        y_true: Ground truth, shape (n,) or (n, d).
        y_pred: Predictions, same shape as y_true.
        normalization: Per-output scale passed through to `nrmse`
            ("std" [default], "range", "mean", "iqr").

    Returns:
        {"mean": float, "per_output": [float, ...]} — the length-d breakdown in
        column order (length-1 for 1-D input).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_pred = y_pred[:, None]
    if y_true.ndim != 2:
        raise ValueError(
            f"nrmse_per_output expects (n,) or (n, d); got ndim={y_true.ndim}"
        )

    per = [nrmse(y_true[:, j], y_pred[:, j], normalization=normalization)
           for j in range(y_true.shape[1])]
    return {"mean": float(np.mean(per)), "per_output": [float(v) for v in per]}


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination (R²).

    R² = 1 - SS_res / SS_tot, where:
        SS_res = sum((y_true - y_pred)²)
        SS_tot = sum((y_true - mean(y_true))²)

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true

    Returns:
        R² as a scalar float. Range is (-inf, 1].
        - R² = 1: perfect fit
        - R² = 0: as good as predicting mean(y_true)
        - R² < 0: worse than predicting mean

    Notes:
        Returns 0.0 if y_true has zero variance (constant).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # Handle degenerate case (constant y_true)
    if ss_tot < 1e-24:
        return 0.0 if ss_res < 1e-24 else float('-inf')

    return 1.0 - ss_res / ss_tot


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true

    Returns:
        MAE as a scalar float
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    """Mean Absolute Percentage Error.

    MAPE = mean(|y_true - y_pred| / (|y_true| + epsilon)) * 100

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true
        epsilon: Small constant to avoid division by zero

    Returns:
        MAPE as a percentage (0-100+)

    Notes:
        - Undefined when y_true contains zeros; epsilon prevents inf
        - More appropriate for positive-valued data
        - Less common than NRMSE in surrogate modeling
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100)


def max_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Maximum absolute error.

    Useful for identifying worst-case prediction failures.

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true

    Returns:
        Maximum absolute error as a scalar float
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    return float(np.max(np.abs(y_true - y_pred)))


def relative_error_norm(y_true: np.ndarray, y_pred: np.ndarray, ord: Union[int, str] = 2) -> float:
    """Relative error in a given norm.

    rel_error = ||y_true - y_pred||_p / ||y_true||_p

    Args:
        y_true: Ground truth values, shape (n,) or (n, d)
        y_pred: Predicted values, same shape as y_true
        ord: Norm order (1, 2, inf, 'fro')

    Returns:
        Relative error as a scalar float

    Notes:
        Returns inf if ||y_true||_p is near-zero.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    error_norm = np.linalg.norm(y_true - y_pred, ord=ord)
    true_norm = np.linalg.norm(y_true, ord=ord)

    if true_norm < 1e-12:
        return 0.0 if error_norm < 1e-12 else float('inf')

    return float(error_norm / true_norm)
