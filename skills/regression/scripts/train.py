"""Training — ships with a working baseline.

Handles normalization automatically. Supports single and multi-output.
"""

import numpy as np
from model import NormalizedModel


def _canonicalize_y(y):
    """Ensure Y is 1D for single-output, 2D for multi-output."""
    y = np.asarray(y)
    if y.ndim not in (1, 2):
        raise ValueError(f"Y must be 1D or 2D, got shape {y.shape}")
    if y.ndim == 2 and y.shape[1] == 1:
        return y[:, 0]
    return y


def _nrmse_single(y_true, y_pred):
    """NRMSE for a single 1-D output."""
    rmse = float(np.sqrt(np.mean((y_true.ravel() - y_pred.ravel()) ** 2)))
    std = float(np.std(y_true))
    if std < 1e-12:
        return 0.0 if rmse < 1e-12 else float("inf")
    return rmse / std


def _nrmse(y_true, y_pred):
    """NRMSE — mean of per-output NRMSE for multi-output."""
    yt = y_true.ravel() if y_true.ndim == 1 else y_true
    yp = y_pred.ravel() if y_pred.ndim == 1 else y_pred
    if yt.ndim == 1:
        return _nrmse_single(yt, yp)
    vals = [_nrmse_single(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]
    return float(np.mean(vals))


def fit(model, X_train, Y_train, X_val, Y_val, config):
    """Normalize, fit, wrap with denormalization. Works out of the box."""
    Y_train = _canonicalize_y(Y_train)
    Y_val = _canonicalize_y(Y_val)

    # Normalize inputs to [0, 1]
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    x_range = x_max - x_min
    x_range = np.where(x_range < 1e-30, 1.0, x_range)
    X_train_n = (X_train - x_min) / x_range

    # Standardize outputs
    y_mean = Y_train.mean(axis=0)
    y_std = Y_train.std(axis=0)
    y_std = np.where(y_std < 1e-30, 1.0, y_std)
    Y_train_n = (Y_train - y_mean) / y_std

    # Fit
    fit_kwargs = {
        "n_restarts": int(config.get("n_restarts", 3)),
        "max_iter": int(config.get("max_iter", 200)),
        "seed": int(config.get("seed", 42)),
    }
    fit_info = model.fit(X_train_n, Y_train_n, **fit_kwargs)

    # Wrap with normalization
    wrapped = NormalizedModel(model, x_min, x_range, y_mean, y_std)

    # Validate
    Y_val_pred = _canonicalize_y(np.array(wrapped.predict(X_val)))
    if Y_val_pred.shape != Y_val.shape:
        raise ValueError(
            f"Validation prediction shape {Y_val_pred.shape} does not match target shape {Y_val.shape}"
        )
    val_nrmse = _nrmse(Y_val, Y_val_pred)

    fit_info["val_nrmse"] = val_nrmse
    print(f"  Val NRMSE: {val_nrmse:.6f}")

    return wrapped, fit_info
