"""Training — Equinox MLP with Adam + cosine decay + early stopping.

Self-contained companion to `model_nn.py`. Drop in as `train.py`.

Normalizes inputs to [0,1] and standardizes outputs (zero mean, unit variance)
from the training split, runs Adam over mini-batches with a cosine-decay
learning-rate schedule, and early-stops on normalized validation MSE
(monotone in val NRMSE, so the rank ordering is identical).

Config keys (all optional):
  lr           : float, initial learning rate                (default 1e-3)
  max_epochs   : int, hard cap on epochs                     (default 2000)
  patience     : int, epochs of no val improvement to stop   (default 100)
  batch_size   : int, mini-batch size (clipped to n_train)   (default 256)
  seed         : int, RNG seed for shuffling                 (default 42)
"""

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from model import NormalizedModel


def _canonicalize_y(y):
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        return y[:, 0]
    if y.ndim not in (1, 2):
        raise ValueError(f"Y must be 1D or 2D, got shape {y.shape}")
    return y


def _nrmse_single(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true.ravel() - y_pred.ravel()) ** 2)))
    std = float(np.std(y_true))
    if std < 1e-12:
        return 0.0 if rmse < 1e-12 else float("inf")
    return rmse / std


def _nrmse(y_true, y_pred):
    yt = y_true.ravel() if y_true.ndim == 1 else y_true
    yp = y_pred.ravel() if y_pred.ndim == 1 else y_pred
    if yt.ndim == 1:
        return _nrmse_single(yt, yp)
    vals = [_nrmse_single(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]
    return float(np.mean(vals))


def fit(model, X_train, Y_train, X_val, Y_val, config):
    Y_train = _canonicalize_y(Y_train)
    Y_val = _canonicalize_y(Y_val)

    # Normalize inputs to [0,1] (using train statistics only).
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    x_range = x_max - x_min
    x_range = np.where(x_range < 1e-30, 1.0, x_range)
    X_train_n = (X_train - x_min) / x_range
    X_val_n = (X_val - x_min) / x_range

    # Standardize outputs (train statistics).
    y_mean = Y_train.mean(axis=0)
    y_std = Y_train.std(axis=0)
    y_std = np.where(y_std < 1e-30, 1.0, y_std)
    Y_train_n = (Y_train - y_mean) / y_std
    Y_val_n = (Y_val - y_mean) / y_std

    # MLP works in (n, d_out) internally; promote single-output.
    Y_train_n_2d = Y_train_n[:, None] if Y_train_n.ndim == 1 else Y_train_n
    Y_val_n_2d = Y_val_n[:, None] if Y_val_n.ndim == 1 else Y_val_n

    X_train_j = jnp.asarray(X_train_n)
    Y_train_j = jnp.asarray(Y_train_n_2d)
    X_val_j = jnp.asarray(X_val_n)
    Y_val_j = jnp.asarray(Y_val_n_2d)

    lr = float(config.get("lr", 1e-3))
    max_epochs = int(config.get("max_epochs", 2000))
    patience = int(config.get("patience", 100))
    batch_size = int(config.get("batch_size", 256))
    seed = int(config.get("seed", 42))

    n_train = X_train_j.shape[0]
    batch_size = max(1, min(batch_size, n_train))
    steps_per_epoch = max(1, n_train // batch_size)
    total_steps = max_epochs * steps_per_epoch

    schedule = optax.cosine_decay_schedule(init_value=lr, decay_steps=total_steps)
    optimizer = optax.adam(schedule)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def train_step(model, opt_state, X_batch, Y_batch):
        def loss_fn(m):
            preds = jax.vmap(m)(X_batch)  # (b, d_out)
            return jnp.mean((preds - Y_batch) ** 2)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = optimizer.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    @eqx.filter_jit
    def val_loss(model):
        preds = jax.vmap(model)(X_val_j)
        return jnp.mean((preds - Y_val_j) ** 2)

    key = jax.random.PRNGKey(seed)
    best_val = float("inf")
    best_model = model
    best_epoch = -1
    epochs_no_improve = 0
    epoch = 0
    for epoch in range(max_epochs):
        key, sub = jax.random.split(key)
        perm = jax.random.permutation(sub, n_train)
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size : (i + 1) * batch_size]
            model, opt_state, _ = train_step(
                model, opt_state, X_train_j[idx], Y_train_j[idx]
            )

        v = float(val_loss(model))
        if v < best_val - 1e-12:
            best_val = v
            best_model = model
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    wrapped = NormalizedModel(best_model, x_min, x_range, y_mean, y_std)

    Y_val_pred = _canonicalize_y(np.array(wrapped.predict(X_val)))
    if Y_val_pred.shape != Y_val.shape:
        raise ValueError(
            f"Validation prediction shape {Y_val_pred.shape} does not match target shape {Y_val.shape}"
        )
    val_nrmse = _nrmse(Y_val, Y_val_pred)
    print(f"  Val NRMSE: {val_nrmse:.6f}")

    train_info = {
        "val_nrmse": val_nrmse,
        "best_val_mse_normalized": best_val,
        "best_epoch": best_epoch,
        "epochs_ran": epoch + 1,
        "lr_init": lr,
        "batch_size": batch_size,
        "patience": patience,
    }
    return wrapped, train_info
