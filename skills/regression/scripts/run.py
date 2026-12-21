"""Regression runner — train and evaluate.

Works out of the box with the GP-ARD baseline in model.py.
The agent can edit model.py and train.py to try different methods.

Usage:
    python run.py --data data_def train
    python run.py --data data_def evaluate
    python run.py --data data_def reset
"""

import argparse
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import model as model_mod
import train


def _load_metric_doctor():
    """Import the shared metric doctor.

    Resolution: vendored beside this run.py (workspace use) -> repo-canonical
    skills/surrogate-shared/diagnostics (dev use). Returns the module, or None if neither
    is found (the doctor is advisory, so a missing copy must never break a run).
    """
    try:
        import metric_doctor  # vendored next to run.py
        return metric_doctor
    except Exception:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "skills" / "surrogate-shared" / "diagnostics"
        if (cand / "metric_doctor.py").exists():
            sys.path.insert(0, str(cand))
            try:
                import metric_doctor
                return metric_doctor
            except Exception:
                return None
    return None


# ---------------------------------------------------------------------------
# Metrics (consistent edge-case handling)
# ---------------------------------------------------------------------------

def _nrmse_single(y_true, y_pred):
    """NRMSE for a single 1-D output. Returns inf if std ≈ 0 and error > 0."""
    rmse = float(np.sqrt(np.mean((y_true.ravel() - y_pred.ravel()) ** 2)))
    std = float(np.std(y_true))
    if std < 1e-12:
        return 0.0 if rmse < 1e-12 else float("inf")
    return rmse / std


def _nrmse(y_true, y_pred):
    """NRMSE — mean of per-output NRMSE for multi-output (consistent with R²)."""
    yt = y_true.ravel() if y_true.ndim == 1 else y_true
    yp = y_pred.ravel() if y_pred.ndim == 1 else y_pred
    if yt.ndim == 1:
        return _nrmse_single(yt, yp)
    vals = [_nrmse_single(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]
    return float(np.mean(vals))


def _r_squared_single(y_true, y_pred):
    """R² for one output. Constant target: 1.0 if perfect, 0.0 otherwise."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1 - ss_res / ss_tot


def _r_squared(y_true, y_pred):
    """R² per output column, then mean across outputs."""
    yt = y_true.ravel() if y_true.ndim == 1 else y_true
    yp = y_pred.ravel() if y_pred.ndim == 1 else y_pred
    if yt.ndim == 1:
        return _r_squared_single(yt, yp)
    r2s = [_r_squared_single(yt[:, j], yp[:, j]) for j in range(yt.shape[1])]
    return float(np.mean(r2s))


def _per_output_nrmse(y_true, y_pred):
    """NRMSE per output column."""
    if y_true.ndim == 1:
        return {"output_0": _nrmse_single(y_true, y_pred)}
    result = {}
    for j in range(y_true.shape[1]):
        result[f"output_{j}"] = _nrmse_single(y_true[:, j], y_pred[:, j])
    return result


def _per_output_r2(y_true, y_pred):
    """R² per output column. Uses _r_squared_single for consistency."""
    if y_true.ndim == 1:
        return {"output_0": _r_squared_single(y_true, y_pred)}
    result = {}
    for j in range(y_true.shape[1]):
        result[f"output_{j}"] = _r_squared_single(y_true[:, j], y_pred[:, j])
    return result


def _rmse_confidence(y_true, y_pred, confidence=0.95):
    """RMSE + NRMSE with CLT confidence interval."""
    from scipy.stats import norm
    z = norm.ppf((1 + confidence) / 2)
    sq_err = ((y_true.ravel() - y_pred.ravel()) ** 2)
    n = len(sq_err)
    mse = float(np.mean(sq_err))
    rmse = float(np.sqrt(max(mse, 0)))
    std = float(np.std(y_true))
    nrmse_val = rmse / std if std > 1e-12 else (0.0 if rmse < 1e-12 else float("inf"))

    if mse < 1e-30 or n < 2:
        return {"rmse": rmse, "nrmse": nrmse_val,
                "rmse_ci": [rmse, rmse], "nrmse_ci": [nrmse_val, nrmse_val],
                "precision": 0.0}

    se_mse = float(np.std(sq_err, ddof=1) / np.sqrt(n))
    mse_lo, mse_hi = max(mse - z * se_mse, 0), mse + z * se_mse
    rmse_lo, rmse_hi = float(np.sqrt(mse_lo)), float(np.sqrt(mse_hi))
    if std <= 1e-12:
        nrmse_lo = nrmse_hi = nrmse_val
    else:
        nrmse_lo = rmse_lo / std
        nrmse_hi = rmse_hi / std
    precision = (se_mse / mse / 2) if mse > 1e-12 else 0.0

    return {"rmse": rmse, "nrmse": nrmse_val,
            "rmse_ci": [rmse_lo, rmse_hi], "nrmse_ci": [nrmse_lo, nrmse_hi],
            "precision": precision}


def _json_safe(obj):
    """Make floats JSON-safe (no Infinity/NaN)."""
    if isinstance(obj, float):
        if np.isnan(obj):
            return None
        if np.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _canonicalize_y(y):
    """Ensure Y is 1D for single-output, 2D for multi-output."""
    y = np.asarray(y)
    if y.ndim not in (1, 2):
        raise ValueError(f"Y must be 1D or 2D, got shape {y.shape}")
    if y.ndim == 2 and y.shape[1] == 1:
        return y[:, 0]
    return y


def _residual_stats(y_true, y_pred):
    """Failure-mode statistics beyond nRMSE (pooled over outputs).

    Returns a dict of the keys the metric doctor reads: bias_norm,
    max_abs_err_norm, rmse_mae_ratio, concentration_frac, hetero_corr. Each is
    omitted when it is not well-defined (e.g. too few points, zero variance).
    """
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    resid = yp - yt
    abs_err = np.abs(resid)
    sse = resid ** 2
    n = resid.size
    std = float(np.std(yt))
    rmse = float(np.sqrt(np.mean(sse))) if n else 0.0
    mae = float(np.mean(abs_err)) if n else 0.0
    stats = {}
    if std > 1e-12:
        stats["bias_norm"] = float(np.mean(resid) / std)
        stats["max_abs_err_norm"] = float(np.max(abs_err) / std)
    if mae > 1e-30:
        stats["rmse_mae_ratio"] = rmse / mae
    # concentration / heteroscedasticity need enough points to be meaningful
    if n >= 20 and float(np.sum(sse)) > 1e-30:
        k = max(1, int(np.ceil(0.05 * n)))
        stats["concentration_frac"] = float(np.sum(np.sort(sse)[-k:]) / np.sum(sse))
    ay = np.abs(yt)
    if n >= 20 and np.std(abs_err) > 1e-12 and np.std(ay) > 1e-12:
        stats["hetero_corr"] = float(np.corrcoef(abs_err, ay)[0, 1])
    return stats


def _extrapolation_frac(X_test, bounds, margin_frac):
    """Fraction of test rows with any input dim outside the (margin-expanded)
    training per-dimension hull."""
    lo = np.asarray(bounds["min"], dtype=float)
    hi = np.asarray(bounds["max"], dtype=float)
    rng = hi - lo
    lo_m, hi_m = lo - margin_frac * rng, hi + margin_frac * rng
    X = np.asarray(X_test, dtype=float)
    if X.shape[1] != lo.shape[0]:
        return float("nan")
    outside = np.any((X < lo_m) | (X > hi_m), axis=1)
    return float(np.mean(outside))


def _verify_gradients(model, X_sample):
    x = jnp.array(X_sample)
    try:
        g = jax.grad(lambda x: jnp.sum(model_mod.predict(model, x[None, :]) ** 2))(x)
        return {"ok": bool(np.all(np.isfinite(np.array(g)))),
                "norm": float(jnp.linalg.norm(g))}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def _resolve_from_surrogate(data, command):
    """If data has `from_surrogate: <dir>`, fill X_{...} and Y_{...} from the
    nested surrogate-modeling layout at that directory.

    Expected layout:
        <from_surrogate>/data_train/X.npy
        <from_surrogate>/data_train/Y_<output>.npy
        <from_surrogate>/data_train/meta.json
        (same for data_val, data_test)

    `output` (optional): which Y_<name>.npy to read. Auto-selected when meta
    declares exactly one output.

    The same directive consumes a surrogate-modeling workspace OR a
    dimensionality-reduction run dir — both write this layout. The DR run dir
    also has a dr_manifest.json (for decoding), which we record but don't
    require for the data hand-off.

    Existing X_*/Y_* keys in `data` are not overwritten.
    """
    if "from_surrogate" not in data:
        return data

    root = Path(data["from_surrogate"])
    output = data.get("output")
    resolved = dict(data)

    for split, dirname in (("train", "data_train"),
                           ("val", "data_val"),
                           ("test", "data_test")):
        split_dir = root / dirname
        meta_path = split_dir / "meta.json"
        x_path = split_dir / "X.npy"
        if not meta_path.exists() or not x_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        outputs = meta.get("outputs", {})
        if not outputs:
            raise ValueError(f"{meta_path} has no outputs")
        if output is None:
            if len(outputs) > 1:
                raise ValueError(
                    f"from_surrogate at {root} has multiple outputs "
                    f"({sorted(outputs)}); set data['output'] to choose."
                )
            output = next(iter(outputs))
        if output not in outputs:
            raise ValueError(
                f"output '{output}' not in {meta_path}; "
                f"available: {sorted(outputs)}"
            )
        y_path = split_dir / f"Y_{output}.npy"
        if not y_path.exists():
            raise FileNotFoundError(f"missing {y_path}")

        x_key, y_key = f"X_{split}", f"Y_{split}"
        if x_key not in resolved:
            resolved[x_key] = str(x_path.resolve())
        if y_key not in resolved:
            resolved[y_key] = str(y_path.resolve())

    resolved["_from_surrogate_dir"] = str(root.resolve())
    resolved["_from_surrogate_output"] = output

    manifest_path = root / "dr_manifest.json"
    if manifest_path.exists():
        resolved["_dr_manifest"] = json.loads(manifest_path.read_text())

    return resolved


def load_data(data_mod, command="train"):
    data = _resolve_from_surrogate(data_mod.data, command)
    out = {}

    # Only load keys needed for this command
    if command == "train":
        keys = ["X_train", "Y_train", "X_val", "Y_val"]
    elif command == "evaluate":
        keys = ["X_test", "Y_test"]
    elif command == "predict":
        keys = ["X_test"]
    else:
        keys = []

    for key in keys:
        if key in data:
            val = data[key]
            out[key] = np.load(val) if isinstance(val, str) else np.array(val)

    # Command-specific validation
    if command == "train":
        required = {"X_train", "Y_train", "X_val", "Y_val"}
    elif command == "evaluate":
        required = {"X_test", "Y_test"}
    elif command == "predict":
        required = {"X_test"}
    else:
        required = set()
    missing = required - set(out.keys())
    if missing:
        raise ValueError(f"Missing required data for '{command}': {missing}")

    # Shape + finite checks
    d_in = None
    d_out = None
    for prefix in ["train", "val", "test"]:
        xk, yk = f"X_{prefix}", f"Y_{prefix}"
        if xk in out and yk in out:
            if out[xk].ndim != 2:
                raise ValueError(f"{xk} must be 2D, got shape {out[xk].shape}")
            out[yk] = _canonicalize_y(out[yk])
            if out[xk].shape[0] == 0:
                raise ValueError(f"{xk} is empty")
            if out[xk].shape[0] != out[yk].shape[0]:
                raise ValueError(f"{xk} and {yk} have different n: {out[xk].shape[0]} vs {out[yk].shape[0]}")
            if np.any(~np.isfinite(out[xk])) or np.any(~np.isfinite(out[yk])):
                raise ValueError(f"NaN or Inf found in {prefix} data")
            if d_in is None:
                d_in = out[xk].shape[1]
            elif out[xk].shape[1] != d_in:
                raise ValueError(f"Inconsistent input dim: {prefix} has {out[xk].shape[1]}, expected {d_in}")
            curr_d_out = 1 if out[yk].ndim == 1 else out[yk].shape[1]
            if d_out is None:
                d_out = curr_d_out
            elif curr_d_out != d_out:
                raise ValueError(f"Inconsistent output dim: {prefix} has {curr_d_out}, expected {d_out}")

    return out


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def do_train(data, config):
    out = Path(config.get("output_dir", "regression_run"))
    out.mkdir(parents=True, exist_ok=True)

    X_train, Y_train = data["X_train"], data["Y_train"]
    X_val, Y_val = data["X_val"], data["Y_val"]
    d_in = X_train.shape[1]
    d_out = Y_train.shape[1] if Y_train.ndim == 2 else 1

    print(f"Data: train={X_train.shape[0]}, val={X_val.shape[0]}, d_in={d_in}, d_out={d_out}")

    importlib.reload(model_mod)
    importlib.reload(train)

    print("Creating model...")
    model, model_info = model_mod.create_model(d_in, d_out, config)
    print(f"Model: {model_info}")

    print("Training...")
    t0 = time.time()
    model, train_info = train.fit(model, X_train, Y_train, X_val, Y_val, config)
    wall = time.time() - t0
    print(f"Time: {wall:.1f}s")

    # Val metrics — per output
    Y_val_pred = _canonicalize_y(np.array(model_mod.predict(model, X_val)))
    if Y_val_pred.shape != Y_val.shape:
        raise ValueError(f"Prediction shape {Y_val_pred.shape} does not match target shape {Y_val.shape}")
    val_per_nrmse = _per_output_nrmse(Y_val, Y_val_pred)
    val_per_r2 = _per_output_r2(Y_val, Y_val_pred)
    val_nrmse = _nrmse(Y_val, Y_val_pred)
    val_r2 = _r_squared(Y_val, Y_val_pred)

    # In-sample (train) nRMSE — the reference the metric doctor's overfit check needs.
    Y_train_pred = _canonicalize_y(np.array(model_mod.predict(model, X_train)))
    train_nrmse = _nrmse(Y_train, Y_train_pred)

    print(f"\nTrain NRMSE={train_nrmse:.6f}  |  Val overall: NRMSE={val_nrmse:.6f}, R²={val_r2:.6f}")
    if len(val_per_nrmse) > 1:
        for k in val_per_nrmse:
            print(f"  {k}: NRMSE={val_per_nrmse[k]:.6f}, R²={val_per_r2[k]:.6f}")

    grad = _verify_gradients(model, X_val[0])
    if grad["ok"]:
        print("Gradient: OK")
    else:
        print(f"WARNING: model is not JAX-differentiable: {grad}")

    # Save
    info = {**(model_info or {}), **(train_info or {}),
            "val_nrmse": val_nrmse, "val_r2": val_r2, "train_nrmse": train_nrmse,
            "val_per_output_nrmse": val_per_nrmse, "val_per_output_r2": val_per_r2,
            "wall_time": wall, "gradient_ok": grad["ok"],
            "gradient_norm": grad.get("norm"),
            "n_train": X_train.shape[0], "n_val": X_val.shape[0],
            "d_in": d_in, "d_out": d_out,
            # training input hull -> the doctor's extrapolation check at eval time
            "input_bounds": {"min": X_train.min(axis=0).tolist(),
                             "max": X_train.max(axis=0).tolist()}}
    (out / "train_info.json").write_text(json.dumps(_json_safe(info), indent=2, default=str))

    metadata = {**(model_info or {}), **(train_info or {})}
    model_mod.save_model(model, metadata, str(out / "model"))
    print(f"Model saved to {out / 'model'}")
    return model, info


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def do_evaluate(data, config):
    out = Path(config.get("output_dir", "regression_run"))
    X_test, Y_test = data["X_test"], data["Y_test"]
    print(f"Test: {X_test.shape[0]} samples")

    model_dir = out / "model"
    if not model_dir.exists():
        print(f"ERROR: No saved model at {model_dir}. Run 'train' first.")
        sys.exit(1)

    importlib.reload(model_mod)
    model = model_mod.load_model(str(model_dir))

    Y_pred = _canonicalize_y(np.array(model_mod.predict(model, X_test)))
    if Y_pred.shape != Y_test.shape:
        raise ValueError(f"Prediction shape {Y_pred.shape} does not match target shape {Y_test.shape}")

    # Overall + per-output + confidence
    conf = _rmse_confidence(Y_test, Y_pred)
    nrmse_overall = _nrmse(Y_test, Y_pred)
    per_nrmse = _per_output_nrmse(Y_test, Y_pred)
    per_r2 = _per_output_r2(Y_test, Y_pred)
    r2 = _r_squared(Y_test, Y_pred)
    grad = _verify_gradients(model, X_test[0])

    is_multi_output = Y_test.ndim == 2 and Y_test.shape[1] > 1

    if is_multi_output:
        # For multi-output, per-output CIs are meaningful; overall CI is not
        # because overall NRMSE is mean-of-per-output, not pooled
        result = {"nrmse": nrmse_overall, "r2": r2,
                  "gradient_ok": grad["ok"], "n_test": X_test.shape[0],
                  "per_output_nrmse": per_nrmse, "per_output_r2": per_r2}
        print(f"\nTest results:")
        print(f"  NRMSE (mean of per-output): {nrmse_overall:.6f}")
        print(f"  R²:    {r2:.6f}")
    else:
        result = {**conf, "nrmse": nrmse_overall, "r2": r2,
                  "gradient_ok": grad["ok"], "n_test": X_test.shape[0],
                  "per_output_nrmse": per_nrmse, "per_output_r2": per_r2}
        print(f"\nTest results:")
        print(f"  NRMSE: {nrmse_overall:.6f}  CI [{conf['nrmse_ci'][0]:.6f}, {conf['nrmse_ci'][1]:.6f}]")
        print(f"  R²:    {r2:.6f}")
        print(f"  Precision: ±{conf['precision']:.1%}")

    if grad["ok"]:
        print("  Gradient: OK")
    else:
        print(f"  WARNING: model is not JAX-differentiable: {grad}")

    if len(per_nrmse) > 1:
        print(f"\n  Per-output:")
        for k in per_nrmse:
            print(f"    {k}: NRMSE={per_nrmse[k]:.6f}, R²={per_r2[k]:.6f}")
    # Richer failure-mode statistics for the metric doctor (bias, tails,
    # concentration, heteroscedasticity).
    result.update(_residual_stats(Y_test, Y_pred))

    (out / "eval_results.json").write_text(json.dumps(_json_safe(result), indent=2))

    hard_gate = _doctor_check(out, result, grad, config, X_test=X_test)
    if hard_gate:
        print("\nHARD GATE: stop and inspect predict()/load_model() before trusting "
              "this result (suspected simulator passthrough).")
        sys.exit(2)
    return result


def _doctor_check(out, result, grad, config, X_test=None):
    """Run the shared metric doctor on the eval metrics.

    Advisory by default (prints findings + writes doctor_report.json); returns
    True only when the one hard gate (passthrough) trips. The doctor is optional
    infrastructure — a missing copy must never break a real run.
    """
    doctor = _load_metric_doctor()
    if doctor is None:
        return False

    metrics = dict(result)
    if grad.get("norm") is not None:
        metrics["gradient_norm"] = grad["norm"]

    # In-sample reference (overfit/underfit) and training hull (extrapolation),
    # both from the train step's train_info.json.
    ti = {}
    ti_path = out / "train_info.json"
    if ti_path.exists():
        try:
            ti = json.loads(ti_path.read_text())
        except Exception:
            ti = {}
    for k in ("train_nrmse", "val_nrmse"):
        if ti.get(k) is not None:
            metrics.setdefault(k, ti[k])
    bounds = ti.get("input_bounds")
    if X_test is not None and bounds and "extrapolation_frac" not in metrics:
        margin = float(doctor.load_thresholds()
                       .get("extrapolation", {}).get("margin_frac", 0.05))
        metrics["extrapolation_frac"] = _extrapolation_frac(X_test, bounds, margin)

    # nRMSE history across evaluate calls -> plateau detection.
    hist_path = out / "nrmse_history.json"
    history = []
    if hist_path.exists():
        try:
            history = json.loads(hist_path.read_text())
        except Exception:
            history = []

    report = doctor.diagnose(
        metrics,
        threshold=config.get("nrmse_threshold"),
        history=history,
        output_type=config.get("output_type", "scalar"),
    )
    print("\n" + doctor.render_text(report))
    (out / "doctor_report.json").write_text(json.dumps(report, indent=2))

    cur = result.get("nrmse")
    if isinstance(cur, (int, float)) and np.isfinite(cur):
        history.append(float(cur))
        hist_path.write_text(json.dumps(history))

    return report["hard_gate_tripped"]


# ---------------------------------------------------------------------------
# Predict — warm-replay entry point: load saved model, write predictions.npy
# ---------------------------------------------------------------------------

def do_predict(data, config):
    """Load saved model and write predictions.npy. No metrics."""
    out = Path(config.get("output_dir", "regression_run"))
    X_test = data["X_test"]
    print(f"Predict: {X_test.shape[0]} samples")

    model_dir = out / "model"
    if not model_dir.exists():
        print(f"ERROR: No saved model at {model_dir}. Run 'train' first.")
        sys.exit(1)

    importlib.reload(model_mod)
    model = model_mod.load_model(str(model_dir))

    Y_pred = _canonicalize_y(np.array(model_mod.predict(model, X_test)))

    pred_path = Path("predictions.npy")
    np.save(str(pred_path), Y_pred)
    print(f"Wrote {pred_path.resolve()}  shape={Y_pred.shape}")
    return Y_pred


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regression: train, evaluate, predict.")
    parser.add_argument("command", choices=["train", "evaluate", "predict", "reset"])
    parser.add_argument("--data", default=None, help="Python module with 'data' dict (not needed for reset)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Case pass nRMSE threshold (feeds the metric doctor).")
    parser.add_argument("--output-type", default=None,
                        choices=["scalar", "curve", "grid_field", "field"],
                        help="Output structure (tailors the doctor's escalation advice).")

    args = parser.parse_args()

    config = {}
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            print(f"ERROR: --config file not found: {cfg_path}")
            sys.exit(1)
        try:
            config = json.loads(cfg_path.read_text())
        except Exception as e:
            print(f"ERROR: Failed to parse --config {cfg_path}: {e}")
            sys.exit(1)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.threshold is not None:
        config["nrmse_threshold"] = args.threshold
    if args.output_type:
        config["output_type"] = args.output_type

    if args.command == "reset":
        out = Path(config.get("output_dir", "regression_run"))
        if out.exists():
            shutil.rmtree(str(out))
            print(f"Cleared {out}")
        sys.exit(0)

    if not args.data:
        print("ERROR: --data is required for train/evaluate/predict")
        sys.exit(1)

    sys.path.insert(0, ".")
    data_mod = importlib.import_module(args.data)
    data = load_data(data_mod, command=args.command)

    if args.command == "train":
        do_train(data, config)
    elif args.command == "evaluate":
        do_evaluate(data, config)
    elif args.command == "predict":
        do_predict(data, config)
