"""Dimensionality reduction — two paths:

PATH 1: PCA (deterministic, no agent involvement)
    python run.py --data data_def pca                    # fit PCA at default 95% variance
    python run.py --data data_def pca --variance 0.99   # fit PCA at 99% variance

    Fully scripted. Computes SVD, keeps r components, reports NRMSE.
    If NRMSE is high, first increase rank/variance target. If error plateaus at high rank, collect more data or try VAE.

PATH 2: VAE (agent-driven, Karpathy-style iteration)
    python run.py --data data_def vae-train    # train VAE (agent edits reducer.py)
    python run.py --data data_def vae-train    # retrain after editing (free if data exists)

    Agent designs encoder/decoder in reducer.py, iterates on architecture.

Usage:
    python run.py --data <module> pca [--variance 0.95] [--output-dir reduction_run]
    python run.py --data <module> vae-train [--output-dir reduction_run]
    python run.py --data <module> reset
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

try:
    from prepare import (
        DataSpec, reconstruction_nrmse, explained_variance_ratio,
        compute_field_scales, normalize_fields, denormalize_fields,
        per_field_nrmse,
    )
    from pca import fit_pca, encode_pca, decode_pca, save_pca
    import dr_manifest
except ImportError:
    from .prepare import (
        DataSpec, reconstruction_nrmse, explained_variance_ratio,
        compute_field_scales, normalize_fields, denormalize_fields,
        per_field_nrmse,
    )
    from .pca import fit_pca, encode_pca, decode_pca, save_pca
    from . import dr_manifest


DEFAULT_CONFIG = {
    "seed": 42,
    "variance_target": 0.95,
    "val_fraction": 0.2,
    "output_dir": "reduction_run",
}


def load_config(path):
    config = dict(DEFAULT_CONFIG)
    if path and Path(path).exists():
        config.update(json.loads(Path(path).read_text()))
    return config


def resolve_indices(Y, data_spec, config):
    """Return (train_idx, val_idx, test_idx). test_idx may be None.

    Precedence:
      1. Explicit index files (config or data_spec train/val/test_indices_path)
      2. DataSpec.split_indices() — populated when from_surrogate is set
      3. Auto-split into train/val using val_fraction (seeded)
    """
    n = Y.shape[0]
    train_p = config.get("train_indices_path") or data_spec.train_indices_path
    val_p = config.get("val_indices_path") or data_spec.val_indices_path
    test_p = config.get("test_indices_path") or data_spec.test_indices_path

    if train_p or val_p or test_p:
        if not (train_p and val_p):
            raise ValueError(
                "External splits require both train_indices_path and "
                "val_indices_path (test_indices_path optional)."
            )
        train_idx = np.load(train_p).astype(int)
        val_idx = np.load(val_p).astype(int)
        test_idx = np.load(test_p).astype(int) if test_p else None
        for name, idx in (("train", train_idx), ("val", val_idx),
                          ("test", test_idx) if test_idx is not None else (None, None)):
            if name is None:
                continue
            if idx.min() < 0 or idx.max() >= n:
                raise ValueError(f"{name} indices out of range for Y of length {n}")
        return train_idx, val_idx, test_idx

    splits = data_spec.split_indices() if hasattr(data_spec, "split_indices") else None
    if splits is not None:
        return splits

    if n < 2:
        raise ValueError(f"Need at least 2 samples for train/val split, got {n}")
    rng = np.random.default_rng(config["seed"])
    idx = rng.permutation(n)
    n_val = max(int(n * config["val_fraction"]), 1)
    if n - n_val < 2:
        raise ValueError(f"Split leaves fewer than 2 training samples (n={n}, val={n_val}). Need more data.")
    return idx[n_val:], idx[:n_val], None


def _load_upstream_X(data_spec):
    """Return {split_name: X_array} for splits whose X.npy lives upstream.

    When data_spec.from_surrogate is set, the upstream surrogate-modeling
    workspace already has data_<split>/X.npy. Mirror them so the DR output
    is itself a nested workspace (X.npy + Y_<output>.npy + meta.json) that
    a downstream skill can consume via the same `from_surrogate` directive.

    Returns {} when no upstream X is available (raw-Y mode).
    """
    if not data_spec.from_surrogate:
        return {}
    root = Path(data_spec.from_surrogate)
    out = {}
    for split, dirname in (("train", "data_train"),
                           ("val", "data_val"),
                           ("test", "data_test")):
        x_path = root / dirname / "X.npy"
        if x_path.exists():
            out[split] = np.load(x_path)
    return out


def _write_split_dir(out_dir, split_name, X_arr, Z_arr, output_name):
    """Write one data_<split>/ in the surrogate-modeling layout."""
    split_dir = out_dir / f"data_{split_name}"
    split_dir.mkdir(parents=True, exist_ok=True)
    if X_arr is not None:
        np.save(split_dir / "X.npy", X_arr)
    np.save(split_dir / f"Y_{output_name}.npy", np.array(Z_arr))
    meta = {
        "n_samples": int(Z_arr.shape[0]),
        "input_dim": int(X_arr.shape[1]) if X_arr is not None else None,
        "outputs": {output_name: list(Z_arr.shape[1:])},
        "iteration": 0,
        "wall_time": 0.0,
    }
    (split_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_state(out):
    f = out / "run_state.json"
    return json.loads(f.read_text()) if f.exists() else {"iteration": 0, "history": []}


def save_state(out, state):
    (out / "run_state.json").write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# PCA path — fully deterministic
# ---------------------------------------------------------------------------

def do_pca(data_spec, config):
    """Fit PCA. No iteration, no agent input. One call, done."""
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    data_spec.to_json(out / "data_spec.json")

    Y = data_spec.load()
    train_idx, val_idx, test_idx = resolve_indices(Y, data_spec, config)
    Y_train, Y_val = Y[train_idx], Y[val_idx]
    Y_test = Y[test_idx] if test_idx is not None else None

    print(f"\n{'='*60}")
    print(f"PCA | variance target = {config['variance_target']}")
    print(f"{'='*60}")
    test_msg = f", {Y_test.shape[0]} test" if Y_test is not None else ""
    print(f"Data: {Y.shape} ({Y_train.shape[0]} train, {Y_val.shape[0]} val{test_msg})")

    pca = fit_pca(
        Y_train,
        variance_target=config["variance_target"],
        n_fields=data_spec.n_fields,
        field_sizes=data_spec.field_sizes,
    )

    # Compute report metrics inline
    Y_train_rec = np.array(decode_pca(pca, encode_pca(pca, Y_train)))
    Y_val_rec = np.array(decode_pca(pca, encode_pca(pca, Y_val)))
    train_nrmse = reconstruction_nrmse(
        Y_train.reshape(Y_train.shape[0], -1),
        Y_train_rec.reshape(Y_train_rec.shape[0], -1),
    )
    val_nrmse_val = reconstruction_nrmse(
        Y_val.reshape(Y_val.shape[0], -1),
        Y_val_rec.reshape(Y_val_rec.shape[0], -1),
    )
    train_ev = explained_variance_ratio(
        Y_train.reshape(Y_train.shape[0], -1),
        Y_train_rec.reshape(Y_train_rec.shape[0], -1),
    )
    val_ev = explained_variance_ratio(
        Y_val.reshape(Y_val.shape[0], -1),
        Y_val_rec.reshape(Y_val_rec.shape[0], -1),
    )
    test_nrmse_val = None
    Y_test_rec = None
    if Y_test is not None:
        Y_test_rec = np.array(decode_pca(pca, encode_pca(pca, Y_test)))
        test_nrmse_val = reconstruction_nrmse(
            Y_test.reshape(Y_test.shape[0], -1),
            Y_test_rec.reshape(Y_test_rec.shape[0], -1),
        )

    result = {
        "method": "PCA",
        "rank": pca.rank,
        "explained_variance": pca.explained_variance,
        "train_nrmse": train_nrmse,
        "val_nrmse": val_nrmse_val,
        "test_nrmse": test_nrmse_val,
        "train_explained_var": train_ev,
        "val_explained_var": val_ev,
        "n_fields": pca.n_fields,
        "split": {
            "seed": config["seed"],
            "val_fraction": config["val_fraction"],
            "n_total": Y.shape[0],
            "n_train": Y_train.shape[0],
            "n_val": Y_val.shape[0],
            "n_test": int(Y_test.shape[0]) if Y_test is not None else 0,
            "external_indices": bool(test_idx is not None or
                                     (data_spec.train_indices_path is not None)),
        },
    }
    if pca.component_scales is not None:
        result["field_scales_range"] = [
            float(pca.component_scales.min()),
            float(pca.component_scales.max()),
        ]

    if data_spec.n_fields > 1:
        result["per_field_train_nrmse"] = per_field_nrmse(
            Y_train.reshape(Y_train.shape[0], -1), Y_train_rec.reshape(Y_train_rec.shape[0], -1),
            data_spec.n_fields, data_spec.field_sizes)
        result["per_field_val_nrmse"] = per_field_nrmse(
            Y_val.reshape(Y_val.shape[0], -1), Y_val_rec.reshape(Y_val_rec.shape[0], -1),
            data_spec.n_fields, data_spec.field_sizes)
        if Y_test is not None:
            result["per_field_test_nrmse"] = per_field_nrmse(
                Y_test.reshape(Y_test.shape[0], -1), Y_test_rec.reshape(Y_test_rec.shape[0], -1),
                data_spec.n_fields, data_spec.field_sizes)

    # Save PCA model state
    save_pca(pca, str(out / "pca"))

    # Encode each split
    Z_train = np.array(encode_pca(pca, Y_train))
    Z_val = np.array(encode_pca(pca, Y_val))
    Z_test = np.array(encode_pca(pca, Y_test)) if Y_test is not None else None

    # Output name for the reduced field: prefer data_spec.output (set when
    # from_surrogate is in play), else fall back to "z".
    output_name = data_spec.output or "z"

    # Mirror X.npy from the upstream surrogate-modeling workspace (if any) so
    # the DR run dir is itself a surrogate-modeling-layout workspace.
    X_by_split = _load_upstream_X(data_spec)

    splits_written = []
    _write_split_dir(out, "train", X_by_split.get("train"), Z_train, output_name)
    splits_written.append("train")
    _write_split_dir(out, "val", X_by_split.get("val"), Z_val, output_name)
    splits_written.append("val")
    if Z_test is not None:
        _write_split_dir(out, "test", X_by_split.get("test"), Z_test, output_name)
        splits_written.append("test")

    (out / "report.json").write_text(json.dumps(result, indent=2))

    dr_manifest.write(
        out, method="pca", rank=pca.rank,
        feature_shape=pca.feature_shape,
        n_fields=data_spec.n_fields, field_sizes=data_spec.field_sizes,
        output_name=output_name,
        splits=splits_written,
        decoder={"kind": "pca", "path": "pca",
                 "load_fn": "pca.load_pca", "decode_fn": "pca.decode_pca"},
        reconstruction={"train_nrmse": train_nrmse,
                        "val_nrmse": val_nrmse_val,
                        "test_nrmse": test_nrmse_val},
        source={"data_path": data_spec.data_path,
                "from_surrogate": data_spec.from_surrogate,
                "data_spec": "data_spec.json",
                "report": "report.json"},
    )
    dr_manifest.write_pca_decode_companion(out, str(Path(__file__).resolve().parent))

    val_nrmse = result.get("val_nrmse", 0.0)
    print(f"\nReconstruction NRMSE (val): {val_nrmse:.6f}")
    print(f"This is the accuracy floor for any model using this PCA basis.")

    # Basis diagnosis via the shared DR doctor (advisory; DR has no hard gate).
    # The doctor replaces the old hardcoded ">0.01" menu with structured,
    # threshold-driven findings: recon_floor, generalization gap, rank inflation,
    # per-field imbalance.
    try:
        try:
            import dr_doctor
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import dr_doctor
        dr_metrics = {**result, "n_train": result.get("split", {}).get("n_train")}
        dr_report = dr_doctor.diagnose_dr(dr_metrics)
        print("\n" + dr_doctor.render_text(dr_report))
        (out / "dr_doctor_report.json").write_text(json.dumps(dr_report, indent=2))
    except Exception as e:  # the doctor is advisory — never break a real run
        print(f"(DR metric doctor skipped: {e})")

    print(f"\nSaved to {out}/")
    print(f"  data_train/, data_val/" +
          (", data_test/" if Y_test is not None else "") +
          f"  — X.npy + Y_{output_name}.npy + meta.json per split (consumed via `from_surrogate`)")
    print(f"  dr_manifest.json — decoder pointer + reconstruction metrics")
    print(f"  decode.py        — `from decode import decode; Y = decode(Z)`")
    return result


# ---------------------------------------------------------------------------
# VAE path — agent-driven iteration
# ---------------------------------------------------------------------------

def do_vae_train(data_spec, config):
    """Train VAE. Agent edits reducer.py between calls."""
    try:
        import reducer as vae_mod
    except ImportError:
        from . import reducer as vae_mod

    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    data_spec.to_json(out / "data_spec.json")

    state = load_state(out)
    iteration = state["iteration"]

    Y = data_spec.load()
    # Outer split: train (fit) vs val (reconstruction-floor reporting).
    train_idx, val_idx, test_idx = resolve_indices(Y, data_spec, config)
    Y_train, Y_val = Y[train_idx], Y[val_idx]
    Y_test = Y[test_idx] if test_idx is not None else None

    print(f"\n{'='*60}")
    print(f"VAE TRAIN | iteration {iteration}")
    print(f"{'='*60}")
    test_msg = f", {Y_test.shape[0]} test" if Y_test is not None else ""
    print(f"Data: {Y.shape} ({Y_train.shape[0]} train, {Y_val.shape[0]} val{test_msg})")

    # Flatten
    Y_train_flat = Y_train.reshape(Y_train.shape[0], -1)
    Y_val_flat = Y_val.reshape(Y_val.shape[0], -1)
    Y_test_flat = Y_test.reshape(Y_test.shape[0], -1) if Y_test is not None else None

    # Inner split (used by the VAE itself for early stopping during training).
    n_train_full = Y_train_flat.shape[0]
    n_vae_val = max(int(n_train_full * 0.15), 1)
    Y_vae_val = Y_train_flat[:n_vae_val]
    Y_vae_train = Y_train_flat[n_vae_val:]

    print(f"  Split: total={Y.shape[0]}, train_full={n_train_full}, "
          f"vae_train={Y_vae_train.shape[0]}, vae_val={Y_vae_val.shape[0]}, val={Y_val_flat.shape[0]}")
    if Y_vae_train.shape[0] < 2:
        print(f"ERROR: VAE training set too small ({Y_vae_train.shape[0]} samples). Need more data.")
        sys.exit(1)

    # Normalize per field — fit on VAE training data only
    n_fields = data_spec.n_fields
    field_scales = None
    if n_fields > 1:
        field_scales = compute_field_scales(Y_vae_train, n_fields, data_spec.field_sizes)
        Y_vae_train = normalize_fields(Y_vae_train, field_scales)
        Y_vae_val = normalize_fields(Y_vae_val, field_scales)
        Y_val_flat = normalize_fields(Y_val_flat, field_scales)
        if Y_test_flat is not None:
            Y_test_flat = normalize_fields(Y_test_flat, field_scales)
        print(f"  Normalized {n_fields} fields on VAE train split "
              f"(scale range: {field_scales.min():.2e} to {field_scales.max():.2e})")

    importlib.reload(vae_mod)

    print("Creating VAE...")
    try:
        latent_dim = config.get("latent_dim", 10)
        feature_dim = Y_train_flat.shape[1]
        vae, vae_info = vae_mod.create_vae(latent_dim, (feature_dim,), config)
    except NotImplementedError as e:
        print(f"ERROR: {e}")
        print("Edit reducer.py first, then rerun 'python run.py --data ... vae-train'.")
        sys.exit(1)
    print(f"VAE: {vae_info}")

    print("Training...")
    t0 = time.time()
    try:
        vae, train_info = vae_mod.fit(vae, Y_vae_train, Y_vae_val, config)
    except NotImplementedError as e:
        print(f"ERROR: {e}")
        print("Edit reducer.py first, then rerun 'python run.py --data ... vae-train'.")
        sys.exit(1)
    wall = time.time() - t0

    # Evaluate reconstruction (in normalized space, then denormalize)
    print("Evaluating...")
    try:
        Z_val = vae_mod.encode(vae, Y_val_flat)
        Y_val_rec_norm = np.array(vae_mod.decode(vae, Z_val))
    except NotImplementedError as e:
        print(f"ERROR: {e}")
        print("Edit reducer.py first, then rerun 'python run.py --data ... vae-train'.")
        sys.exit(1)

    # Denormalize back to original scale for evaluation
    if field_scales is not None:
        Y_val_rec = denormalize_fields(Y_val_rec_norm, field_scales)
    else:
        Y_val_rec = Y_val_rec_norm

    val_nrmse = reconstruction_nrmse(Y_val.reshape(Y_val.shape[0], -1), Y_val_rec)
    val_ev = explained_variance_ratio(Y_val.reshape(Y_val.shape[0], -1), Y_val_rec)
    rank = Z_val.shape[1] if hasattr(Z_val, 'shape') and Z_val.ndim == 2 else latent_dim

    print(f"  Val NRMSE: {val_nrmse:.6f}")
    print(f"  Val explained var: {val_ev:.8f}")
    print(f"  Latent dim: {rank}")
    print(f"  Train time: {wall:.1f}s")

    # Gradient check — encode and decode must be JAX-differentiable
    print("Checking gradients...")
    grad_ok = False
    try:
        y_sample = jnp.array(Y_val_flat[0])
        z_sample = jnp.array(Z_val[0] if isinstance(Z_val, np.ndarray) else np.array(Z_val[0]))

        # Test encode gradient
        enc_grad = jax.grad(lambda y: jnp.sum(
            jnp.array(vae_mod.encode(vae, y[None, :])) ** 2
        ))(y_sample)

        # Test decode gradient
        dec_grad = jax.grad(lambda z: jnp.sum(
            jnp.array(vae_mod.decode(vae, z[None, :])) ** 2
        ))(z_sample)

        enc_finite = bool(np.all(np.isfinite(np.array(enc_grad))))
        dec_finite = bool(np.all(np.isfinite(np.array(dec_grad))))
        grad_ok = enc_finite and dec_finite
        print(f"  Encode gradient: {'OK' if enc_finite else 'FAIL'} "
              f"(norm={float(jnp.linalg.norm(enc_grad)):.4f})")
        print(f"  Decode gradient: {'OK' if dec_finite else 'FAIL'} "
              f"(norm={float(jnp.linalg.norm(dec_grad)):.4f})")
    except Exception as e:
        print(f"  Gradient check FAILED: {e}")
        print("  encode/decode must return JAX arrays (not numpy) for gradients to work.")

    if not grad_ok:
        print("\n  WARNING: Gradients don't work. The surrogate won't be differentiable.")
        print("  Make sure encode() and decode() return JAX arrays, not numpy.")

    # Save
    result = {
        "iteration": iteration, "method": "VAE",
        "latent_dim": rank, "val_nrmse": val_nrmse,
        "val_explained_var": val_ev, "wall_time": wall,
        "gradients_ok": grad_ok,
        **(vae_info or {}), **(train_info or {}),
        "split": {
            "seed": config["seed"],
            "val_fraction": config["val_fraction"],
            "vae_internal_val_fraction": 0.15,
            "n_total": Y.shape[0],
            "n_train_full": n_train_full,
            "n_vae_train": Y_vae_train.shape[0],
            "n_vae_val": Y_vae_val.shape[0],
            "n_val": Y_val_flat.shape[0],
        },
    }
    if n_fields > 1 and field_scales is not None:
        result["per_field_val_nrmse"] = per_field_nrmse(
            Y_val.reshape(Y_val.shape[0], -1), Y_val_rec,
            n_fields, data_spec.field_sizes)
    (out / f"vae_result_iter{iteration:03d}.json").write_text(
        json.dumps(result, indent=2, default=str))

    state["iteration"] = iteration + 1
    state["history"].append({
        "iteration": iteration, "method": "VAE",
        "latent_dim": rank, "val_nrmse": val_nrmse,
    })
    save_state(out, state)

    # Save model and field scales
    final_dir = out / "final"
    final_dir.mkdir(exist_ok=True)
    try:
        vae_mod.save_vae(vae, vae_info, str(final_dir / "vae"))
    except NotImplementedError:
        print("WARNING: save_vae() not implemented.")
    if field_scales is not None:
        np.save(str(final_dir / "field_scales.npy"), field_scales)
        print(f"  Saved field_scales.npy (needed for denormalization at inference)")
    Y_train_for_encode = Y_train_flat
    if field_scales is not None:
        Y_train_for_encode = normalize_fields(Y_train_for_encode, field_scales)
    Z_train = vae_mod.encode(vae, Y_train_for_encode)
    np.save(str(final_dir / "vae_train_indices.npy"), train_idx[n_vae_val:])
    np.save(str(final_dir / "vae_val_indices.npy"), train_idx[:n_vae_val])

    test_nrmse_val = None
    Z_test = None
    if Y_test_flat is not None:
        Z_test = vae_mod.encode(vae, Y_test_flat)
        Y_test_rec_norm = np.array(vae_mod.decode(vae, Z_test))
        Y_test_rec = (denormalize_fields(Y_test_rec_norm, field_scales)
                      if field_scales is not None else Y_test_rec_norm)
        test_nrmse_val = reconstruction_nrmse(
            Y_test.reshape(Y_test.shape[0], -1), Y_test_rec)

    # Write nested per-split layout (surrogate-modeling format), mirroring X
    # from upstream when available so downstream skills consume this run
    # via the same `from_surrogate` directive.
    output_name = data_spec.output or "z"
    X_by_split = _load_upstream_X(data_spec)

    splits_written = []
    _write_split_dir(out, "train", X_by_split.get("train"), np.array(Z_train), output_name)
    splits_written.append("train")
    _write_split_dir(out, "val", X_by_split.get("val"), np.array(Z_val), output_name)
    splits_written.append("val")
    if Z_test is not None:
        _write_split_dir(out, "test", X_by_split.get("test"), np.array(Z_test), output_name)
        splits_written.append("test")

    dr_manifest.write(
        out, method="vae", rank=rank,
        feature_shape=tuple(Y.shape[1:]),
        n_fields=data_spec.n_fields, field_sizes=data_spec.field_sizes,
        output_name=output_name,
        splits=splits_written,
        decoder={"kind": "vae", "path": "final/vae",
                 "load_fn": "reducer.load_vae", "decode_fn": "reducer.decode"},
        reconstruction={"val_nrmse": val_nrmse, "test_nrmse": test_nrmse_val},
        source={"data_path": data_spec.data_path,
                "from_surrogate": data_spec.from_surrogate,
                "data_spec": "data_spec.json"},
    )

    print(f"\nNext: edit reducer.py to improve, then run vae-train again.")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dimensionality reduction: PCA (deterministic) or VAE (iterative).")
    parser.add_argument("command", choices=["pca", "vae-train", "reset"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--variance", type=float, default=None,
                        help="PCA variance target (default 0.95)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-indices", default=None,
                        help="Optional .npy of int indices into the loaded Y. "
                             "If set, --val-indices is required and the run "
                             "skips its internal auto-split.")
    parser.add_argument("--val-indices", default=None)
    parser.add_argument("--test-indices", default=None,
                        help="Optional. When given, Z_test + test_indices are "
                             "written and the manifest covers all three splits.")

    args = parser.parse_args()

    sys.path.insert(0, ".")
    mod = importlib.import_module(args.data)
    data_spec = mod.data_spec

    config = load_config(args.config)
    if args.variance:
        config["variance_target"] = args.variance
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.train_indices:
        config["train_indices_path"] = args.train_indices
    if args.val_indices:
        config["val_indices_path"] = args.val_indices
    if args.test_indices:
        config["test_indices_path"] = args.test_indices

    if args.command == "reset":
        out = Path(config["output_dir"])
        if out.exists():
            shutil.rmtree(str(out))
            print(f"Cleared {out}")
        sys.exit(0)
    elif args.command == "pca":
        do_pca(data_spec, config)
        sys.exit(0)
    elif args.command == "vae-train":
        do_vae_train(data_spec, config)
        sys.exit(0)
