"""PCA — fully deterministic, no agent involvement.

One correct implementation:
  1. Center the data
  2. SVD
  3. Scan ranks, find smallest that meets target NRMSE on validation set
  4. Save PCA, coefficients, gradient check, report

Usage:
    from pca import fit_pca, encode_pca, decode_pca, save_pca, load_pca

Command line (does everything):
    python pca.py --data train.npy --val-data val.npy --target-nrmse 0.01 --output-dir pca_run
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

try:
    from prepare import compute_field_scales
    import dr_manifest
except ImportError:
    from .prepare import compute_field_scales
    from . import dr_manifest


# ---------------------------------------------------------------------------
# PCA data structure
# ---------------------------------------------------------------------------

@dataclass
class PCAResult:
    """Fitted PCA. Everything needed for encode/decode."""
    mean: np.ndarray              # (p,) training mean
    basis: np.ndarray             # (r, p) top-r right singular vectors
    singular_values: np.ndarray   # (r,) corresponding singular values
    all_singular_values: np.ndarray  # (min(n,p),) full spectrum
    rank: int
    explained_variance: float     # fraction of variance captured at this rank
    feature_shape: tuple          # original per-sample shape

    # Component normalization (for multi-component fields)
    n_fields: int = 1         # number of physical field components
    component_scales: np.ndarray = None  # (p,) per-feature scale factors

    # JAX arrays (lazily created)
    _mean_jax: object = None
    _basis_jax: object = None
    _scales_jax: object = None

    def _ensure_jax(self):
        if self._mean_jax is None:
            self._mean_jax = jnp.array(self.mean)
            self._basis_jax = jnp.array(self.basis)
            if self.component_scales is not None:
                self._scales_jax = jnp.array(self.component_scales)
            else:
                self._scales_jax = None


# ---------------------------------------------------------------------------
# Core operations (JAX-differentiable)
# ---------------------------------------------------------------------------

def _svd_direct(Y_centered):
    """Standard SVD. Use when n × p fits comfortably in memory."""
    _, S, Vt = np.linalg.svd(Y_centered, full_matrices=False)
    return S, Vt


def _svd_snapshots(Y_centered):
    """Method of snapshots (Sirovich 1987). Use when p >> n.

    Instead of the p × p covariance, compute the n × n Gram matrix:
        G = Y @ Y.T    (n × n — small when n << p)
    Eigendecompose G to get U and eigenvalues, then recover V from U.

    Gives exact same result as full SVD, but costs O(n²p + n³) instead
    of O(np min(n,p)). When p >> n, this is much cheaper.
    """
    n = Y_centered.shape[0]
    # Gram matrix (n × n)
    G = Y_centered @ Y_centered.T

    # Eigendecompose (symmetric, so use eigh — stable and sorted ascending)
    eigenvalues, U = np.linalg.eigh(G)

    # Reverse to descending order
    eigenvalues = eigenvalues[::-1]
    U = U[:, ::-1]

    # Drop negative eigenvalues (numerical noise)
    pos = eigenvalues > 1e-30
    if not np.any(pos):
        # All eigenvalues are zero — constant data
        return np.array([]), np.empty((0, Y_centered.shape[1]))
    eigenvalues = eigenvalues[pos]
    U = U[:, pos]

    # Singular values
    S = np.sqrt(eigenvalues)

    # Recover right singular vectors: V_i = (1/s_i) Y.T @ u_i
    Vt = (U / S[np.newaxis, :]).T @ Y_centered  # (r, p)

    # Normalize rows of Vt (should be unit norm, but enforce numerically)
    norms = np.linalg.norm(Vt, axis=1, keepdims=True)
    norms = np.where(norms < 1e-30, 1.0, norms)
    Vt = Vt / norms

    return S, Vt


def fit_pca(Y_train, variance_target=0.95, method="auto", n_fields=1, field_sizes=None):
    """Fit PCA. Returns PCAResult with full spectrum (for rank scanning).

    Args:
        Y_train: (n, *feature_shape) training data.
        variance_target: fraction of variance to capture.
        method: "auto" (pick based on n vs p), "direct" (standard SVD),
                or "snapshots" (method of snapshots for p >> n).
        n_fields: number of physical field components in the data.
            If > 1, each component is normalized to unit variance before
            PCA so that fields with different units (velocity in m/s,
            pressure in Pa, displacement in m) contribute equally.
            Set to 1 (default) for single-component data.
        field_sizes: optional list of ints, size of each field's contiguous
            block in the flat vector. Fields must be laid out as
            [field_0][field_1]...; interleaved layouts must be reordered first.
            If None and n_fields > 1, assumes equal-sized fields.
    """
    feature_shape = Y_train.shape[1:]
    Y_flat = Y_train.reshape(Y_train.shape[0], -1).astype(np.float64)
    n, p = Y_flat.shape

    mean = Y_flat.mean(axis=0)
    Y_centered = Y_flat - mean

    # Normalize per component if multiple physical fields
    component_scales = None
    if n_fields > 1:
        component_scales = compute_field_scales(Y_flat, n_fields, field_sizes)
        Y_centered = Y_centered / component_scales
        print(f"  PCA: normalized {n_fields} components "
              f"(scale range: {component_scales.min():.2e} to {component_scales.max():.2e})")

    # Choose algorithm
    if method == "auto":
        method = "snapshots" if p > 4 * n else "direct"

    if method == "snapshots":
        S, Vt = _svd_snapshots(Y_centered)
        print(f"  PCA: method of snapshots (n={n}, p={p})")
    else:
        S, Vt = _svd_direct(Y_centered)
        print(f"  PCA: direct SVD (n={n}, p={p})")

    # Unified constant-data guard
    if S.size == 0 or np.sum(S**2) < 1e-30:
        return PCAResult(
            mean=mean, basis=np.empty((0, p)), singular_values=np.array([]),
            all_singular_values=np.array([]), rank=0,
            explained_variance=1.0, feature_shape=feature_shape,
            n_fields=n_fields, component_scales=component_scales,
        )

    cumvar = np.cumsum(S ** 2)
    total_var = cumvar[-1]
    if total_var < 1e-30:
        rank = 1
    else:
        ratios = cumvar / total_var
        rank = int(np.searchsorted(ratios, variance_target)) + 1
        rank = min(rank, len(S))

    explained = float(cumvar[rank - 1] / total_var) if total_var > 0 else 1.0

    return PCAResult(
        mean=mean, basis=Vt[:rank], singular_values=S[:rank],
        all_singular_values=S, rank=rank,
        explained_variance=explained, feature_shape=feature_shape,
        n_fields=n_fields, component_scales=component_scales,
    )


def encode_pca(pca, Y):
    """Encode to PCA coefficients. JAX-differentiable."""
    pca._ensure_jax()
    Y_flat = jnp.array(Y.reshape(Y.shape[0], -1))
    centered = Y_flat - pca._mean_jax
    if pca._scales_jax is not None:
        centered = centered / pca._scales_jax
    return centered @ pca._basis_jax.T


def decode_pca(pca, Z):
    """Decode from PCA coefficients. JAX-differentiable."""
    pca._ensure_jax()
    Y_normalized = Z @ pca._basis_jax
    if pca._scales_jax is not None:
        Y_normalized = Y_normalized * pca._scales_jax
    Y_flat = Y_normalized + pca._mean_jax
    return Y_flat.reshape(Z.shape[0], *pca.feature_shape)


def refit_at_rank(pca, rank):
    """Return a new PCAResult at a different rank (no recomputation).

    Only works if rank <= pca.rank. To get a higher rank, call
    fit_pca(Y_train, variance_target=1.0) first to get the full basis.
    """
    if rank == 0:
        return PCAResult(
            mean=pca.mean, basis=np.empty((0, pca.mean.shape[0])),
            singular_values=np.array([]), all_singular_values=pca.all_singular_values,
            rank=0, explained_variance=1.0 if pca.all_singular_values.size == 0 else 0.0,
            feature_shape=pca.feature_shape, n_fields=pca.n_fields,
            component_scales=pca.component_scales,
        )
    if rank > pca.rank:
        raise ValueError(
            f"Cannot refit at rank {rank} — original PCA only has {pca.rank} components. "
            f"Call fit_pca(Y_train, variance_target=1.0) to get the full basis."
        )
    S = pca.all_singular_values
    cumvar = np.cumsum(S ** 2)
    total_var = cumvar[-1]
    explained = float(cumvar[rank - 1] / total_var) if total_var > 0 else 1.0
    return PCAResult(
        mean=pca.mean, basis=pca.basis[:rank],
        singular_values=S[:rank], all_singular_values=S,
        rank=rank, explained_variance=explained,
        feature_shape=pca.feature_shape,
        n_fields=pca.n_fields,
        component_scales=pca.component_scales,
    )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_pca(pca, path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    np.save(p / "mean.npy", pca.mean)
    np.save(p / "basis.npy", pca.basis)
    np.save(p / "singular_values.npy", pca.singular_values)
    np.save(p / "all_singular_values.npy", pca.all_singular_values)
    if pca.component_scales is not None:
        np.save(p / "component_scales.npy", pca.component_scales)
    (p / "info.json").write_text(json.dumps({
        "rank": pca.rank,
        "explained_variance": pca.explained_variance,
        "feature_shape": list(pca.feature_shape),
        "n_fields": pca.n_fields,
    }, indent=2))


def load_pca(path):
    p = Path(path)
    info = json.loads((p / "info.json").read_text())
    all_sv = np.load(p / "all_singular_values.npy") if (p / "all_singular_values.npy").exists() \
        else np.load(p / "singular_values.npy")
    scales = np.load(p / "component_scales.npy") if (p / "component_scales.npy").exists() else None
    return PCAResult(
        mean=np.load(p / "mean.npy"),
        basis=np.load(p / "basis.npy"),
        singular_values=np.load(p / "singular_values.npy"),
        all_singular_values=all_sv,
        rank=info["rank"],
        explained_variance=info["explained_variance"],
        feature_shape=tuple(info["feature_shape"]),
        n_fields=info.get("n_fields", 1),
        component_scales=scales,
    )


# ---------------------------------------------------------------------------
# Rank scanning — find smallest rank meeting target NRMSE
# ---------------------------------------------------------------------------

def _nrmse(Y_true, Y_rec):
    rmse = float(np.sqrt(np.mean((Y_true - Y_rec) ** 2)))
    std = float(np.std(Y_true))
    return rmse / std if std > 1e-12 else (0.0 if rmse < 1e-12 else float("inf"))


def scan_ranks(pca_full, Y_train, Y_val, max_rank=None):
    """Evaluate reconstruction at every rank from 1 to max_rank.

    Returns list of dicts with rank, train_nrmse, val_nrmse,
    explained_variance, cumulative_variance.
    """
    if pca_full.rank == 0 or pca_full.all_singular_values.size == 0:
        return []

    S = pca_full.all_singular_values
    cumvar = np.cumsum(S ** 2)
    total_var = cumvar[-1]
    mean = pca_full.mean

    # Precompute all projections once
    Y_train_flat = Y_train.reshape(Y_train.shape[0], -1) - mean
    Y_val_flat = Y_val.reshape(Y_val.shape[0], -1) - mean

    # Apply field normalization if present (must match what fit_pca does)
    if pca_full.component_scales is not None:
        Y_train_flat = Y_train_flat / pca_full.component_scales
        Y_val_flat = Y_val_flat / pca_full.component_scales

    Vt = pca_full.basis  # already fit at variance_target=1.0

    Z_train_full = Y_train_flat @ Vt.T
    Z_val_full = Y_val_flat @ Vt.T

    if max_rank is None:
        max_rank = Vt.shape[0]
    max_rank = min(max_rank, Vt.shape[0])

    results = []
    ev_ratios = (S ** 2) / total_var if total_var > 0 else np.zeros_like(S)

    for r in range(1, max_rank + 1):
        basis_r = Vt[:r]
        rec_train = Z_train_full[:, :r] @ basis_r
        rec_val = Z_val_full[:, :r] @ basis_r
        # Denormalize if multi-field normalization was applied
        if pca_full.component_scales is not None:
            rec_train = rec_train * pca_full.component_scales
            rec_val = rec_val * pca_full.component_scales
        rec_train = rec_train + mean
        rec_val = rec_val + mean
        results.append({
            "rank": r,
            "train_nrmse": _nrmse(Y_train.reshape(Y_train.shape[0], -1), rec_train),
            "val_nrmse": _nrmse(Y_val.reshape(Y_val.shape[0], -1), rec_val),
            "component_variance": float(ev_ratios[r - 1]),
            "cumulative_variance": float(cumvar[r - 1] / total_var) if total_var > 0 else 1.0,
        })
    return results


def select_rank(scan_results, target_nrmse):
    """Smallest rank where val NRMSE <= target. Returns rank or max if none."""
    if not scan_results:
        return 0
    for r in scan_results:
        if r["val_nrmse"] <= target_nrmse:
            return r["rank"]
    return scan_results[-1]["rank"]


# ---------------------------------------------------------------------------
# Gradient verification
# ---------------------------------------------------------------------------

def verify_gradients(pca, Y_sample):
    """Check JAX autodiff works through encode and decode."""
    curve = jnp.array(Y_sample.ravel())

    encode_fn = jax.jit(lambda c: encode_pca(pca, c[None, :])[0])
    z = encode_fn(curve)

    decode_fn = jax.jit(lambda z: decode_pca(pca, z[None, :])[0])

    encode_grad = jax.grad(lambda c: jnp.sum(encode_fn(c) ** 2))(curve)
    decode_grad = jax.grad(lambda z: jnp.sum(decode_fn(z) ** 2))(z)

    return {
        "encode_output_shape": list(np.array(z).shape),
        "decode_output_shape": list(np.array(decode_fn(z)).shape),
        "encode_grad_finite": bool(np.all(np.isfinite(np.array(encode_grad)))),
        "decode_grad_finite": bool(np.all(np.isfinite(np.array(decode_grad)))),
        "encode_grad_norm": float(jnp.linalg.norm(encode_grad)),
        "decode_grad_norm": float(jnp.linalg.norm(decode_grad)),
    }


# ---------------------------------------------------------------------------
# CLI — does everything in one call
# ---------------------------------------------------------------------------

def _write_invocation(out_dir: "Path") -> None:
    """Persist the argv + cwd of this run so cold-replay can re-execute it."""
    import os, sys, json as _json
    inv = {
        "script": "pca.py",
        "argv": sys.argv[1:],
        "cwd": os.getcwd(),
    }
    (out_dir / "invocation.json").write_text(_json.dumps(inv, indent=2))


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="PCA: fit, scan ranks, select, save.")
    parser.add_argument("--data", required=True, help=".npy file (n, *dims)")
    parser.add_argument("--val-data", default=None, help=".npy validation file")
    parser.add_argument("--train-indices", default=None,
                        help=".npy file with integer indices for training samples")
    parser.add_argument("--val-indices", default=None,
                        help=".npy file with integer indices for validation samples")
    parser.add_argument("--test-indices", default=None,
                        help=".npy file with integer indices for held-out test samples (optional). "
                             "If given, data_test/ is also written. Test samples are not used for fitting or rank selection.")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="If no --val-data/--val-indices, split this fraction as validation")
    parser.add_argument("--target-nrmse", type=float, default=0.001,
                        help="Target reconstruction NRMSE (default 0.001)")
    parser.add_argument("--n-fields", type=int, default=1,
                        help="Number of physical fields (for normalization)")
    parser.add_argument("--field-sizes", default=None,
                        help="Comma-separated contiguous field block sizes (interleaved layouts must be reordered first)")
    parser.add_argument("--max-rank", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="pca_run")
    args = parser.parse_args()

    Y = np.load(args.data)
    print(f"Data: {Y.shape}")

    # Parse field sizes
    field_sizes = None
    if args.field_sizes:
        field_sizes = [int(x) for x in args.field_sizes.split(",")]

    # Split into train/val. Indices into the original Y are tracked so they can
    # be persisted to the manifest; downstream skills use them to align X.
    train_idx = None
    val_idx = None
    test_idx = None
    if args.train_indices and args.val_indices:
        train_idx = np.load(args.train_indices)
        val_idx = np.load(args.val_indices)
        Y_train = Y[train_idx]
        Y_val = Y[val_idx]
        print(f"Train: {Y_train.shape} (from indices), Val: {Y_val.shape} (from indices)")
    elif args.val_data:
        Y_train = Y
        Y_val = np.load(args.val_data)
        print(f"Train: {Y_train.shape}, Val: {Y_val.shape} (separate file)")
    else:
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(Y.shape[0])
        n_val = max(int(Y.shape[0] * args.val_fraction), 1)
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
        Y_val = Y[val_idx]
        Y_train = Y[train_idx]
        print(f"Train: {Y_train.shape}, Val: {Y_val.shape} (random split, seed={args.seed})")

    # Optional held-out test split (never used for fitting or rank selection)
    Y_test = None
    if args.test_indices:
        test_idx = np.load(args.test_indices)
        Y_test = Y[test_idx]
        print(f"Test:  {Y_test.shape} (from indices — held out)")

    if Y_train.shape[0] < 2:
        print(f"ERROR: Need at least 2 training samples, got {Y_train.shape[0]}")
        sys.exit(1)
    if Y_val.shape[0] < 1:
        print(f"ERROR: Need at least 1 validation sample, got {Y_val.shape[0]}")
        sys.exit(1)

    # Fit full PCA
    pca_full = fit_pca(Y_train, variance_target=1.0,
                       n_fields=args.n_fields, field_sizes=field_sizes)

    output_name = "z"

    def _write_split_dir(out_dir, split_name, Z_arr):
        split_dir = out_dir / f"data_{split_name}"
        split_dir.mkdir(parents=True, exist_ok=True)
        np.save(split_dir / f"Y_{output_name}.npy", Z_arr)
        meta = {
            "n_samples": int(Z_arr.shape[0]),
            "input_dim": None,
            "outputs": {output_name: list(Z_arr.shape[1:])},
            "iteration": 0,
            "wall_time": 0.0,
        }
        (split_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    if pca_full.rank == 0:
        print("Constant data detected — mean-only PCA (rank 0).")
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_invocation(out)
        save_pca(pca_full, str(out / "pca"))
        # Mean reconstruction
        mean_rec = np.tile(pca_full.mean, (Y_train.shape[0], 1))
        train_nrmse = _nrmse(Y_train.reshape(Y_train.shape[0], -1), mean_rec)
        mean_rec_val = np.tile(pca_full.mean, (Y_val.shape[0], 1))
        val_nrmse = _nrmse(Y_val.reshape(Y_val.shape[0], -1), mean_rec_val)
        # Rank-0 latents are shape (n, 0) — write the per-split dirs so the
        # output layout matches the nominal-rank case.
        _write_split_dir(out, "train", np.zeros((Y_train.shape[0], 0)))
        _write_split_dir(out, "val", np.zeros((Y_val.shape[0], 0)))
        splits_written = ["train", "val"]
        report = {
            "rank": 0, "target_nrmse": args.target_nrmse,
            "val_nrmse": val_nrmse, "train_nrmse": train_nrmse,
            "explained_variance": 1.0, "n_train": Y_train.shape[0],
            "n_val": Y_val.shape[0], "n_fields": args.n_fields,
            "feature_shape": list(pca_full.feature_shape),
            "target_met": val_nrmse <= args.target_nrmse,
            "rank_scan": [],
        }
        (out / "report.json").write_text(json.dumps(report, indent=2))
        dr_manifest.write(
            out, method="pca", rank=0,
            feature_shape=pca_full.feature_shape,
            n_fields=args.n_fields, field_sizes=field_sizes,
            output_name=output_name, splits=splits_written,
            decoder={"kind": "pca", "path": "pca",
                     "load_fn": "pca.load_pca", "decode_fn": "pca.decode_pca"},
            reconstruction={"train_nrmse": train_nrmse, "val_nrmse": val_nrmse},
            source={"data_path": args.data, "report": "report.json"},
        )
        print(f"Saved to {out}/")
        sys.exit(0)

    # Scan ranks
    max_rank = args.max_rank or min(50, pca_full.all_singular_values.shape[0])
    print(f"\nScanning ranks 1 to {max_rank}...")
    scan = scan_ranks(pca_full, Y_train, Y_val, max_rank=max_rank)

    # Print spectrum
    print(f"\n{'Rank':>5} {'Train NRMSE':>12} {'Val NRMSE':>12} {'Cum. Var':>10}")
    for r in scan:
        marker = " <-- selected" if r["val_nrmse"] <= args.target_nrmse and \
                 (r["rank"] == 1 or scan[r["rank"]-2]["val_nrmse"] > args.target_nrmse) else ""
        print(f"{r['rank']:5d} {r['train_nrmse']:12.6f} {r['val_nrmse']:12.6f} "
              f"{r['cumulative_variance']:10.6f}{marker}")

    # Select rank
    best_rank = select_rank(scan, args.target_nrmse)
    best = next(r for r in scan if r["rank"] == best_rank)
    print(f"\nSelected rank: {best_rank} (val NRMSE={best['val_nrmse']:.6f})")

    # Build PCA at selected rank
    pca = fit_pca(Y_train, variance_target=best["cumulative_variance"] + 1e-10,
                  n_fields=args.n_fields, field_sizes=field_sizes)
    if pca.rank != best_rank:
        # Force exact rank
        pca = PCAResult(
            mean=pca_full.mean,
            basis=pca_full.basis[:best_rank] if best_rank <= pca_full.rank
                  else fit_pca(Y_train, variance_target=1.0,
                               n_fields=args.n_fields, field_sizes=field_sizes).basis[:best_rank],
            singular_values=pca_full.all_singular_values[:best_rank],
            all_singular_values=pca_full.all_singular_values,
            rank=best_rank,
            explained_variance=best["cumulative_variance"],
            feature_shape=pca_full.feature_shape,
            n_fields=pca_full.n_fields,
            component_scales=pca_full.component_scales,
        )

    # Save
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_invocation(out)
    save_pca(pca, str(out / "pca"))

    # Compute PCA scores and write the nested per-split layout
    Z_train = np.array(encode_pca(pca, Y_train))
    Z_val = np.array(encode_pca(pca, Y_val))
    _write_split_dir(out, "train", Z_train)
    _write_split_dir(out, "val", Z_val)
    splits_written = ["train", "val"]
    Z_test = None
    test_nrmse_val = None
    if Y_test is not None:
        Z_test = np.array(encode_pca(pca, Y_test))
        _write_split_dir(out, "test", Z_test)
        splits_written.append("test")
        Y_test_rec = np.array(decode_pca(pca, Z_test))
        test_nrmse_val = _nrmse(Y_test.reshape(Y_test.shape[0], -1),
                                Y_test_rec.reshape(Y_test_rec.shape[0], -1))

    # Gradient check
    grad_check = verify_gradients(pca, Y_val[0])
    print(f"\nGradient check: encode={'OK' if grad_check['encode_grad_finite'] else 'FAIL'}, "
          f"decode={'OK' if grad_check['decode_grad_finite'] else 'FAIL'}")

    # Save report
    report = {
        "rank": best_rank,
        "target_nrmse": args.target_nrmse,
        "val_nrmse": best["val_nrmse"],
        "train_nrmse": best["train_nrmse"],
        "test_nrmse": test_nrmse_val,
        "explained_variance": best["cumulative_variance"],
        "n_total": Y.shape[0],
        "n_train": Y_train.shape[0],
        "n_val": Y_val.shape[0],
        "n_test": int(Y_test.shape[0]) if Y_test is not None else 0,
        "n_fields": args.n_fields,
        "feature_shape": list(pca.feature_shape),
        "target_met": best["val_nrmse"] <= args.target_nrmse,
        "gradient_check": grad_check,
        "rank_scan": scan,
        "splits": {
            "train": {"path": f"data_train/Y_{output_name}.npy",
                      "shape": list(Z_train.shape)},
            "val": {"path": f"data_val/Y_{output_name}.npy",
                    "shape": list(Z_val.shape)},
            **({"test": {"path": f"data_test/Y_{output_name}.npy",
                         "shape": list(Z_test.shape)}}
               if Z_test is not None else {}),
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    dr_manifest.write(
        out, method="pca", rank=best_rank,
        feature_shape=pca.feature_shape,
        n_fields=args.n_fields, field_sizes=field_sizes,
        output_name=output_name, splits=splits_written,
        decoder={"kind": "pca", "path": "pca",
                 "load_fn": "pca.load_pca", "decode_fn": "pca.decode_pca"},
        reconstruction={"train_nrmse": best["train_nrmse"],
                        "val_nrmse": best["val_nrmse"],
                        "test_nrmse": test_nrmse_val},
        source={"data_path": args.data, "report": "report.json"},
    )
    dr_manifest.write_pca_decode_companion(out, str(Path(__file__).resolve().parent))

    # Per-component variance table
    S = pca_full.all_singular_values
    total = np.sum(S ** 2)
    ev = S ** 2 / total if total > 0 else np.zeros_like(S)
    cev = np.cumsum(ev)
    print(f"\nPer-component variance (top 10):")
    for i in range(min(10, len(ev))):
        print(f"  Component {i+1}: {ev[i]:.6f} (cumulative: {cev[i]:.6f})")

    if best["val_nrmse"] > args.target_nrmse:
        print(f"\nWARNING: Target NRMSE {args.target_nrmse} not met at max rank {max_rank}.")
        print(f"Best achieved: {best['val_nrmse']:.6f} at rank {best_rank}.")
        print("Options: increase --max-rank, add more data, or use VAE.")

    print(f"\nSaved to {out}/")
    print(f"  dr_manifest.json — manifest consumed by regression skill")
    print(f"  decode.py        — `from decode import decode; Y = decode(Z)`")
