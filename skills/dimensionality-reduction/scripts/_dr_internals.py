"""Internal implementation — DO NOT READ THIS FILE.

Contains metrics, normalization, spectrum analysis, and other internals
that run.py and pca.py call automatically.

If something breaks, read prepare.py first (~44 lines, the public API).
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Data specification
# ---------------------------------------------------------------------------

@dataclass
class DataSpec:
    """What data to reduce and how."""
    name: str
    description: str = ""

    # Data source: provide one of these
    data_path: str = None          # path to .npy file (n_samples, *dims)
    data_loader: object = None     # callable() -> np.ndarray
    from_surrogate: str = None     # path to a surrogate-modeling workspace with
                                   # data_train/, data_val/, data_test/ subdirs
                                   # (each containing X.npy + Y_<name>.npy + meta.json).
                                   # When set, load() stacks the three splits and the
                                   # known partition is honored by run.py.
    output: str = None             # which Y_<name> to reduce (required when
                                   # from_surrogate has multiple outputs)

    # Metadata
    sample_axis: int = 0           # which axis is the sample axis
    feature_shape: tuple = ()      # shape per sample (everything after sample axis)
    n_fields: int = 1              # number of distinct physical fields
                                   # (e.g., 7 for vel_xyz + pressure + disp_xyz)
                                   # If > 1, each field is normalized to unit variance
                                   # before reduction so different units contribute equally.
    field_sizes: list = None       # optional: size of each contiguous field block in the flat vector
                                   # e.g., [1456001, 1456001, 1456001, 1456001, 1456001, 1456001, 1456001]
                                   # Fields must be contiguous: [field_0][field_1]...[field_N].
                                   # If None and n_fields > 1, assumes equal-sized fields (p / n_fields each).
                                   # Use this when fields have different mesh sizes.

    # Optional external split indices (into the loaded Y). When supplied, the DR
    # run honors them instead of auto-splitting. Test indices, if given, are
    # encoded into Z_test and included in the manifest so the downstream
    # consumer sees all three splits.
    train_indices_path: str = None
    val_indices_path: str = None
    test_indices_path: str = None

    def load(self) -> np.ndarray:
        if self.from_surrogate:
            Y, splits = self._load_from_surrogate()
            self._surrogate_splits = splits
            return Y

        if self.data_path:
            Y = np.load(self.data_path)
        elif self.data_loader:
            Y = self.data_loader()
        else:
            raise ValueError("No data source specified")

        if self.sample_axis != 0:
            Y = np.moveaxis(Y, self.sample_axis, 0)

        if self.feature_shape and tuple(Y.shape[1:]) != tuple(self.feature_shape):
            raise ValueError(
                f"feature_shape mismatch: expected {self.feature_shape}, got {Y.shape[1:]}"
            )
        return Y

    def _load_from_surrogate(self):
        """Stack data_train/data_val/data_test for the chosen output.

        Returns (Y_stacked, (train_idx, val_idx, test_idx)). test_idx is None
        when data_test/ is absent.
        """
        root = Path(self.from_surrogate)
        arrays = []
        counts = []
        for dirname in ("data_train", "data_val", "data_test"):
            split_dir = root / dirname
            meta_path = split_dir / "meta.json"
            if not meta_path.exists():
                if dirname == "data_test":
                    counts.append(0)
                    continue
                raise FileNotFoundError(
                    f"from_surrogate at {root}: missing {meta_path}"
                )
            meta = json.loads(meta_path.read_text())
            outputs = meta.get("outputs", {})
            if not outputs:
                raise ValueError(f"{meta_path} has no outputs")
            if self.output is None:
                if len(outputs) > 1:
                    raise ValueError(
                        f"from_surrogate at {root} has multiple outputs "
                        f"({sorted(outputs)}); set output= on DataSpec."
                    )
                self.output = next(iter(outputs))
            if self.output not in outputs:
                raise ValueError(
                    f"output '{self.output}' not in {meta_path}; "
                    f"available: {sorted(outputs)}"
                )
            y_path = split_dir / f"Y_{self.output}.npy"
            if not y_path.exists():
                raise FileNotFoundError(f"missing {y_path}")
            arr = np.load(y_path)
            arrays.append(arr)
            counts.append(arr.shape[0])

        Y = np.concatenate(arrays, axis=0)
        if self.feature_shape and tuple(Y.shape[1:]) != tuple(self.feature_shape):
            raise ValueError(
                f"feature_shape mismatch: expected {self.feature_shape}, got {Y.shape[1:]}"
            )

        n_tr = counts[0]
        n_val = counts[1]
        n_test = counts[2] if len(counts) > 2 else 0
        train_idx = np.arange(n_tr)
        val_idx = np.arange(n_tr, n_tr + n_val)
        test_idx = np.arange(n_tr + n_val, n_tr + n_val + n_test) if n_test else None
        return Y, (train_idx, val_idx, test_idx)

    def split_indices(self):
        """Return (train_idx, val_idx, test_idx) if a known partition exists.

        Populated by load() when from_surrogate is set. Returns None otherwise.
        """
        return getattr(self, "_surrogate_splits", None)

    def to_json(self, path):
        d = {"name": self.name, "description": self.description,
             "data_path": self.data_path, "feature_shape": list(self.feature_shape),
             "n_fields": self.n_fields, "field_sizes": self.field_sizes,
             "sample_axis": self.sample_axis,
             "from_surrogate": self.from_surrogate,
             "output": self.output,
             "train_indices_path": self.train_indices_path,
             "val_indices_path": self.val_indices_path,
             "test_indices_path": self.test_indices_path}
        Path(path).write_text(json.dumps(d, indent=2))


# ---------------------------------------------------------------------------
# Multi-field normalization (shared by PCA and VAE paths)
# ---------------------------------------------------------------------------

def compute_field_scales(Y_flat, n_fields, field_sizes=None):
    """Compute per-field std for normalization.

    Args:
        Y_flat: (n, p) flattened data.
        n_fields: number of physical fields.
        field_sizes: list of ints, size of each contiguous field block in the flat vector.
            Fields must be laid out as [field_0][field_1]...[field_N].
            If None, assumes equal-sized fields (p / n_fields each).

    Returns:
        scales: (p,) array — each field's values share the same scale
            (std of that field across all samples and points).
    """
    n, p = Y_flat.shape

    if field_sizes is None:
        assert p % n_fields == 0, \
            f"Feature dim {p} not divisible by n_fields={n_fields}. " \
            f"Provide field_sizes explicitly."
        field_sizes = [p // n_fields] * n_fields
    else:
        assert len(field_sizes) == n_fields, \
            f"field_sizes has {len(field_sizes)} entries but n_fields={n_fields}"
        assert sum(field_sizes) == p, \
            f"field_sizes sum to {sum(field_sizes)} but p={p}"

    scales = np.ones(p)
    offset = 0
    for c in range(n_fields):
        size = field_sizes[c]
        s = np.std(Y_flat[:, offset:offset + size])
        if s < 1e-30:
            s = 1.0
        scales[offset:offset + size] = s
        offset += size

    return scales


def normalize_fields(Y_flat, scales):
    """Normalize: Y_normalized = Y_flat / scales."""
    return Y_flat / scales


def denormalize_fields(Y_normalized, scales):
    """Denormalize: Y_flat = Y_normalized * scales."""
    return Y_normalized * scales


# ---------------------------------------------------------------------------
# Reconstruction metrics
# ---------------------------------------------------------------------------

def reconstruction_nrmse(Y_true, Y_reconstructed):
    """NRMSE of reconstruction."""
    rmse = float(np.sqrt(np.mean((Y_true - Y_reconstructed) ** 2)))
    std = float(np.std(Y_true))
    if std < 1e-12:
        return 0.0 if rmse < 1e-12 else float("inf")
    return rmse / std


def per_field_nrmse(Y_true, Y_reconstructed, n_fields, field_sizes=None):
    """Compute NRMSE per physical field."""
    Y_true_flat = Y_true.reshape(Y_true.shape[0], -1)
    Y_rec_flat = Y_reconstructed.reshape(Y_reconstructed.shape[0], -1)
    p = Y_true_flat.shape[1]

    if field_sizes is None:
        if p % n_fields != 0:
            return {"global": reconstruction_nrmse(Y_true_flat, Y_rec_flat)}
        chunk = p // n_fields
        field_sizes = [chunk] * n_fields

    result = {}
    start = 0
    for i, size in enumerate(field_sizes):
        end = start + size
        result[f"field_{i}"] = reconstruction_nrmse(
            Y_true_flat[:, start:end], Y_rec_flat[:, start:end]
        )
        start = end
    return result


def per_sample_reconstruction_error(Y_true, Y_reconstructed):
    """Per-sample RMSE of reconstruction."""
    n = Y_true.shape[0]
    residuals = (Y_true - Y_reconstructed).reshape(n, -1)
    return np.sqrt(np.mean(residuals ** 2, axis=1))


def explained_variance_ratio(Y_true, Y_reconstructed):
    """Fraction of variance explained by the reconstruction."""
    ss_res = np.sum((Y_true - Y_reconstructed) ** 2)
    ss_tot = np.sum((Y_true - np.mean(Y_true, axis=0)) ** 2)
    if ss_tot < 1e-12:
        return 1.0
    return float(1.0 - ss_res / ss_tot)


def singular_value_spectrum(Y):
    """Compute normalized singular values of centered data."""
    Y_centered = Y.reshape(Y.shape[0], -1) - np.mean(Y.reshape(Y.shape[0], -1), axis=0)
    _, S, _ = np.linalg.svd(Y_centered, full_matrices=False)
    total = S.sum()
    if total == 0:
        return np.zeros_like(S)
    return S / total


def rank_for_variance(S_normalized, target=0.9999):
    """Minimum rank to capture target fraction of variance."""
    if S_normalized.size == 0:
        return 0
    cumvar = np.cumsum(S_normalized ** 2)
    total = cumvar[-1]
    if total == 0:
        return 0
    cumvar = cumvar / total
    r = int(np.searchsorted(cumvar, target)) + 1
    return min(r, len(S_normalized))


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------

@dataclass
class ReductionResult:
    iteration: int
    rank: int
    reconstruction_nrmse_train: float
    reconstruction_nrmse_test: float
    explained_variance_train: float
    explained_variance_test: float
    n_train: int
    n_test: int
    passed: bool
    wall_time: float = 0.0
    notes: str = ""

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    def summary(self):
        return (
            f"=== Reduction iter {self.iteration} | rank={self.rank} ===\n"
            f"  Train: NRMSE={self.reconstruction_nrmse_train:.6f}, "
            f"explained var={self.explained_variance_train:.6f}\n"
            f"  Test:  NRMSE={self.reconstruction_nrmse_test:.6f}, "
            f"explained var={self.explained_variance_test:.6f}\n"
            f"  Passed: {self.passed}"
        )


if __name__ == "__main__":
    print("_dr_internals.py is infrastructure — import it, don't run it directly.")
