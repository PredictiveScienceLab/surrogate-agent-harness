"""Streaming PCA — Gram matrix assembly without holding all data in memory.

For massive spatiotemporal fields (e.g., 1.456M nodes x 1162 timesteps per run,
~13 GB per run in float64), the full data matrix Y (n x p) does not fit in RAM.

This module provides:
  - StreamingDataLoader: abstract interface for loading one sample at a time
  - NpyDirectoryLoader: load from a directory of .npy files
  - HDF5FieldLoader: load spatiotemporal fields from HDF5 files
  - streaming_gram_matrix(): compute Gram matrix G and mean without holding all data
  - streaming_gram_matrix_with_cross(): compute training Gram AND cross-Gram for
    holdout (val/test) samples in the SAME streaming pass
  - streaming_gram_matrix_parallel(): multi-process variant
  - streaming_gram_matrix_chunk(): SLURM-compatible chunk computation
  - fit_pca_streaming(): full PCA fit via streaming, with optional holdout encoding
  - encode_holdout_from_cross_gram(): encode holdout samples from cross-Gram (instant)
  - encode_pca_streaming(): encode training data without V
  - compute_basis_vectors_streaming(): compute V row by row, saving to disk

The Gram matrix G[i,j] = dot(Y_centered[i], Y_centered[j]) is assembled
incrementally using a blocking strategy that loads B samples at a time,
computing all within-block and cross-block dot products.

For holdout encoding, the cross-Gram G_cross[h,i] = dot(holdout[h]-mean,
train[i]-mean) is computed during the Gram assembly phase, requiring only
O(n_holdout * n_train) extra memory. This eliminates the need for a
separate encoding pass that would require basis vectors V.

Memory: O(B*p + n^2) for Gram assembly, O(p) for basis vector computation.
NOT O(n*p) which would be required to hold the full data matrix.

Usage:
    from pca_streaming import (
        NpyDirectoryLoader, fit_pca_streaming,
        encode_pca_streaming, compute_basis_vectors_streaming
    )

    loader = NpyDirectoryLoader("/path/to/npy_files")
    pca, train_scores = fit_pca_streaming(loader, train_indices=[0,1,...])
    compute_basis_vectors_streaming(loader, pca, train_indices, "output/")

    # With holdout encoding (val/test scores computed during the same pass):
    pca, train_scores, val_scores, test_scores = fit_pca_streaming(
        loader, train_indices=[...], val_indices=[...], test_indices=[...],
    )
"""

from __future__ import annotations

import abc
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# StreamingDataLoader — abstract interface
# ---------------------------------------------------------------------------

class StreamingDataLoader(abc.ABC):
    """Abstract interface for loading one sample at a time.

    Users implement this for their data format (HDF5, NPZ, CSV, etc.).
    The PCA code only depends on this interface.
    """

    @abc.abstractmethod
    def __len__(self) -> int:
        """Number of samples (runs) available."""
        ...

    @abc.abstractmethod
    def load_sample(self, index: int) -> np.ndarray:
        """Load one sample as a flat 1D float64 array.

        May be called multiple times for the same index.

        Args:
            index: sample index in [0, len(self)).

        Returns:
            1D numpy array of shape (p,) in float64.
        """
        ...

    @property
    def feature_dim(self) -> int:
        """Dimensionality p of each sample. Loaded lazily from first sample."""
        if not hasattr(self, "_feature_dim"):
            sample = self.load_sample(0)
            self._feature_dim = sample.shape[0]
        return self._feature_dim


# ---------------------------------------------------------------------------
# Concrete loaders
# ---------------------------------------------------------------------------

class NpyDirectoryLoader(StreamingDataLoader):
    """Load from a directory of .npy files, one per sample.

    Files are sorted by name. Each .npy file contains one sample as an
    array of any shape; it is flattened to 1D on load.

    Args:
        directory: path to directory containing .npy files.
        pattern: glob pattern for .npy files (default "*.npy").
    """

    def __init__(self, directory: str | Path, pattern: str = "*.npy"):
        self.directory = Path(directory)
        self.files = sorted(self.directory.glob(pattern))
        if not self.files:
            raise FileNotFoundError(
                f"No files matching '{pattern}' in {self.directory}"
            )

    def __len__(self) -> int:
        return len(self.files)

    def load_sample(self, index: int) -> np.ndarray:
        arr = np.load(self.files[index])
        return arr.ravel().astype(np.float64)


class HDF5FieldLoader(StreamingDataLoader):
    """Load spatiotemporal fields from HDF5 files.

    Each run is an HDF5 file containing one or more field datasets
    (e.g., velocity, pressure, displacement). Fields are concatenated
    into a single flat vector per sample.

    Args:
        file_paths: list of HDF5 file paths (one per run/sample).
        field_datasets: dict mapping field name to HDF5 dataset path.
            e.g., {"pressure": "/VisualisationVector/0"}
            Fields are concatenated in dict iteration order.
        flatten: if True (default), flatten each field before concatenation.
    """

    def __init__(
        self,
        file_paths: list[str | Path],
        field_datasets: dict[str, str],
        flatten: bool = True,
    ):
        self.file_paths = [Path(p) for p in file_paths]
        self.field_datasets = field_datasets
        self.flatten = flatten

    def __len__(self) -> int:
        return len(self.file_paths)

    def load_sample(self, index: int) -> np.ndarray:
        import h5py

        parts = []
        with h5py.File(self.file_paths[index], "r") as f:
            for _name, ds_path in self.field_datasets.items():
                data = f[ds_path][()]
                if self.flatten:
                    data = data.ravel()
                parts.append(data.astype(np.float64))
        return np.concatenate(parts)


class InMemoryLoader(StreamingDataLoader):
    """Wrap an in-memory (n, p) array as a StreamingDataLoader.

    Useful for testing and small datasets.
    """

    def __init__(self, data: np.ndarray):
        self._data = data.reshape(data.shape[0], -1).astype(np.float64)

    def __len__(self) -> int:
        return self._data.shape[0]

    def load_sample(self, index: int) -> np.ndarray:
        return self._data[index].copy()

    @property
    def feature_dim(self) -> int:
        return self._data.shape[1]


# ---------------------------------------------------------------------------
# Streaming mean computation
# ---------------------------------------------------------------------------

def streaming_mean(
    loader: StreamingDataLoader,
    indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Compute mean vector without holding all data in memory.

    Uses a numerically stable incremental mean (Welford-style update).

    Args:
        loader: data loader.
        indices: which samples to include. None = all.

    Returns:
        mean: (p,) mean vector in float64.
    """
    if indices is None:
        indices = list(range(len(loader)))
    n = len(indices)
    if n == 0:
        raise ValueError("No samples to compute mean from.")

    # Initialize with first sample
    mean = loader.load_sample(indices[0]).astype(np.float64).copy()

    for count, idx in enumerate(indices[1:], start=2):
        y = loader.load_sample(idx)
        # Incremental mean: mean += (y - mean) / count
        delta = y - mean
        delta /= count
        mean += delta

    return mean


# ---------------------------------------------------------------------------
# Streaming per-field statistics
# ---------------------------------------------------------------------------

def streaming_field_scales(
    loader: StreamingDataLoader,
    indices: Sequence[int],
    mean: np.ndarray,
    n_fields: int,
    field_sizes: list[int] | None = None,
) -> np.ndarray:
    """Compute per-field standard deviation in streaming fashion.

    Matches the behavior of compute_field_scales() from _dr_internals.py:
    for each field, computes np.std over all (sample, position) values in
    that field block, treating them as a single population. This means
    the std is computed about the field's global mean (a single scalar),
    NOT about the per-feature mean vector.

    Args:
        loader: data loader.
        indices: training sample indices.
        mean: precomputed per-feature mean vector (p,). Not used directly;
            we compute per-field global means from the data.
        n_fields: number of physical fields.
        field_sizes: sizes of each contiguous field block.
            If None, assumes equal-sized fields.

    Returns:
        scales: (p,) per-feature scale factors. Each field's entries share
            the same scale (std of that field across all samples and points).
    """
    p = mean.shape[0]
    if field_sizes is None:
        assert p % n_fields == 0, (
            f"Feature dim {p} not divisible by n_fields={n_fields}. "
            f"Provide field_sizes explicitly."
        )
        field_sizes = [p // n_fields] * n_fields
    else:
        assert len(field_sizes) == n_fields
        assert sum(field_sizes) == p

    n = len(indices)
    if n == 0:
        raise ValueError("No samples to compute field scales from.")

    # Pass A: compute per-field global mean (one scalar per field)
    # field_global_mean[f] = mean of ALL values in field f across all samples
    field_sum = np.zeros(n_fields, dtype=np.float64)
    field_counts = np.array(field_sizes, dtype=np.float64) * n

    for idx in indices:
        y = loader.load_sample(idx)
        offset = 0
        for f in range(n_fields):
            sz = field_sizes[f]
            field_sum[f] += np.sum(y[offset:offset + sz])
            offset += sz

    field_global_mean = field_sum / field_counts

    # Pass B: compute sum of squared deviations from field global mean
    field_ss = np.zeros(n_fields, dtype=np.float64)

    for idx in indices:
        y = loader.load_sample(idx)
        offset = 0
        for f in range(n_fields):
            sz = field_sizes[f]
            diff = y[offset:offset + sz] - field_global_mean[f]
            field_ss[f] += np.dot(diff, diff)
            offset += sz

    # Compute per-field std = sqrt(ss / count)  [population std, matching np.std default]
    scales = np.ones(p, dtype=np.float64)
    offset = 0
    for f in range(n_fields):
        sz = field_sizes[f]
        variance = field_ss[f] / field_counts[f]
        std = np.sqrt(variance)
        if std < 1e-30:
            std = 1.0
        scales[offset:offset + sz] = std
        offset += sz

    return scales


# ---------------------------------------------------------------------------
# Streaming Gram matrix assembly
# ---------------------------------------------------------------------------

def streaming_gram_matrix(
    loader: StreamingDataLoader,
    indices: Sequence[int] | None = None,
    mean: np.ndarray | None = None,
    component_scales: np.ndarray | None = None,
    block_size: int = 2,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gram matrix G and mean vector without holding all data in memory.

    Algorithm:
    1. If mean not provided: first pass to compute mean (streaming).
    2. Second pass: compute G[i,j] = dot(Y_centered[i], Y_centered[j])
       using a blocking strategy that loads B samples at a time.

    Memory: O(B*p) for data blocks + O(n^2) for Gram matrix + O(p) for mean.
    Total: O(B*p + n^2), NOT O(n*p).

    Args:
        loader: data loader.
        indices: which samples to use. None = all.
        mean: precomputed mean (p,). If None, computed via streaming.
        component_scales: (p,) per-feature scales for multi-field normalization.
        block_size: number of samples to load at a time. Higher = fewer
            disk reads but more RAM. Default 2.
        progress: print progress messages.

    Returns:
        mean: (p,) training mean.
        G: (n, n) Gram matrix (symmetric, positive semidefinite).
    """
    if indices is None:
        indices = list(range(len(loader)))
    n = len(indices)

    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    # Pass 1: compute mean if not provided
    if mean is None:
        if progress:
            logger.info("Pass 1/2: computing streaming mean over %d samples...", n)
        mean = streaming_mean(loader, indices)

    # Pass 2: block Gram matrix assembly
    if progress:
        logger.info(
            "Pass 2/2: assembling %d x %d Gram matrix (block_size=%d)...",
            n, n, block_size,
        )

    G = np.zeros((n, n), dtype=np.float64)

    # Partition indices into blocks
    blocks = []
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        blocks.append(list(range(start, end)))

    def _load_block(block_local_indices):
        """Load and center a block of samples. Returns (block_size_actual, p) array."""
        rows = []
        for local_idx in block_local_indices:
            y = loader.load_sample(indices[local_idx])
            centered = y - mean
            if component_scales is not None:
                centered = centered / component_scales
            rows.append(centered)
        return np.vstack(rows)

    total_block_pairs = len(blocks) * (len(blocks) + 1) // 2
    pair_count = 0

    for a_idx, block_a in enumerate(blocks):
        A = _load_block(block_a)  # (Ba, p)

        # Within-block: G[block_a, block_a]
        G_aa = A @ A.T
        for i_local, i_global in enumerate(block_a):
            for j_local, j_global in enumerate(block_a):
                G[i_global, j_global] = G_aa[i_local, j_local]

        pair_count += 1
        if progress and pair_count % max(1, total_block_pairs // 10) == 0:
            logger.info("  Gram progress: %d/%d block pairs", pair_count, total_block_pairs)

        # Cross-block: G[block_a, block_b] for block_b > block_a
        for b_idx in range(a_idx + 1, len(blocks)):
            block_b = blocks[b_idx]
            B = _load_block(block_b)  # (Bb, p)

            G_ab = A @ B.T
            for i_local, i_global in enumerate(block_a):
                for j_local, j_global in enumerate(block_b):
                    G[i_global, j_global] = G_ab[i_local, j_local]
                    G[j_global, i_global] = G_ab[i_local, j_local]

            pair_count += 1
            if progress and pair_count % max(1, total_block_pairs // 10) == 0:
                logger.info("  Gram progress: %d/%d block pairs", pair_count, total_block_pairs)

    # Symmetrize for numerical stability (as recommended by GPT 5.4 Pro)
    G = (G + G.T) / 2.0

    if progress:
        logger.info("Gram matrix assembly complete.")

    return mean, G


# ---------------------------------------------------------------------------
# Streaming Gram matrix with cross-Gram for holdout samples
# ---------------------------------------------------------------------------

def streaming_gram_matrix_with_cross(
    loader: StreamingDataLoader,
    train_indices: Sequence[int],
    holdout_indices: Sequence[int] | None = None,
    mean: np.ndarray | None = None,
    component_scales: np.ndarray | None = None,
    block_size: int = 2,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute training Gram and holdout cross-Gram without a separate encoding pass.

    The cross-Gram G_cross[h, i] = dot(holdout[h] - mean, train[i] - mean)
    is the key quantity for encoding holdout (val/test) samples via the
    method of snapshots, without needing the full basis V.

    The training Gram is assembled by iterating over training block pairs
    (same algorithm as streaming_gram_matrix). The cross-Gram is assembled
    by iterating holdout blocks against training blocks. Holdout-holdout
    pairs are never computed — only O(n_train^2 + n_holdout * n_train) dot
    products in feature space, not O((n_train + n_holdout)^2).

    Note: training blocks are re-read during the holdout x train phase,
    so total I/O is proportional to n_train^2 + n_holdout * n_train sample
    loads (not a single pass over all data). However, this eliminates the
    need for a separate post-fit encoding pass that would require basis
    vectors V — which for massive p would be far more expensive.

    Memory: O(B*p + n_train^2 + n_holdout * n_train + p).

    Args:
        loader: data loader.
        train_indices: training sample indices.
        holdout_indices: holdout (val/test) sample indices. None = skip.
        mean: precomputed mean (p,). If None, computed via streaming over
            train_indices only.
        component_scales: (p,) per-feature scales for multi-field normalization.
        block_size: number of samples per block for Gram assembly.
        progress: print progress messages.

    Returns:
        mean: (p,) training mean.
        G_train: (n_train, n_train) training Gram matrix.
        G_cross: (n_holdout, n_train) cross-Gram matrix, or None if no holdout.
    """
    # Convert to lists for safe slicing
    train_indices = list(train_indices)
    holdout_indices = list(holdout_indices) if holdout_indices is not None else None

    n_train = len(train_indices)
    n_holdout = len(holdout_indices) if holdout_indices is not None else 0

    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    # Pass 1: compute mean if not provided (over training only)
    if mean is None:
        if progress:
            logger.info(
                "Pass 1: computing streaming mean over %d training samples...",
                n_train,
            )
        mean = streaming_mean(loader, train_indices)

    if progress:
        logger.info(
            "Pass 2: assembling %dx%d training Gram + %dx%d cross-Gram "
            "(block_size=%d)...",
            n_train, n_train, n_holdout, n_train, block_size,
        )

    G_train = np.zeros((n_train, n_train), dtype=np.float64)
    G_cross = np.zeros((n_holdout, n_train), dtype=np.float64) if n_holdout > 0 else None

    def _load_and_center(sample_index: int) -> np.ndarray:
        y = loader.load_sample(sample_index)
        centered = y - mean
        if component_scales is not None:
            centered = centered / component_scales
        return centered

    def _load_block_from_indices(global_indices: Sequence[int]) -> np.ndarray:
        """Load and center a block of samples given their global indices."""
        rows = [_load_and_center(idx) for idx in global_indices]
        return np.vstack(rows)

    # --- Part A: Training Gram (train x train) ---
    # Partition training indices into blocks
    train_blocks = []
    for start in range(0, n_train, block_size):
        end = min(start + block_size, n_train)
        train_blocks.append((start, end))

    total_train_pairs = len(train_blocks) * (len(train_blocks) + 1) // 2
    pair_count = 0

    for a_idx, (a_start, a_end) in enumerate(train_blocks):
        A_indices = list(train_indices[a_start:a_end])
        A = _load_block_from_indices(A_indices)  # (Ba, p)

        # Within-block
        G_aa = A @ A.T
        G_train[a_start:a_end, a_start:a_end] = G_aa

        pair_count += 1
        if progress and pair_count % max(1, total_train_pairs // 10) == 0:
            logger.info("  Train Gram progress: %d/%d block pairs", pair_count, total_train_pairs)

        # Cross-block: A x B for B after A
        for b_idx in range(a_idx + 1, len(train_blocks)):
            b_start, b_end = train_blocks[b_idx]
            B_indices = list(train_indices[b_start:b_end])
            B = _load_block_from_indices(B_indices)  # (Bb, p)

            G_ab = A @ B.T
            G_train[a_start:a_end, b_start:b_end] = G_ab
            G_train[b_start:b_end, a_start:a_end] = G_ab.T

            pair_count += 1
            if progress and pair_count % max(1, total_train_pairs // 10) == 0:
                logger.info("  Train Gram progress: %d/%d block pairs", pair_count, total_train_pairs)

    # Symmetrize G_train for numerical stability
    G_train = (G_train + G_train.T) / 2.0

    # --- Part B: Cross-Gram (holdout x train) ---
    if n_holdout > 0 and G_cross is not None:
        holdout_blocks = []
        for start in range(0, n_holdout, block_size):
            end = min(start + block_size, n_holdout)
            holdout_blocks.append((start, end))

        total_cross_pairs = len(holdout_blocks) * len(train_blocks)
        cross_count = 0

        for h_start, h_end in holdout_blocks:
            H_indices = list(holdout_indices[h_start:h_end])
            H = _load_block_from_indices(H_indices)  # (Bh, p)

            for t_start, t_end in train_blocks:
                T_indices = list(train_indices[t_start:t_end])
                T = _load_block_from_indices(T_indices)  # (Bt, p)

                G_ht = H @ T.T
                G_cross[h_start:h_end, t_start:t_end] = G_ht

                cross_count += 1
                if progress and cross_count % max(1, total_cross_pairs // 10) == 0:
                    logger.info(
                        "  Cross-Gram progress: %d/%d block pairs",
                        cross_count, total_cross_pairs,
                    )

    if progress:
        logger.info("Gram + cross-Gram assembly complete.")

    return mean, G_train, G_cross


# ---------------------------------------------------------------------------
# Holdout encoding from cross-Gram
# ---------------------------------------------------------------------------

def encode_holdout_from_cross_gram(
    G_cross: np.ndarray,
    U: np.ndarray,
    S: np.ndarray,
    rank: int | None = None,
) -> np.ndarray:
    """Encode holdout samples from the cross-Gram matrix.

    For the method of snapshots, a holdout sample h is encoded as:
        z_h = (1/S) * U^T @ g_h

    where g_h = [dot(y_h - mean, y_i - mean) for i in train] is the
    cross-Gram row for sample h, U and S come from the eigendecomposition
    of the training Gram matrix.

    This is purely linear algebra on small matrices — O(n_holdout * n_train * rank).
    No data loading whatsoever.

    Args:
        G_cross: (n_holdout, n_train) cross-Gram matrix.
        U: (n_train, r) left singular vectors from Gram eigendecomposition.
        S: (r,) singular values (descending, positive).
        rank: number of components. None = all available.

    Returns:
        Z_holdout: (n_holdout, rank) PCA scores for holdout samples.

    Raises:
        ValueError: if rank is negative or S contains non-positive values
            in the requested range.
    """
    if rank is not None and rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if rank is None:
        rank = len(S)
    rank = min(rank, len(S), U.shape[1])

    if rank == 0:
        return np.empty((G_cross.shape[0], 0), dtype=np.float64)

    # Validate that singular values are positive in the requested range
    S_trunc = S[:rank]
    if np.any(S_trunc <= 0):
        raise ValueError(
            f"S contains non-positive values in range [:rank={rank}]: "
            f"min={S_trunc.min():.2e}. Truncate to positive singular values first."
        )

    # z_h = G_cross @ U[:, :rank] * (1/S[:rank])
    # G_cross is (n_holdout, n_train), U is (n_train, rank) -> (n_holdout, rank)
    Z = G_cross @ U[:, :rank]
    Z = Z / S_trunc[np.newaxis, :]
    return Z


# ---------------------------------------------------------------------------
# Parallel Gram matrix assembly
# ---------------------------------------------------------------------------

def _compute_gram_row_block(
    loader_factory,
    indices: list[int],
    mean: np.ndarray,
    component_scales: np.ndarray | None,
    row_start: int,
    row_end: int,
) -> tuple[int, int, np.ndarray]:
    """Compute rows [row_start, row_end) of the Gram matrix.

    This function is designed to be called by ProcessPoolExecutor or
    SLURM array tasks.

    Args:
        loader_factory: callable that returns a StreamingDataLoader.
            (We can't pickle loader objects, so pass a factory.)
        indices: training sample indices.
        mean: (p,) mean vector.
        component_scales: (p,) or None.
        row_start, row_end: row range to compute.

    Returns:
        (row_start, row_end, G_chunk) where G_chunk is (row_end-row_start, n).
    """
    loader = loader_factory()
    n = len(indices)
    if row_start < 0 or row_end > n or row_start >= row_end:
        raise ValueError(
            f"Invalid row range [{row_start}, {row_end}) for n={n}"
        )
    n_rows = row_end - row_start
    G_chunk = np.zeros((n_rows, n), dtype=np.float64)

    for local_i, global_i in enumerate(range(row_start, row_end)):
        y_i = loader.load_sample(indices[global_i])
        c_i = y_i - mean
        if component_scales is not None:
            c_i = c_i / component_scales

        # Compute dot products with all n samples
        for j in range(n):
            y_j = loader.load_sample(indices[j])
            c_j = y_j - mean
            if component_scales is not None:
                c_j = c_j / component_scales
            G_chunk[local_i, j] = np.dot(c_i, c_j)

    return row_start, row_end, G_chunk


def streaming_gram_matrix_parallel(
    loader_factory,
    indices: list[int],
    mean: np.ndarray | None = None,
    component_scales: np.ndarray | None = None,
    n_workers: int = 4,
    chunk_size: int = 8,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-process Gram matrix assembly using concurrent.futures.

    Each worker computes a chunk of rows of the Gram matrix independently.

    Args:
        loader_factory: callable returning a StreamingDataLoader.
        indices: training sample indices.
        mean: (p,) mean. If None, computed first (single-process).
        component_scales: (p,) or None.
        n_workers: number of parallel workers.
        chunk_size: rows per worker task.
        progress: print progress.

    Returns:
        mean: (p,) mean vector.
        G: (n, n) Gram matrix.
    """
    n = len(indices)

    if mean is None:
        loader = loader_factory()
        mean = streaming_mean(loader, indices)
        if progress:
            logger.info("Mean computed (single-process).")

    G = np.zeros((n, n), dtype=np.float64)

    # Create row chunks
    row_chunks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        row_chunks.append((start, end))

    if progress:
        logger.info(
            "Parallel Gram: %d row chunks across %d workers...",
            len(row_chunks), n_workers,
        )

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {}
        for start, end in row_chunks:
            fut = executor.submit(
                _compute_gram_row_block,
                loader_factory, indices, mean, component_scales,
                start, end,
            )
            futures[fut] = (start, end)

        done = 0
        for fut in as_completed(futures):
            row_start, row_end, G_chunk = fut.result()
            G[row_start:row_end, :] = G_chunk
            done += 1
            if progress:
                logger.info("  Completed chunk %d/%d", done, len(row_chunks))

    # Symmetrize
    G = (G + G.T) / 2.0
    return mean, G


def streaming_gram_matrix_chunk(
    loader_factory,
    indices: list[int],
    row_start: int,
    row_end: int,
    mean: np.ndarray,
    component_scales: np.ndarray | None,
    output_path: str,
):
    """Compute a chunk of the Gram matrix and save to disk.

    Designed for SLURM array tasks:
        python pca_streaming.py --slurm-chunk --row-start 0 --row-end 20 ...

    Args:
        loader_factory: callable returning a StreamingDataLoader.
        indices: training sample indices.
        row_start, row_end: row range.
        mean: (p,) mean vector.
        component_scales: (p,) or None.
        output_path: path to save the chunk (.npy).
    """
    _, _, G_chunk = _compute_gram_row_block(
        loader_factory, indices, mean, component_scales, row_start, row_end,
    )
    np.save(output_path, G_chunk)
    logger.info("Saved Gram chunk [%d:%d] to %s", row_start, row_end, output_path)


# ---------------------------------------------------------------------------
# Eigendecomposition of Gram matrix (same math as _svd_snapshots)
# ---------------------------------------------------------------------------

def _eigen_gram(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecompose the Gram matrix.

    Returns:
        S: (r,) singular values (descending, positive only).
        U: (n, r) left singular vectors.
    """
    eigenvalues, U = np.linalg.eigh(G)

    # Reverse to descending order
    eigenvalues = eigenvalues[::-1].copy()
    U = U[:, ::-1].copy()

    # Drop non-positive eigenvalues (numerical noise)
    pos = eigenvalues > 1e-30
    if not np.any(pos):
        return np.array([]), U[:, :0]

    eigenvalues = eigenvalues[pos]
    U = U[:, pos]

    S = np.sqrt(eigenvalues)
    return S, U


# ---------------------------------------------------------------------------
# fit_pca_streaming
# ---------------------------------------------------------------------------

# Import PCAResult from pca.py
try:
    from pca import PCAResult
except ImportError:
    try:
        from .pca import PCAResult
    except ImportError:
        # Fallback: define a compatible PCAResult
        @dataclass
        class PCAResult:
            mean: np.ndarray
            basis: np.ndarray
            singular_values: np.ndarray
            all_singular_values: np.ndarray
            rank: int
            explained_variance: float
            feature_shape: tuple
            n_fields: int = 1
            component_scales: np.ndarray = None
            _mean_jax: object = None
            _basis_jax: object = None
            _scales_jax: object = None

            def _ensure_jax(self):
                if self._mean_jax is None:
                    import jax.numpy as jnp
                    self._mean_jax = jnp.array(self.mean)
                    self._basis_jax = jnp.array(self.basis)
                    if self.component_scales is not None:
                        self._scales_jax = jnp.array(self.component_scales)
                    else:
                        self._scales_jax = None


def fit_pca_streaming(
    loader: StreamingDataLoader,
    train_indices: Sequence[int] | None = None,
    variance_target: float = 0.95,
    n_fields: int = 1,
    field_sizes: list[int] | None = None,
    block_size: int = 2,
    progress: bool = True,
    *,
    val_indices: Sequence[int] | None = None,
    test_indices: Sequence[int] | None = None,
) -> tuple[PCAResult, np.ndarray] | tuple[PCAResult, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fit PCA via streaming Gram matrix assembly.

    This replaces fit_pca() for massive datasets that don't fit in memory.

    When val_indices or test_indices are provided, computes holdout cross-Gram
    matrices during the Gram assembly phase, then encodes the holdout samples
    instantly via linear algebra. This eliminates the need for a separate
    post-fit encoding pass that would require basis vectors V.

    Args:
        loader: streaming data loader.
        train_indices: which samples to train on. None = all.
        val_indices: validation sample indices. None = skip.
        test_indices: test sample indices. None = skip.
        variance_target: fraction of variance to capture for rank selection.
        n_fields: number of physical fields (for per-field normalization).
        field_sizes: sizes of each contiguous field block.
        block_size: samples per block for Gram assembly.
        progress: print progress.

    Returns:
        If val_indices and test_indices are both None (backward compatible):
            pca: PCAResult compatible with encode_pca / decode_pca.
            train_scores: (n_train, n_components) PCA scores for ALL components.

        If val_indices or test_indices are provided:
            pca: PCAResult.
            train_scores: (n_train, n_components) training scores.
            val_scores: (n_val, n_components) or None.
            test_scores: (n_test, n_components) or None.
    """
    if train_indices is None:
        train_indices = list(range(len(loader)))
    n = len(train_indices)
    p = loader.feature_dim

    # Distinguish "caller asked for holdout" (determines return arity)
    # from "there are actual holdout samples" (determines work to do).
    holdout_requested = (val_indices is not None) or (test_indices is not None)
    n_val = len(val_indices) if val_indices is not None else 0
    n_test = len(test_indices) if test_indices is not None else 0
    has_holdout_samples = (n_val > 0) or (n_test > 0)

    if progress:
        logger.info("fit_pca_streaming: n_train=%d, p=%d", n, p)
        if val_indices is not None and len(val_indices) > 0:
            logger.info("  n_val=%d", len(val_indices))
        if test_indices is not None and len(test_indices) > 0:
            logger.info("  n_test=%d", len(test_indices))

    # Pass 1: compute mean
    t0 = time.time()
    mean = streaming_mean(loader, train_indices)
    if progress:
        logger.info("  Mean computed in %.1f s", time.time() - t0)

    # Pass 1.5: compute per-field scales if multi-field
    component_scales = None
    if n_fields > 1:
        t1 = time.time()
        component_scales = streaming_field_scales(
            loader, train_indices, mean, n_fields, field_sizes,
        )
        if progress:
            logger.info(
                "  Field scales computed in %.1f s (range: %.2e to %.2e)",
                time.time() - t1,
                component_scales.min(),
                component_scales.max(),
            )

    # Pass 2: assemble Gram matrix (+ cross-Gram for holdout if requested)
    t2 = time.time()

    G_cross_val = None
    G_cross_test = None

    if has_holdout_samples:
        # Combine val and test into a single holdout set for the streaming pass,
        # then split the cross-Gram afterwards.
        holdout_all = []
        if n_val > 0:
            holdout_all.extend(val_indices)
        if n_test > 0:
            holdout_all.extend(test_indices)

        _, G, G_cross_all = streaming_gram_matrix_with_cross(
            loader, train_indices,
            holdout_indices=holdout_all,
            mean=mean,
            component_scales=component_scales,
            block_size=block_size,
            progress=progress,
        )

        # Split cross-Gram back into val and test portions
        if n_val > 0:
            G_cross_val = G_cross_all[:n_val, :]
        if n_test > 0:
            G_cross_test = G_cross_all[n_val:n_val + n_test, :]
    else:
        _, G = streaming_gram_matrix(
            loader, train_indices, mean=mean,
            component_scales=component_scales,
            block_size=block_size, progress=progress,
        )

    if progress:
        logger.info("  Gram matrix assembled in %.1f s", time.time() - t2)

    # Eigendecompose
    t3 = time.time()
    S, U = _eigen_gram(G)
    if progress:
        logger.info("  Eigendecomposition in %.1f s (%d positive eigenvalues)", time.time() - t3, len(S))

    # Handle constant data
    if S.size == 0 or np.sum(S**2) < 1e-30:
        pca = PCAResult(
            mean=mean,
            basis=np.empty((0, p)),
            singular_values=np.array([]),
            all_singular_values=np.array([]),
            rank=0,
            explained_variance=1.0,
            feature_shape=(p,),
            n_fields=n_fields,
            component_scales=component_scales,
        )
        empty_train = np.empty((n, 0))
        if holdout_requested:
            empty_val = np.empty((n_val, 0)) if val_indices is not None else None
            empty_test = np.empty((n_test, 0)) if test_indices is not None else None
            return pca, empty_train, empty_val, empty_test
        return pca, empty_train

    # Select rank
    cumvar = np.cumsum(S**2)
    total_var = cumvar[-1]
    if total_var < 1e-30:
        rank = 1
    else:
        ratios = cumvar / total_var
        rank = int(np.searchsorted(ratios, variance_target)) + 1
        rank = min(rank, len(S))

    explained = float(cumvar[rank - 1] / total_var) if total_var > 0 else 1.0

    # Training scores for ALL components: Z_full = U * S (no need for V!)
    # We return the full scores so the caller can compute basis vectors
    # at any rank up to len(S).
    train_scores = U * S[np.newaxis, :]

    # NOTE: basis (V) is NOT computed here because it's (rank, p) and p is huge.
    # Use compute_basis_vectors_streaming() separately.
    # We store an empty placeholder; the full PCA with basis will be built
    # by compute_basis_vectors_streaming().
    pca = PCAResult(
        mean=mean,
        basis=np.empty((0, p)),  # placeholder — fill with compute_basis_vectors_streaming
        singular_values=S[:rank],
        all_singular_values=S,
        rank=rank,
        explained_variance=explained,
        feature_shape=(p,),
        n_fields=n_fields,
        component_scales=component_scales,
    )

    if progress:
        logger.info(
            "  PCA fit: rank=%d, explained_variance=%.6f",
            rank, explained,
        )

    # Encode holdout samples from cross-Gram (instant, no data loading)
    if holdout_requested:
        val_scores = None
        test_scores = None

        if G_cross_val is not None:
            t4 = time.time()
            val_scores = encode_holdout_from_cross_gram(G_cross_val, U, S)
            if progress:
                logger.info(
                    "  Val scores computed in %.4f s (%d samples, %d components)",
                    time.time() - t4, val_scores.shape[0], val_scores.shape[1],
                )

        if G_cross_test is not None:
            t5 = time.time()
            test_scores = encode_holdout_from_cross_gram(G_cross_test, U, S)
            if progress:
                logger.info(
                    "  Test scores computed in %.4f s (%d samples, %d components)",
                    time.time() - t5, test_scores.shape[0], test_scores.shape[1],
                )

        return pca, train_scores, val_scores, test_scores

    return pca, train_scores


# ---------------------------------------------------------------------------
# Streaming encoding (training data)
# ---------------------------------------------------------------------------

def encode_pca_streaming_train(
    U: np.ndarray,
    S: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Encode training samples using eigendecomposition results.

    For the method of snapshots, the training scores are:
        Z_train[i, k] = U[i, k] * S[k]

    This is exact and requires NO data loading or V computation.

    Args:
        U: (n, r) left singular vectors from Gram eigendecomposition.
        S: (r,) singular values.
        rank: number of components to keep.

    Returns:
        Z_train: (n, rank) training scores.
    """
    return U[:, :rank] * S[np.newaxis, :rank]


def encode_pca_streaming(
    loader: StreamingDataLoader,
    mean: np.ndarray,
    basis_dir: str | Path,
    indices: Sequence[int],
    rank: int,
    component_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Encode new (non-training) samples without holding all data or V in memory.

    For each sample, computes z_i[k] = dot(y_centered[i], V[k, :]) by loading
    V one row at a time from disk.

    Args:
        loader: data loader.
        mean: (p,) mean vector.
        basis_dir: directory containing basis_k.npy files.
        indices: sample indices to encode.
        rank: number of PCA components.
        component_scales: (p,) or None.

    Returns:
        Z: (len(indices), rank) PCA scores.
    """
    basis_dir = Path(basis_dir)
    n = len(indices)
    Z = np.zeros((n, rank), dtype=np.float64)

    # Load all samples, center them (one at a time to save memory)
    # Then for each basis vector, compute dot products
    # Strategy: iterate over basis vectors (rank), for each load from disk,
    # then iterate over samples. This is rank * n sample loads.
    # Better: iterate over samples (n), load sample once, then dot with each basis vector.
    # This is n sample loads + rank basis vector loads per sample = n + n*rank file reads.
    # Since rank << n and samples are huge, let's iterate over samples.

    for i, idx in enumerate(indices):
        y = loader.load_sample(idx)
        centered = y - mean
        if component_scales is not None:
            centered = centered / component_scales

        for k in range(rank):
            v_k = np.load(basis_dir / f"basis_{k}.npy")
            Z[i, k] = np.dot(centered, v_k)

    return Z


# ---------------------------------------------------------------------------
# Streaming basis vector computation
# ---------------------------------------------------------------------------

def compute_basis_vectors_streaming(
    loader: StreamingDataLoader,
    mean: np.ndarray,
    U: np.ndarray,
    S: np.ndarray,
    train_indices: Sequence[int],
    output_dir: str | Path,
    rank: int | None = None,
    component_scales: np.ndarray | None = None,
    progress: bool = True,
) -> None:
    """Compute basis vectors V = (1/S) * U.T @ Y_centered, saving to disk.

    V[k, :] = (1/S_k) * sum_i U[i, k] * (Y_centered[i])

    This is a weighted sum of centered samples, streamed one sample at a time.
    Each basis vector is computed in a separate pass over the data.

    Memory: O(p) per basis vector + O(p) for mean + O(p) for one sample.
    Total: O(3p), not O(rank * p).

    Args:
        loader: data loader.
        mean: (p,) training mean.
        U: (n, r) left singular vectors from eigendecomposition.
        S: (r,) singular values.
        train_indices: training sample indices.
        output_dir: directory to save basis vectors (basis_0.npy, ...).
        rank: how many basis vectors to compute. None = all available.
        component_scales: (p,) or None.
        progress: print progress.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if rank is None:
        rank = len(S)
    rank = min(rank, len(S))

    p = mean.shape[0]
    n = len(train_indices)

    if progress:
        logger.info(
            "Computing %d basis vectors (p=%d, n=%d) streaming...",
            rank, p, n,
        )

    for k in range(rank):
        t0 = time.time()
        v_k = np.zeros(p, dtype=np.float64)

        for local_i, global_i in enumerate(train_indices):
            y = loader.load_sample(global_i)
            centered = y - mean
            if component_scales is not None:
                centered = centered / component_scales
            v_k += U[local_i, k] * centered

        v_k /= S[k]

        # Normalize (should be unit norm, enforce numerically)
        norm = np.linalg.norm(v_k)
        if norm > 1e-30:
            v_k /= norm

        np.save(output_dir / f"basis_{k}.npy", v_k)

        if progress:
            logger.info(
                "  Basis vector %d/%d: norm before normalization=%.6e, saved in %.1f s",
                k + 1, rank, norm, time.time() - t0,
            )

    if progress:
        logger.info("All %d basis vectors saved to %s", rank, output_dir)


def load_basis_vectors(basis_dir: str | Path, rank: int) -> np.ndarray:
    """Load basis vectors from disk into a (rank, p) array.

    Only use this if the basis fits in memory. For massive p, use
    encode_pca_streaming() which loads one basis vector at a time.
    """
    basis_dir = Path(basis_dir)
    vectors = []
    for k in range(rank):
        v_k = np.load(basis_dir / f"basis_{k}.npy")
        vectors.append(v_k)
    return np.vstack(vectors)


# ---------------------------------------------------------------------------
# Full streaming PCA pipeline
# ---------------------------------------------------------------------------

def run_streaming_pca_pipeline(
    loader: StreamingDataLoader,
    train_indices: Sequence[int],
    val_indices: Sequence[int] | None = None,
    test_indices: Sequence[int] | None = None,
    target_nrmse: float = 0.001,
    variance_target: float = 1.0,
    n_fields: int = 1,
    field_sizes: list[int] | None = None,
    block_size: int = 2,
    max_rank: int | None = None,
    output_dir: str | Path = "pca_streaming_run",
    progress: bool = True,
) -> dict:
    """Run the complete streaming PCA pipeline.

    1. Fit PCA via streaming (mean, Gram, eigendecompose)
    2. Compute training scores (Z_train = U * S)
    3. Compute holdout scores (Z_val, Z_test) via cross-Gram (same pass, no re-read)
    4. Compute basis vectors (V) one at a time, saving to disk
    5. Save everything

    Args:
        loader: data loader.
        train_indices: training sample indices.
        val_indices: validation sample indices (optional).
        test_indices: test sample indices (optional).
        target_nrmse: target reconstruction NRMSE.
        variance_target: initial variance target for rank selection.
        n_fields: number of physical fields.
        field_sizes: per-field sizes.
        block_size: Gram matrix block size.
        max_rank: maximum rank for basis computation.
        output_dir: directory for all outputs.
        progress: print progress.

    Returns:
        report: dict with results summary.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # Step 1: Fit PCA (with holdout cross-Gram computed during the Gram pass)
    holdout_requested = (val_indices is not None) or (test_indices is not None)

    if holdout_requested:
        pca, train_scores_full, val_scores_full, test_scores_full = fit_pca_streaming(
            loader, train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            variance_target=variance_target,
            n_fields=n_fields,
            field_sizes=field_sizes,
            block_size=block_size,
            progress=progress,
        )
    else:
        pca, train_scores_full = fit_pca_streaming(
            loader, train_indices,
            variance_target=variance_target,
            n_fields=n_fields,
            field_sizes=field_sizes,
            block_size=block_size,
            progress=progress,
        )
        val_scores_full = None
        test_scores_full = None

    # Determine how many basis vectors to compute
    S = pca.all_singular_values
    if max_rank is None:
        max_rank = min(50, len(S))
    max_rank = min(max_rank, len(S))

    # Streaming PCA writes the same nested per-split layout as the in-memory
    # path. Upstream loaders are arbitrary (HDF5, file-per-sample, etc.) so
    # X.npy is not mirrored — the user provides X separately if downstream
    # regression needs it.
    output_name = "z"

    def _write_streaming_split(split_name, Z_arr):
        split_dir = output_dir / f"data_{split_name}"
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

    Z_train = train_scores_full[:, :max_rank]
    _write_streaming_split("train", Z_train)

    Z_val = None
    Z_test = None
    if val_scores_full is not None:
        Z_val = val_scores_full[:, :max_rank]
        _write_streaming_split("val", Z_val)
        if progress:
            logger.info("Saved data_val/Y_%s.npy: shape %s", output_name, Z_val.shape)

    if test_scores_full is not None:
        Z_test = test_scores_full[:, :max_rank]
        _write_streaming_split("test", Z_test)
        if progress:
            logger.info("Saved data_test/Y_%s.npy: shape %s", output_name, Z_test.shape)

    # Step 3: Compute basis vectors
    # Get U from eigendecomposition (reconstruct from train_scores)
    # train_scores = U * S, so U = train_scores / S
    U_full = train_scores_full / S[np.newaxis, :]
    basis_dir = output_dir / "basis_vectors"
    compute_basis_vectors_streaming(
        loader, pca.mean, U_full, S,
        train_indices, str(basis_dir),
        rank=max_rank,
        component_scales=pca.component_scales,
        progress=progress,
    )

    # Step 4: Build full PCA result with basis (load from disk)
    basis = load_basis_vectors(basis_dir, max_rank)
    pca_full = PCAResult(
        mean=pca.mean,
        basis=basis,
        singular_values=S[:max_rank],
        all_singular_values=S,
        rank=max_rank,
        explained_variance=pca.explained_variance,
        feature_shape=pca.feature_shape,
        n_fields=n_fields,
        component_scales=pca.component_scales,
    )

    # Step 5: Save PCA
    pca_dir = output_dir / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    np.save(pca_dir / "mean.npy", pca_full.mean)
    np.save(pca_dir / "basis.npy", pca_full.basis)
    np.save(pca_dir / "singular_values.npy", pca_full.singular_values)
    np.save(pca_dir / "all_singular_values.npy", pca_full.all_singular_values)
    if pca_full.component_scales is not None:
        np.save(pca_dir / "component_scales.npy", pca_full.component_scales)
    info = {
        "rank": pca_full.rank,
        "explained_variance": pca_full.explained_variance,
        "feature_shape": list(pca_full.feature_shape),
        "n_fields": pca_full.n_fields,
        "streaming": True,
    }
    (pca_dir / "info.json").write_text(json.dumps(info, indent=2))

    # Step 6: Rank scan (using training scores and basis)
    report = {
        "n_train": len(train_indices),
        "feature_dim": pca.mean.shape[0],
        "n_fields": n_fields,
        "all_singular_values": S.tolist(),
        "max_rank_computed": max_rank,
        "target_nrmse": target_nrmse,
        "wall_time_s": time.time() - t_start,
    }

    # Compute cumulative variance
    cumvar = np.cumsum(S**2)
    total_var = cumvar[-1] if cumvar.size > 0 else 1.0

    rank_scan = []
    for r in range(1, max_rank + 1):
        cv = float(cumvar[r - 1] / total_var) if total_var > 0 else 1.0
        entry = {
            "rank": r,
            "cumulative_variance": cv,
        }
        rank_scan.append(entry)

    report["rank_scan"] = rank_scan

    # Record holdout info
    if val_indices is not None and len(val_indices) > 0:
        report["n_val"] = len(val_indices)
    if test_indices is not None and len(test_indices) > 0:
        report["n_test"] = len(test_indices)

    # Save report
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))

    # NRMSE per split isn't computed here (streaming avoids the reconstruction
    # pass on TB-scale fields); leave reconstruction empty.
    try:
        import dr_manifest
    except ImportError:
        from . import dr_manifest
    splits_written = ["train"]
    if Z_val is not None:
        splits_written.append("val")
    if Z_test is not None:
        splits_written.append("test")
    dr_manifest.write(
        output_dir, method="pca", rank=max_rank,
        feature_shape=pca_full.feature_shape,
        n_fields=n_fields, field_sizes=None,
        output_name=output_name,
        splits=splits_written,
        decoder={"kind": "pca", "path": "pca",
                 "load_fn": "pca.load_pca", "decode_fn": "pca.decode_pca"},
        reconstruction={},
        source={"report": "report.json", "streaming": True},
    )
    dr_manifest.write_pca_decode_companion(output_dir, str(Path(__file__).resolve().parent))

    if progress:
        logger.info("Pipeline complete in %.1f s. Output: %s", time.time() - t_start, output_dir)

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_loader_from_config(config_path: str) -> tuple[StreamingDataLoader, dict]:
    """Build a StreamingDataLoader from a JSON configuration file.

    Config format:
    {
        "type": "npy_directory" | "hdf5_field",
        "data_root": "/path/to/data",
        # For npy_directory:
        "pattern": "*.npy",
        # For hdf5_field:
        "file_pattern": "run_*.h5",
        "field_datasets": {"velocity": "/fields/velocity", ...},
        # Common:
        "train_indices": [0, 1, 2, ...],
        "val_indices": [100, 101, ...]
    }
    """
    with open(config_path) as f:
        config = json.load(f)

    loader_type = config["type"]

    if loader_type == "npy_directory":
        loader = NpyDirectoryLoader(
            config["data_root"],
            pattern=config.get("pattern", "*.npy"),
        )
    elif loader_type == "hdf5_field":
        data_root = Path(config["data_root"])
        file_pattern = config.get("file_pattern", "*.h5")
        files = sorted(data_root.glob(file_pattern))
        if not files:
            raise FileNotFoundError(
                f"No files matching '{file_pattern}' in {data_root}"
            )
        loader = HDF5FieldLoader(
            file_paths=files,
            field_datasets=config["field_datasets"],
        )
    else:
        raise ValueError(f"Unknown loader type: {loader_type}")

    return loader, config


if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Streaming PCA: fit on massive data without loading all into memory.",
    )
    parser.add_argument(
        "--loader-config", required=True,
        help="JSON file describing the data loader.",
    )
    parser.add_argument("--target-nrmse", type=float, default=0.001)
    parser.add_argument("--variance-target", type=float, default=1.0)
    parser.add_argument("--n-fields", type=int, default=1)
    parser.add_argument(
        "--field-sizes", default=None,
        help="Comma-separated contiguous field block sizes.",
    )
    parser.add_argument("--block-size", type=int, default=2)
    parser.add_argument("--max-rank", type=int, default=None)
    parser.add_argument("--output-dir", default="pca_streaming_run")
    args = parser.parse_args()

    loader, config = _build_loader_from_config(args.loader_config)

    train_indices = config.get("train_indices")
    val_indices = config.get("val_indices")
    test_indices = config.get("test_indices")

    field_sizes = None
    if args.field_sizes:
        field_sizes = [int(x) for x in args.field_sizes.split(",")]

    report = run_streaming_pca_pipeline(
        loader=loader,
        train_indices=train_indices or list(range(len(loader))),
        val_indices=val_indices,
        test_indices=test_indices,
        target_nrmse=args.target_nrmse,
        variance_target=args.variance_target,
        n_fields=args.n_fields,
        field_sizes=field_sizes,
        block_size=args.block_size,
        max_rank=args.max_rank,
        output_dir=args.output_dir,
    )

    print(json.dumps(report, indent=2, default=str))
