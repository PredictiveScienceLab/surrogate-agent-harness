"""Tests for streaming PCA — verify streaming matches in-memory results.

Tests:
1. Streaming mean matches np.mean
2. Streaming Gram matrix matches Y_centered @ Y_centered.T
3. Streaming field scales match compute_field_scales
4. fit_pca_streaming matches fit_pca (singular values, explained variance)
5. Training scores Z_train = U * S match encode_pca(pca, Y_train)
6. Basis vectors match fit_pca.basis
7. Encode via streaming matches encode_pca
8. NpyDirectoryLoader round-trip
9. InMemoryLoader identity
10. Multi-field normalization streaming vs in-memory
11. Parallel Gram matrix matches serial
12. Edge cases: constant data, single sample, rank-1 data
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Add scripts directory to path so imports work
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from pca_streaming import (
    InMemoryLoader,
    NpyDirectoryLoader,
    StreamingDataLoader,
    _eigen_gram,
    compute_basis_vectors_streaming,
    encode_holdout_from_cross_gram,
    encode_pca_streaming,
    encode_pca_streaming_train,
    fit_pca_streaming,
    load_basis_vectors,
    streaming_field_scales,
    streaming_gram_matrix,
    streaming_gram_matrix_with_cross,
    streaming_mean,
)

# Import in-memory PCA for comparison
from pca import PCAResult, encode_pca, fit_pca


def _make_synthetic_data(n=20, p=100, rank=5, seed=42):
    """Create synthetic low-rank data for testing."""
    rng = np.random.default_rng(seed)
    # Low-rank: Y = A @ B + noise
    A = rng.standard_normal((n, rank))
    B = rng.standard_normal((rank, p))
    noise = rng.standard_normal((n, p)) * 0.01
    Y = A @ B + noise
    return Y.astype(np.float64)


def _make_multifield_data(n=20, p1=50, p2=30, seed=42):
    """Create multi-field data where field 1 has much larger magnitude."""
    rng = np.random.default_rng(seed)
    field1 = rng.standard_normal((n, p1)) * 1000.0  # large scale
    field2 = rng.standard_normal((n, p2)) * 0.01     # small scale
    return np.hstack([field1, field2]).astype(np.float64)


class TestStreamingMean:
    def test_matches_numpy(self):
        Y = _make_synthetic_data(n=30, p=200)
        loader = InMemoryLoader(Y)
        mean_streaming = streaming_mean(loader)
        mean_numpy = Y.mean(axis=0)
        np.testing.assert_allclose(mean_streaming, mean_numpy, atol=1e-12)

    def test_subset_indices(self):
        Y = _make_synthetic_data(n=30, p=200)
        loader = InMemoryLoader(Y)
        indices = [0, 5, 10, 15, 20]
        mean_streaming = streaming_mean(loader, indices)
        mean_numpy = Y[indices].mean(axis=0)
        np.testing.assert_allclose(mean_streaming, mean_numpy, atol=1e-12)

    def test_single_sample(self):
        Y = _make_synthetic_data(n=30, p=200)
        loader = InMemoryLoader(Y)
        mean_streaming = streaming_mean(loader, [7])
        np.testing.assert_allclose(mean_streaming, Y[7], atol=1e-15)


class TestStreamingGramMatrix:
    def test_matches_direct(self):
        """Streaming Gram matrix should match Y_centered @ Y_centered.T."""
        Y = _make_synthetic_data(n=15, p=500)
        loader = InMemoryLoader(Y)
        indices = list(range(15))

        mean_stream, G_stream = streaming_gram_matrix(
            loader, indices, block_size=3, progress=False,
        )

        # Direct computation
        mean_direct = Y.mean(axis=0)
        Y_centered = Y - mean_direct
        G_direct = Y_centered @ Y_centered.T

        np.testing.assert_allclose(mean_stream, mean_direct, atol=1e-12)
        np.testing.assert_allclose(G_stream, G_direct, atol=1e-8)

    def test_block_size_1(self):
        """Block size 1 should still work (load one sample at a time)."""
        Y = _make_synthetic_data(n=10, p=200)
        loader = InMemoryLoader(Y)
        _, G1 = streaming_gram_matrix(loader, block_size=1, progress=False)
        _, G5 = streaming_gram_matrix(loader, block_size=5, progress=False)
        np.testing.assert_allclose(G1, G5, atol=1e-10)

    def test_symmetry(self):
        """Gram matrix must be symmetric."""
        Y = _make_synthetic_data(n=12, p=300)
        loader = InMemoryLoader(Y)
        _, G = streaming_gram_matrix(loader, block_size=4, progress=False)
        np.testing.assert_allclose(G, G.T, atol=1e-15)

    def test_positive_semidefinite(self):
        """Gram matrix must be positive semidefinite."""
        Y = _make_synthetic_data(n=12, p=300)
        loader = InMemoryLoader(Y)
        _, G = streaming_gram_matrix(loader, block_size=3, progress=False)
        eigenvalues = np.linalg.eigvalsh(G)
        # All eigenvalues should be >= -epsilon (numerical tolerance)
        assert np.all(eigenvalues > -1e-10), f"Negative eigenvalue: {eigenvalues.min()}"

    def test_with_component_scales(self):
        """Gram with component_scales matches manual centering+scaling."""
        Y = _make_multifield_data(n=10, p1=50, p2=30)
        loader = InMemoryLoader(Y)
        mean = Y.mean(axis=0)
        scales = np.ones(80)
        scales[:50] = np.std(Y[:, :50])
        scales[50:] = np.std(Y[:, 50:])

        _, G_stream = streaming_gram_matrix(
            loader, mean=mean, component_scales=scales,
            block_size=3, progress=False,
        )

        Y_centered = (Y - mean) / scales
        G_direct = Y_centered @ Y_centered.T
        np.testing.assert_allclose(G_stream, G_direct, atol=1e-8)

    def test_precomputed_mean(self):
        """Passing precomputed mean should skip mean computation."""
        Y = _make_synthetic_data(n=10, p=200)
        loader = InMemoryLoader(Y)
        mean = Y.mean(axis=0)

        mean_out, G = streaming_gram_matrix(
            loader, mean=mean, block_size=2, progress=False,
        )

        # mean_out should be the same as the precomputed mean
        np.testing.assert_array_equal(mean_out, mean)


class TestStreamingFieldScales:
    def test_matches_compute_field_scales(self):
        """Streaming field scales should match prepare.compute_field_scales."""
        from prepare import compute_field_scales as cfs_inmem

        Y = _make_multifield_data(n=20, p1=50, p2=30)
        loader = InMemoryLoader(Y)
        mean = Y.mean(axis=0)

        scales_stream = streaming_field_scales(
            loader, list(range(20)), mean,
            n_fields=2, field_sizes=[50, 30],
        )

        scales_inmem = cfs_inmem(Y, n_fields=2, field_sizes=[50, 30])

        np.testing.assert_allclose(scales_stream, scales_inmem, atol=1e-10)


class TestEigenGram:
    def test_matches_svd_snapshots(self):
        """_eigen_gram should give same singular values as _svd_snapshots."""
        from pca import _svd_snapshots

        Y = _make_synthetic_data(n=15, p=500)
        Y_centered = Y - Y.mean(axis=0)
        G = Y_centered @ Y_centered.T

        S_snap, _ = _svd_snapshots(Y_centered)
        S_gram, U_gram = _eigen_gram(G)

        # Singular values should match
        min_len = min(len(S_snap), len(S_gram))
        np.testing.assert_allclose(
            S_gram[:min_len], S_snap[:min_len], rtol=1e-10,
        )


class TestFitPCAStreaming:
    def test_singular_values_match(self):
        """Streaming PCA should produce same singular values as in-memory PCA."""
        Y = _make_synthetic_data(n=20, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=1.0)
        pca_stream, _ = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        # Compare singular values
        min_len = min(
            len(pca_inmem.all_singular_values),
            len(pca_stream.all_singular_values),
        )
        np.testing.assert_allclose(
            pca_stream.all_singular_values[:min_len],
            pca_inmem.all_singular_values[:min_len],
            rtol=1e-8,
        )

    def test_mean_matches(self):
        """Streaming PCA mean should match in-memory PCA mean."""
        Y = _make_synthetic_data(n=20, p=200)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=1.0)
        pca_stream, _ = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        np.testing.assert_allclose(pca_stream.mean, pca_inmem.mean, atol=1e-12)

    def test_explained_variance_matches(self):
        """Explained variance should match."""
        Y = _make_synthetic_data(n=20, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=0.999)
        pca_stream, _ = fit_pca_streaming(
            loader, variance_target=0.999, progress=False,
        )

        # Ranks should match
        assert pca_stream.rank == pca_inmem.rank, (
            f"Rank mismatch: stream={pca_stream.rank} vs inmem={pca_inmem.rank}"
        )

        np.testing.assert_allclose(
            pca_stream.explained_variance,
            pca_inmem.explained_variance,
            atol=1e-6,
        )

    def test_train_scores_match(self):
        """Training scores Z = U*S should match encode_pca results."""
        Y = _make_synthetic_data(n=20, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=0.999)
        pca_stream, train_scores = fit_pca_streaming(
            loader, variance_target=0.999, progress=False,
        )

        Z_inmem = np.array(encode_pca(pca_inmem, Y))

        # Scores should match up to sign flips in eigenvectors
        for k in range(pca_stream.rank):
            # Check if column k matches or is negated
            corr = np.corrcoef(train_scores[:, k], Z_inmem[:, k])[0, 1]
            assert abs(corr) > 0.999, (
                f"Score column {k}: correlation={corr:.4f} (expected ~1.0 or ~-1.0)"
            )

    def test_with_train_indices(self):
        """fit_pca_streaming should work with explicit train indices."""
        Y = _make_synthetic_data(n=30, p=200)
        loader = InMemoryLoader(Y)
        train_idx = list(range(0, 20))

        pca_inmem = fit_pca(Y[train_idx], variance_target=0.999)
        pca_stream, _ = fit_pca_streaming(
            loader, train_indices=train_idx,
            variance_target=0.999, progress=False,
        )

        min_len = min(
            len(pca_inmem.all_singular_values),
            len(pca_stream.all_singular_values),
        )
        np.testing.assert_allclose(
            pca_stream.all_singular_values[:min_len],
            pca_inmem.all_singular_values[:min_len],
            rtol=1e-8,
        )


class TestBasisVectors:
    def test_basis_vectors_match(self):
        """Streaming basis vectors should match fit_pca basis (up to sign)."""
        Y = _make_synthetic_data(n=15, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=1.0)
        pca_stream, train_scores = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            S = pca_stream.all_singular_values
            rank = pca_stream.rank
            U = train_scores / S[np.newaxis, :]

            compute_basis_vectors_streaming(
                loader, pca_stream.mean, U, S,
                list(range(15)), tmpdir,
                rank=rank,
                progress=False,
            )

            basis_stream = load_basis_vectors(tmpdir, rank)

            # Compare basis vectors (up to sign)
            for k in range(min(rank, pca_inmem.rank)):
                dot = abs(np.dot(basis_stream[k], pca_inmem.basis[k]))
                assert dot > 0.99, (
                    f"Basis vector {k}: |dot|={dot:.4f} (expected ~1.0)"
                )

    def test_basis_vectors_orthonormal(self):
        """Basis vectors should be approximately orthonormal."""
        Y = _make_synthetic_data(n=15, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_stream, train_scores = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            S = pca_stream.all_singular_values
            U = train_scores / S[np.newaxis, :]

            rank = min(5, pca_stream.rank)
            compute_basis_vectors_streaming(
                loader, pca_stream.mean, U, S,
                list(range(15)), tmpdir,
                rank=rank,
                progress=False,
            )

            basis = load_basis_vectors(tmpdir, rank)

            # Check orthonormality: V @ V.T should be identity
            gram = basis @ basis.T
            np.testing.assert_allclose(gram, np.eye(rank), atol=1e-6)


class TestEncodeStreaming:
    def test_encode_matches_inmemory(self):
        """Streaming encoding should match in-memory encoding."""
        Y = _make_synthetic_data(n=20, p=500, rank=5)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=0.999)
        pca_stream, train_scores = fit_pca_streaming(
            loader, variance_target=0.999, progress=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            S = pca_stream.all_singular_values
            rank = pca_stream.rank
            U = train_scores / S[np.newaxis, :]

            compute_basis_vectors_streaming(
                loader, pca_stream.mean, U, S,
                list(range(20)), tmpdir,
                rank=rank,
                progress=False,
            )

            # Encode all samples via streaming
            Z_stream = encode_pca_streaming(
                loader, pca_stream.mean, tmpdir,
                list(range(20)),
                rank=pca_stream.rank,
            )

            # Encode via in-memory
            Z_inmem = np.array(encode_pca(pca_inmem, Y))

            # Should match (up to sign flips)
            for k in range(pca_stream.rank):
                corr = np.corrcoef(Z_stream[:, k], Z_inmem[:, k])[0, 1]
                assert abs(corr) > 0.999, (
                    f"Encode column {k}: correlation={corr:.4f}"
                )


class TestNpyDirectoryLoader:
    def test_round_trip(self):
        """Save .npy files, load with NpyDirectoryLoader, verify data."""
        Y = _make_synthetic_data(n=10, p=200)

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(10):
                np.save(os.path.join(tmpdir, f"sample_{i:03d}.npy"), Y[i])

            loader = NpyDirectoryLoader(tmpdir)
            assert len(loader) == 10

            for i in range(10):
                loaded = loader.load_sample(i)
                np.testing.assert_allclose(loaded, Y[i], atol=1e-15)

    def test_feature_dim(self):
        """feature_dim property should match data dimension."""
        Y = _make_synthetic_data(n=5, p=150)

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(5):
                np.save(os.path.join(tmpdir, f"s_{i}.npy"), Y[i])

            loader = NpyDirectoryLoader(tmpdir)
            assert loader.feature_dim == 150


class TestMultiFieldStreaming:
    def test_multifield_singular_values(self):
        """Multi-field streaming PCA should match in-memory multi-field PCA."""
        Y = _make_multifield_data(n=20, p1=50, p2=30)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=1.0, n_fields=2, field_sizes=[50, 30])
        pca_stream, _ = fit_pca_streaming(
            loader, variance_target=1.0,
            n_fields=2, field_sizes=[50, 30],
            progress=False,
        )

        min_len = min(
            len(pca_inmem.all_singular_values),
            len(pca_stream.all_singular_values),
        )
        np.testing.assert_allclose(
            pca_stream.all_singular_values[:min_len],
            pca_inmem.all_singular_values[:min_len],
            rtol=1e-6,
        )

    def test_multifield_scales_match(self):
        """Streaming field scales should match in-memory field scales."""
        Y = _make_multifield_data(n=20, p1=50, p2=30)
        loader = InMemoryLoader(Y)

        pca_inmem = fit_pca(Y, variance_target=1.0, n_fields=2, field_sizes=[50, 30])
        pca_stream, _ = fit_pca_streaming(
            loader, variance_target=1.0,
            n_fields=2, field_sizes=[50, 30],
            progress=False,
        )

        assert pca_inmem.component_scales is not None
        assert pca_stream.component_scales is not None
        np.testing.assert_allclose(
            pca_stream.component_scales,
            pca_inmem.component_scales,
            atol=1e-10,
        )


class TestStreamingCrossGram:
    def test_cross_gram_matches_direct(self):
        """Cross-Gram from streaming should match direct computation."""
        Y = _make_synthetic_data(n=30, p=500, rank=5)
        loader = InMemoryLoader(Y)
        train_idx = list(range(20))
        holdout_idx = list(range(20, 30))

        mean_s, G_train_s, G_cross_s = streaming_gram_matrix_with_cross(
            loader, train_idx, holdout_idx,
            block_size=4, progress=False,
        )

        # Direct computation
        mean_direct = Y[train_idx].mean(axis=0)
        Y_train_c = Y[train_idx] - mean_direct
        Y_holdout_c = Y[holdout_idx] - mean_direct

        G_train_d = Y_train_c @ Y_train_c.T
        G_cross_d = Y_holdout_c @ Y_train_c.T

        np.testing.assert_allclose(mean_s, mean_direct, atol=1e-12)
        np.testing.assert_allclose(G_train_s, G_train_d, atol=1e-8)
        np.testing.assert_allclose(G_cross_s, G_cross_d, atol=1e-8)

    def test_cross_gram_with_scales(self):
        """Cross-Gram should respect component_scales."""
        Y = _make_multifield_data(n=20, p1=50, p2=30)
        loader = InMemoryLoader(Y)
        train_idx = list(range(15))
        holdout_idx = list(range(15, 20))

        mean = Y[train_idx].mean(axis=0)
        scales = np.ones(80)
        scales[:50] = np.std(Y[train_idx, :50])
        scales[50:] = np.std(Y[train_idx, 50:])

        _, G_train_s, G_cross_s = streaming_gram_matrix_with_cross(
            loader, train_idx, holdout_idx,
            mean=mean, component_scales=scales,
            block_size=3, progress=False,
        )

        Y_train_c = (Y[train_idx] - mean) / scales
        Y_holdout_c = (Y[holdout_idx] - mean) / scales
        G_train_d = Y_train_c @ Y_train_c.T
        G_cross_d = Y_holdout_c @ Y_train_c.T

        np.testing.assert_allclose(G_train_s, G_train_d, atol=1e-8)
        np.testing.assert_allclose(G_cross_s, G_cross_d, atol=1e-8)

    def test_train_gram_matches_original(self):
        """Training Gram from with_cross should match the original streaming_gram_matrix."""
        Y = _make_synthetic_data(n=20, p=300, rank=5)
        loader = InMemoryLoader(Y)
        train_idx = list(range(15))
        holdout_idx = list(range(15, 20))

        _, G_orig = streaming_gram_matrix(
            loader, train_idx, block_size=3, progress=False,
        )

        _, G_new, _ = streaming_gram_matrix_with_cross(
            loader, train_idx, holdout_idx,
            block_size=3, progress=False,
        )

        np.testing.assert_allclose(G_new, G_orig, atol=1e-10)

    def test_no_holdout_returns_none(self):
        """When holdout_indices is None, G_cross should be None."""
        Y = _make_synthetic_data(n=10, p=100)
        loader = InMemoryLoader(Y)
        train_idx = list(range(10))

        _, G_train, G_cross = streaming_gram_matrix_with_cross(
            loader, train_idx, holdout_indices=None,
            block_size=3, progress=False,
        )

        assert G_cross is None
        assert G_train.shape == (10, 10)


class TestEncodeHoldoutFromCrossGram:
    def test_holdout_encoding_matches_inmemory(self):
        """Holdout encoding via cross-Gram should match in-memory PCA encoding."""
        Y = _make_synthetic_data(n=30, p=500, rank=5)
        train_idx = list(range(20))
        holdout_idx = list(range(20, 30))

        # In-memory PCA (ground truth)
        pca_inmem = fit_pca(Y[train_idx], variance_target=1.0)
        Z_holdout_inmem = np.array(encode_pca(pca_inmem, Y[holdout_idx]))

        # Streaming with cross-Gram
        loader = InMemoryLoader(Y)
        pca_s, train_scores_s, holdout_scores_s, _ = fit_pca_streaming(
            loader, train_idx,
            val_indices=holdout_idx,
            variance_target=1.0,
            progress=False,
        )

        assert holdout_scores_s is not None
        assert holdout_scores_s.shape[0] == 10  # n_holdout

        # Compare (up to sign flips)
        rank = min(pca_inmem.rank, holdout_scores_s.shape[1])
        for k in range(rank):
            corr = np.corrcoef(holdout_scores_s[:, k], Z_holdout_inmem[:, k])[0, 1]
            assert abs(corr) > 0.999, (
                f"Holdout score column {k}: correlation={corr:.4f} (expected ~1.0 or ~-1.0)"
            )

    def test_holdout_encoding_both_val_and_test(self):
        """Both val and test scores should be returned correctly."""
        Y = _make_synthetic_data(n=30, p=300, rank=5)
        train_idx = list(range(20))
        val_idx = list(range(20, 25))
        test_idx = list(range(25, 30))

        loader = InMemoryLoader(Y)
        pca_s, train_scores, val_scores, test_scores = fit_pca_streaming(
            loader, train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            variance_target=1.0,
            progress=False,
        )

        assert val_scores is not None
        assert test_scores is not None
        assert val_scores.shape[0] == 5
        assert test_scores.shape[0] == 5
        assert train_scores.shape[0] == 20

        # Verify shapes match
        n_components = train_scores.shape[1]
        assert val_scores.shape[1] == n_components
        assert test_scores.shape[1] == n_components

    def test_backward_compatible_no_holdout(self):
        """Without holdout indices, fit_pca_streaming returns 2-tuple (backward compat)."""
        Y = _make_synthetic_data(n=20, p=200, rank=5)
        loader = InMemoryLoader(Y)

        result = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        assert len(result) == 2
        pca, train_scores = result
        assert train_scores.shape[0] == 20

    def test_empty_holdout_returns_4tuple(self):
        """Providing val_indices=[] should return 4-tuple with None/empty val_scores."""
        Y = _make_synthetic_data(n=20, p=200, rank=5)
        loader = InMemoryLoader(Y)

        result = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
            val_indices=[], test_indices=[],
        )

        # Should return 4-tuple because holdout was *requested* (even if empty)
        assert len(result) == 4
        pca, train_scores, val_scores, test_scores = result
        assert train_scores.shape[0] == 20
        # val_scores and test_scores should be None (empty list => no samples)
        assert val_scores is None
        assert test_scores is None

    def test_encode_holdout_from_cross_gram_directly(self):
        """Test the encode_holdout_from_cross_gram function directly."""
        Y = _make_synthetic_data(n=25, p=500, rank=5)
        train_idx = list(range(20))
        holdout_idx = list(range(20, 25))

        loader = InMemoryLoader(Y)

        # Build cross-Gram
        mean_s, G_train, G_cross = streaming_gram_matrix_with_cross(
            loader, train_idx, holdout_idx,
            block_size=4, progress=False,
        )

        # Eigendecompose
        S, U = _eigen_gram(G_train)

        # Encode holdout
        Z_holdout = encode_holdout_from_cross_gram(G_cross, U, S)
        assert Z_holdout.shape == (5, len(S))

        # Compare with in-memory encoding
        pca_inmem = fit_pca(Y[train_idx], variance_target=1.0)
        Z_holdout_inmem = np.array(encode_pca(pca_inmem, Y[holdout_idx]))

        rank = min(pca_inmem.rank, Z_holdout.shape[1])
        for k in range(rank):
            corr = np.corrcoef(Z_holdout[:, k], Z_holdout_inmem[:, k])[0, 1]
            assert abs(corr) > 0.999, (
                f"Direct cross-Gram encode column {k}: corr={corr:.4f}"
            )

    def test_constant_data_holdout(self):
        """Constant data with holdout should return empty scores."""
        Y = np.ones((15, 50), dtype=np.float64) * 2.71
        loader = InMemoryLoader(Y)
        train_idx = list(range(10))
        val_idx = list(range(10, 15))

        pca, train_scores, val_scores, test_scores = fit_pca_streaming(
            loader, train_idx,
            val_indices=val_idx,
            variance_target=1.0,
            progress=False,
        )

        assert pca.rank == 0
        assert train_scores.shape == (10, 0)
        assert val_scores.shape == (5, 0)
        assert test_scores is None


class TestEdgeCases:
    def test_constant_data(self):
        """Constant data should yield rank 0."""
        Y = np.ones((10, 50), dtype=np.float64) * 3.14
        loader = InMemoryLoader(Y)

        pca, scores = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        assert pca.rank == 0
        assert scores.shape == (10, 0)

    def test_two_samples(self):
        """Two samples should yield rank 1 (after centering, rank <= n-1)."""
        rng = np.random.default_rng(123)
        Y = rng.standard_normal((2, 100))
        loader = InMemoryLoader(Y)

        pca, scores = fit_pca_streaming(
            loader, variance_target=1.0, progress=False,
        )

        assert pca.rank == 1
        assert scores.shape == (2, 1)

    def test_rank_1_data(self):
        """Data that's mean + scalar * direction should yield rank 1."""
        rng = np.random.default_rng(99)
        direction = rng.standard_normal(200)
        direction /= np.linalg.norm(direction)
        scalars = rng.standard_normal(10)
        mean = rng.standard_normal(200)
        Y = mean[None, :] + scalars[:, None] * direction[None, :]

        loader = InMemoryLoader(Y)
        pca, scores = fit_pca_streaming(
            loader, variance_target=0.999, progress=False,
        )

        assert pca.rank == 1


class TestFullPipeline:
    def test_pipeline_with_npy_files(self):
        """Full pipeline with NpyDirectoryLoader should produce valid outputs."""
        Y = _make_synthetic_data(n=20, p=300, rank=5)

        with tempfile.TemporaryDirectory() as datadir, \
             tempfile.TemporaryDirectory() as outdir:
            # Save data as .npy files
            for i in range(20):
                np.save(os.path.join(datadir, f"sample_{i:03d}.npy"), Y[i])

            loader = NpyDirectoryLoader(datadir)
            train_idx = list(range(16))
            val_idx = list(range(16, 20))

            report = run_streaming_pca_pipeline(
                loader=loader,
                train_indices=train_idx,
                val_indices=val_idx,
                target_nrmse=0.01,
                max_rank=10,
                output_dir=outdir,
                progress=False,
            )

            # Check outputs exist (nested per-split layout)
            assert Path(outdir, "data_train", "Y_z.npy").exists()
            assert Path(outdir, "data_train", "meta.json").exists()
            assert Path(outdir, "data_val", "Y_z.npy").exists()
            assert Path(outdir, "pca", "mean.npy").exists()
            assert Path(outdir, "pca", "basis.npy").exists()
            assert Path(outdir, "pca", "info.json").exists()
            assert Path(outdir, "report.json").exists()

            # Check shapes
            Z_train = np.load(os.path.join(outdir, "data_train", "Y_z.npy"))
            Z_val = np.load(os.path.join(outdir, "data_val", "Y_z.npy"))
            assert Z_train.shape[0] == 16
            assert Z_val.shape[0] == 4
            assert Z_train.shape[1] <= 10
            assert Z_val.shape[1] <= 10

            # Check report
            assert report["n_train"] == 16
            assert "rank_scan" in report

    def test_pipeline_with_val_and_test(self):
        """Pipeline should save Z_train, Z_val, Z_test when both are provided."""
        Y = _make_synthetic_data(n=30, p=300, rank=5)

        with tempfile.TemporaryDirectory() as datadir, \
             tempfile.TemporaryDirectory() as outdir:
            for i in range(30):
                np.save(os.path.join(datadir, f"sample_{i:03d}.npy"), Y[i])

            loader = NpyDirectoryLoader(datadir)
            train_idx = list(range(20))
            val_idx = list(range(20, 25))
            test_idx = list(range(25, 30))

            report = run_streaming_pca_pipeline(
                loader=loader,
                train_indices=train_idx,
                val_indices=val_idx,
                test_indices=test_idx,
                target_nrmse=0.01,
                max_rank=10,
                output_dir=outdir,
                progress=False,
            )

            # Check all outputs exist (nested per-split layout)
            assert Path(outdir, "data_train", "Y_z.npy").exists()
            assert Path(outdir, "data_val", "Y_z.npy").exists()
            assert Path(outdir, "data_test", "Y_z.npy").exists()

            # Check shapes
            Z_train = np.load(os.path.join(outdir, "data_train", "Y_z.npy"))
            Z_val = np.load(os.path.join(outdir, "data_val", "Y_z.npy"))
            Z_test = np.load(os.path.join(outdir, "data_test", "Y_z.npy"))
            assert Z_train.shape[0] == 20
            assert Z_val.shape[0] == 5
            assert Z_test.shape[0] == 5
            assert Z_train.shape[1] == Z_val.shape[1] == Z_test.shape[1]

            # Check report
            assert report["n_train"] == 20
            assert report["n_val"] == 5
            assert report["n_test"] == 5

    def test_pipeline_holdout_scores_match_inmemory(self):
        """Pipeline holdout scores should match in-memory PCA encoding."""
        Y = _make_synthetic_data(n=25, p=300, rank=5)

        with tempfile.TemporaryDirectory() as datadir, \
             tempfile.TemporaryDirectory() as outdir:
            for i in range(25):
                np.save(os.path.join(datadir, f"sample_{i:03d}.npy"), Y[i])

            loader = NpyDirectoryLoader(datadir)
            train_idx = list(range(20))
            val_idx = list(range(20, 25))

            report = run_streaming_pca_pipeline(
                loader=loader,
                train_indices=train_idx,
                val_indices=val_idx,
                target_nrmse=0.01,
                max_rank=10,
                output_dir=outdir,
                progress=False,
            )

            Z_val_saved = np.load(os.path.join(outdir, "data_val", "Y_z.npy"))

            # In-memory ground truth
            pca_inmem = fit_pca(Y[train_idx], variance_target=1.0)
            Z_val_inmem = np.array(encode_pca(pca_inmem, Y[val_idx]))

            # Compare (up to sign flips, truncated to max_rank)
            rank = min(Z_val_saved.shape[1], Z_val_inmem.shape[1])
            for k in range(rank):
                corr = np.corrcoef(Z_val_saved[:, k], Z_val_inmem[:, k])[0, 1]
                assert abs(corr) > 0.999, (
                    f"Pipeline val score column {k}: corr={corr:.4f}"
                )


# Need to import this at the end since it depends on functions already imported
from pca_streaming import run_streaming_pca_pipeline


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestStreamingMean,
        TestStreamingGramMatrix,
        TestStreamingFieldScales,
        TestEigenGram,
        TestFitPCAStreaming,
        TestBasisVectors,
        TestEncodeStreaming,
        TestNpyDirectoryLoader,
        TestMultiFieldStreaming,
        TestStreamingCrossGram,
        TestEncodeHoldoutFromCrossGram,
        TestEdgeCases,
        TestFullPipeline,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    for cls in test_classes:
        instance = cls()
        for name in dir(instance):
            if name.startswith("test_"):
                total += 1
                test_name = f"{cls.__name__}.{name}"
                try:
                    getattr(instance, name)()
                    passed += 1
                    print(f"  PASS: {test_name}")
                except Exception as e:
                    failed += 1
                    errors.append((test_name, traceback.format_exc()))
                    print(f"  FAIL: {test_name}: {e}")

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print(f"\nFailures:")
        for name, tb in errors:
            print(f"\n--- {name} ---")
            print(tb)

    sys.exit(0 if failed == 0 else 1)
