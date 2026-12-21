"""run.py pca layout + split honoring.

After the unified-layout refactor:
  - DR writes a nested per-split layout (data_train/, data_val/, data_test/)
    instead of flat Z_*.npy + train_indices.npy.
  - The manifest carries output_name + splits, not scores/indices.
  - External train/val/test indices are still honored (raw-Y mode).
  - A new `from_surrogate` directive consumes a surrogate-modeling workspace
    and mirrors its X.npy into the DR output so the chain composes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run as dr_run  # noqa: E402
from _dr_internals import DataSpec  # noqa: E402


# ---------------------------------------------------------------------------
# Raw-Y mode: external split indices
# ---------------------------------------------------------------------------

def _make_flat_data(tmp_path, n=60, p=40, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((n, p)).astype(np.float64)
    perm = rng.permutation(n)
    train_idx = perm[:int(0.7 * n)]
    val_idx = perm[int(0.7 * n):int(0.9 * n)]
    test_idx = perm[int(0.9 * n):]
    np.save(tmp_path / "Y.npy", Y)
    np.save(tmp_path / "train_indices.npy", train_idx)
    np.save(tmp_path / "val_indices.npy", val_idx)
    np.save(tmp_path / "test_indices.npy", test_idx)
    return Y, train_idx, val_idx, test_idx


def _assert_split_dir(out, split, n_expected, output_name="z"):
    split_dir = out / f"data_{split}"
    assert split_dir.exists(), f"missing {split_dir}"
    z = np.load(split_dir / f"Y_{output_name}.npy")
    assert z.shape[0] == n_expected
    meta = json.loads((split_dir / "meta.json").read_text())
    assert output_name in meta["outputs"]
    assert meta["n_samples"] == n_expected
    return z


def test_external_three_way_split_emits_test_dir(tmp_path):
    Y, train_idx, val_idx, test_idx = _make_flat_data(tmp_path)

    data_spec = DataSpec(
        name="curves",
        data_path=str(tmp_path / "Y.npy"),
        feature_shape=(40,),
        train_indices_path=str(tmp_path / "train_indices.npy"),
        val_indices_path=str(tmp_path / "val_indices.npy"),
        test_indices_path=str(tmp_path / "test_indices.npy"),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "run")}

    dr_run.do_pca(data_spec, config)
    out = Path(config["output_dir"])

    manifest = json.loads((out / "dr_manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["kind"] == "dr_manifest"
    assert manifest["splits"] == ["train", "val", "test"]
    assert manifest["output_name"] == "z"
    assert manifest["reconstruction"]["test_nrmse"] is not None

    _assert_split_dir(out, "train", len(train_idx))
    _assert_split_dir(out, "val", len(val_idx))
    _assert_split_dir(out, "test", len(test_idx))

    # Raw-Y mode has no upstream X, so X.npy must not be present
    assert not (out / "data_train" / "X.npy").exists()


def test_external_two_way_split_no_test(tmp_path):
    """train+val indices but no test indices: no data_test/ and no test_nrmse."""
    _make_flat_data(tmp_path)
    data_spec = DataSpec(
        name="curves",
        data_path=str(tmp_path / "Y.npy"),
        feature_shape=(40,),
        train_indices_path=str(tmp_path / "train_indices.npy"),
        val_indices_path=str(tmp_path / "val_indices.npy"),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "run")}

    dr_run.do_pca(data_spec, config)
    out = Path(config["output_dir"])
    manifest = json.loads((out / "dr_manifest.json").read_text())
    assert manifest["splits"] == ["train", "val"]
    assert manifest["reconstruction"].get("test_nrmse") is None
    assert not (out / "data_test").exists()


def test_partial_external_split_rejected(tmp_path):
    """Supplying only train indices without val is a usage error."""
    _make_flat_data(tmp_path)
    data_spec = DataSpec(
        name="curves",
        data_path=str(tmp_path / "Y.npy"),
        feature_shape=(40,),
        train_indices_path=str(tmp_path / "train_indices.npy"),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "run")}
    with pytest.raises(ValueError, match="train_indices_path and"):
        dr_run.do_pca(data_spec, config)


def test_cli_overrides_data_spec(tmp_path):
    """Config-level index paths (CLI overrides) win over data_spec values."""
    _, train_idx, val_idx, test_idx = _make_flat_data(tmp_path)

    data_spec = DataSpec(
        name="curves",
        data_path=str(tmp_path / "Y.npy"),
        feature_shape=(40,),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "run"),
              "train_indices_path": str(tmp_path / "train_indices.npy"),
              "val_indices_path": str(tmp_path / "val_indices.npy"),
              "test_indices_path": str(tmp_path / "test_indices.npy")}

    dr_run.do_pca(data_spec, config)
    out = Path(config["output_dir"])
    z_test = np.load(out / "data_test" / "Y_z.npy")
    assert z_test.shape[0] == len(test_idx)


def test_no_external_split_still_works(tmp_path):
    """No external indices -> internal val_fraction split, no data_test/."""
    _make_flat_data(tmp_path)
    data_spec = DataSpec(
        name="curves",
        data_path=str(tmp_path / "Y.npy"),
        feature_shape=(40,),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "run")}
    dr_run.do_pca(data_spec, config)
    out = Path(config["output_dir"])
    assert (out / "data_train" / "Y_z.npy").exists()
    assert (out / "data_val" / "Y_z.npy").exists()
    assert not (out / "data_test").exists()


# ---------------------------------------------------------------------------
# from_surrogate: consume a surrogate-modeling workspace
# ---------------------------------------------------------------------------

def _make_sm_workspace(root, d_in=3, field=8):
    """Write a synthetic surrogate-modeling-format workspace under `root`."""
    def write_split(name, n, seed):
        p = root / name
        p.mkdir(parents=True, exist_ok=True)
        r = np.random.default_rng(seed)
        X = r.uniform(-1, 1, size=(n, d_in)).astype(np.float64)
        t = np.linspace(0, 1, field)[None, :]
        Y = X[:, [0]] * np.sin(2 * np.pi * t) + X[:, [1]] * t**2
        np.save(p / "X.npy", X)
        np.save(p / "Y_yfield.npy", Y)
        (p / "meta.json").write_text(json.dumps({
            "n_samples": int(n), "input_dim": int(d_in),
            "outputs": {"yfield": list(Y.shape[1:])},
            "iteration": 0, "wall_time": 0.0,
        }))
        return X, Y

    write_split("data_train", 40, 1)
    write_split("data_val", 12, 2)
    write_split("data_test", 12, 3)


def test_from_surrogate_emits_nested_layout_with_X(tmp_path):
    sm_root = tmp_path / "sm"
    _make_sm_workspace(sm_root)

    data_spec = DataSpec(
        name="yfield",
        from_surrogate=str(sm_root),
        output="yfield",
        feature_shape=(8,),
    )
    config = {"seed": 42, "variance_target": 0.99,
              "val_fraction": 0.2,
              "output_dir": str(tmp_path / "dr_run")}

    dr_run.do_pca(data_spec, config)
    out = Path(config["output_dir"])

    manifest = json.loads((out / "dr_manifest.json").read_text())
    assert manifest["output_name"] == "yfield"   # preserved from upstream
    assert manifest["splits"] == ["train", "val", "test"]
    assert manifest["source"]["from_surrogate"] == str(sm_root)

    # X must be mirrored from upstream into each per-split dir
    for split, n in (("train", 40), ("val", 12), ("test", 12)):
        split_dir = out / f"data_{split}"
        X = np.load(split_dir / "X.npy")
        Y_z = np.load(split_dir / f"Y_yfield.npy")
        assert X.shape == (n, 3)
        assert Y_z.shape[0] == n                  # latent codes, rank-many cols
        np.testing.assert_array_equal(
            X, np.load(sm_root / f"data_{split}" / "X.npy"),
            err_msg="DR did not mirror upstream X.npy exactly")


def test_from_surrogate_multi_output_requires_selector(tmp_path):
    sm_root = tmp_path / "sm"
    _make_sm_workspace(sm_root)
    # Add a second output to data_train (only — that's enough to trigger the
    # multi-output guard).
    train = sm_root / "data_train"
    extra = np.zeros((40, 4))
    np.save(train / "Y_other.npy", extra)
    meta = json.loads((train / "meta.json").read_text())
    meta["outputs"]["other"] = [4]
    (train / "meta.json").write_text(json.dumps(meta))

    data_spec = DataSpec(
        name="ambig",
        from_surrogate=str(sm_root),
        # output= deliberately omitted
    )
    with pytest.raises(ValueError, match="multiple outputs"):
        data_spec.load()
