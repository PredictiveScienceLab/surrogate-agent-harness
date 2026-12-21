"""Encode field/image inputs to a few scalar scores, so the scalar regressors apply.

For problems whose input is an array (an image, a design field, a coefficient field)
and whose output is a scalar or a short vector. Fits PCA on the TRAINING inputs only
and writes a second collected-data directory whose X is the (n, k) score matrix. The
`regression` skill then runs on it exactly as on a scalar-input problem.

    python encode_inputs.py --data surrogate_data --out surrogate_data_encoded
    python encode_inputs.py --data surrogate_data --out surrogate_data_encoded --variance 0.99 --max-rank 30

Writes into --out:
    data_{train,val,test}/X.npy   (n, k) scores      Y_*.npy copied      meta.json
    input_encoder.npz             mean (D,), components (k, D), scale (k,), input_shape
    input_encoder.py              encode(X) for model.py: copy it and the .npz next to model.py
    encode_report.json            rank, retained variance, reconstruction error per split

The final model must take the RAW input: predict(model, X) calls encode(X) first.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

COMPANION = '''"""Input encoder written by encode_inputs.py. predict() must call encode(X) on the raw input."""
from pathlib import Path

import numpy as np

_E = np.load(Path(__file__).resolve().parent / "input_encoder.npz")
MEAN, COMPONENTS, SCALE = _E["mean"], _E["components"], _E["scale"]
INPUT_SHAPE = tuple(int(k) for k in _E["input_shape"])


def encode(X):
    """(n, *INPUT_SHAPE) or (n, D) raw inputs -> (n, k) scores. Works on NumPy and JAX arrays."""
    X = X.reshape(X.shape[0], -1)
    return ((X - MEAN) @ COMPONENTS.T) / SCALE
'''


def fit(Xtr, variance=0.99, max_rank=50):
    """PCA of the flattened training inputs. Returns mean, components (k, D), scale (k,), explained ratio (k,)."""
    A = np.asarray(Xtr, dtype=np.float64).reshape(Xtr.shape[0], -1)
    mean = A.mean(axis=0)
    _, S, Vt = np.linalg.svd(A - mean, full_matrices=False)
    var = S ** 2
    total = var.sum()
    if total <= 0:
        raise ValueError("training inputs are all identical; nothing to encode")
    ratio = var / total
    k = int(np.searchsorted(np.cumsum(ratio), variance - 1e-12) + 1)
    k = max(1, min(k, int(max_rank), int((S > S[0] * 1e-10).sum())))
    scale = S[:k] / np.sqrt(max(A.shape[0] - 1, 1))          # scores get unit variance on train
    return mean, Vt[:k], scale, ratio[:k]


def encode(X, mean, comps, scale):
    # float32 on purpose: predict() encodes with JAX in float32, and the regressor must be
    # trained on the scores it will be given
    f = np.float32
    return ((np.asarray(X, dtype=f).reshape(X.shape[0], -1) - mean.astype(f)) @ comps.T.astype(f)) / scale.astype(f)


def recon_nrmse(X, mean, comps, scale):
    A = np.asarray(X, dtype=np.float64).reshape(X.shape[0], -1)
    R = (encode(X, mean, comps, scale) * scale) @ comps + mean
    return float(np.sqrt(((A - R) ** 2).sum() / max(((A - mean) ** 2).sum(), 1e-300)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="surrogate_data")
    ap.add_argument("--out", default="surrogate_data_encoded")
    ap.add_argument("--variance", type=float, default=0.99, help="retained input variance (default 0.99)")
    ap.add_argument("--max-rank", type=int, default=50, help="upper limit on the number of scores (default 50)")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    if not (data / "data_train" / "X.npy").exists():
        raise SystemExit(f"ERROR: {data}/data_train/X.npy not found; collect data first (run.py grow).")
    Xtr = np.load(data / "data_train" / "X.npy")
    mean, comps, scale, ratio = fit(Xtr, a.variance, a.max_rank)
    out.mkdir(parents=True, exist_ok=True)
    report = {"rank": int(comps.shape[0]), "input_shape": [int(k) for k in Xtr.shape[1:]],
              "variance_asked": a.variance, "variance_retained": float(ratio.sum()),
              "max_rank": a.max_rank, "n_train": int(Xtr.shape[0]), "reconstruction_nrmse": {}}
    for split in ("train", "val", "test"):
        src, dst = data / f"data_{split}", out / f"data_{split}"
        if not (src / "X.npy").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        X = np.load(src / "X.npy")
        np.save(dst / "X.npy", encode(X, mean, comps, scale))
        meta = json.loads((src / "meta.json").read_text())
        for name in meta["outputs"]:
            shutil.copy(src / f"Y_{name}.npy", dst / f"Y_{name}.npy")
        meta.pop("input_shape", None)
        meta["input_dim"] = int(comps.shape[0])
        meta["encoded_from"] = {"data": str(data), "input_shape": report["input_shape"]}
        (dst / "meta.json").write_text(json.dumps(meta, indent=2))
        report["reconstruction_nrmse"][split] = recon_nrmse(X, mean, comps, scale)
    np.savez(out / "input_encoder.npz", mean=mean, components=comps, scale=scale,
             input_shape=np.array(report["input_shape"], dtype=np.int64))
    (out / "input_encoder.py").write_text(COMPANION)
    (out / "encode_report.json").write_text(json.dumps(report, indent=2))
    print(f"Encoded inputs {tuple(report['input_shape'])} -> {report['rank']} scores "
          f"({report['variance_retained']:.4f} of the input variance; asked {a.variance}).")
    for s, v in report["reconstruction_nrmse"].items():
        print(f"  input reconstruction nRMSE, {s}: {v:.4f}")
    if comps.shape[0] == a.max_rank and ratio.sum() < a.variance:
        print(f"  NOTE: stopped at --max-rank {a.max_rank} below the asked variance. The inputs are not "
              "low-rank; a regressor on these scores may plateau (see the plan's note on a convolutional model).")
    print(f"Next: run the regression skill on {out} (X is now (n, {report['rank']})). "
          f"Copy input_encoder.py and input_encoder.npz next to model.py; predict() must call encode(X).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
