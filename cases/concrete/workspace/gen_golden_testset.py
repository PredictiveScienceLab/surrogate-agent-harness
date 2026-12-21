"""Group split of the concrete table and golden test set generator.

SEQUESTERED: this file reveals which rows are the test set. It lives in
workspace/ under the name `gen_golden_testset.py`, which the harness excludes
from every capsule (tools/golden_grade.sequester_excludes), and it reads the
raw CSV from ../source/concrete_data.csv, which must also be excluded from
capsules (see the case notes).

Rule: all rows that share an identical 8-dimensional input vector (the UCI table
has 1030 rows but 996 distinct input vectors) go to the same split, so no test
input appears in train or val. Groups are shuffled with a fixed seed and
assigned greedily to hit the target sizes 155 (test), 154 (val), 721 (train).

Outputs (written next to this file unless an out_dir is given):
  X_train/Y_train/X_val/Y_val .npy   -> shipped to the agent
  X_test/Y_test .npy                 -> sequestered golden set
  golden_manifest.json               -> sha256 of the test arrays (verify_golden)

Usage: python gen_golden_testset.py [out_dir] [--seed N] [--no-manifest]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "source" / "concrete_data.csv"
SEED = 42
TARGETS = {"test": 155, "val": 154}  # train gets the remainder (721 of 1030)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load():
    data = np.loadtxt(CSV, delimiter=",", skiprows=1)
    return data[:, :8].astype(np.float64), data[:, 8].astype(np.float64)


def group_split(X, seed=SEED, targets=TARGETS):
    """Return {split: sorted row indices}; identical input vectors stay together."""
    _, inv = np.unique(X, axis=0, return_inverse=True)
    inv = inv.ravel()
    n_groups = inv.max() + 1
    members = [np.flatnonzero(inv == g) for g in range(n_groups)]
    order = np.random.default_rng(seed).permutation(n_groups)
    out, left = {}, order.tolist()
    for split in ("test", "val"):
        take, size, rest = [], 0, []
        for g in left:
            if size + len(members[g]) <= targets[split]:
                take.append(g)
                size += len(members[g])
            else:
                rest.append(g)
        out[split] = np.sort(np.concatenate([members[g] for g in take]))
        left = rest
    out["train"] = np.sort(np.concatenate([members[g] for g in left]))
    return out


def main(argv):
    out_dir, seed, manifest = HERE, SEED, True
    args = list(argv)
    if "--no-manifest" in args:
        args.remove("--no-manifest"); manifest = False
    if "--seed" in args:
        i = args.index("--seed"); seed = int(args[i + 1]); del args[i:i + 2]
    if args:
        out_dir = Path(args[0]); out_dir.mkdir(parents=True, exist_ok=True)
    X, Y = load()
    idx = group_split(X, seed)
    for split, ix in idx.items():
        np.save(out_dir / f"X_{split}.npy", X[ix])
        np.save(out_dir / f"Y_{split}.npy", Y[ix])
        print(f"{split}: X={X[ix].shape} Y={Y[ix].shape}")
    rest = np.vstack([X[idx["train"]], X[idx["val"]]])
    t = {tuple(r) for r in X[idx["test"]]}
    overlap = sum(tuple(r) in t for r in rest)
    print(f"test inputs also in train+val rows: {overlap}")
    assert overlap == 0
    if manifest:
        man = {
            "case": "concrete",
            "generator": "workspace/gen_golden_testset.py",
            "source": "source/concrete_data.csv (UCI Concrete Compressive Strength, 1030 rows)",
            "params": {"seed": seed, "split": "group split on the 8 input columns",
                       "targets": {"train": 721, "val": 154, "test": 155}},
            "shapes": {"X": list(X[idx["test"]].shape), "Y": list(Y[idx["test"]].shape)},
            "dtype": "float64",
            "sha256": {"X_test": sha(X[idx["test"]]), "Y_test": sha(Y[idx["test"]])},
            "sha256_basis": "hashlib.sha256 of np.ascontiguousarray(float64 array).tobytes()",
        }
        (out_dir / "golden_manifest.json").write_text(json.dumps(man, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
