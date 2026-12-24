"""Build the sequestered golden test set for autoinjector.

SEQUESTERED: reads data/test_data.xlsx (500 held-out runs), which must be
excluded from every capsule together with X_test.npy, Y_test.npy,
golden_manifest.json and this file. The agent gets data/training_data.xlsx only.

Column order is the one PROMPT.md specifies:
  X (n, 10): mu, fill_volume, hGap0, lNeedle, dNeedle, FSpring0, kSpring, kappa5, kappa6, kappa7
  Y (n, 4) : Needle displacement (m), Injection time (s), max. acceleration (m/s^2), max. deceleration (m/s^2)
The unnamed leading index column is dropped. Units are those of the spreadsheet (raw, unscaled).

Usage: python gen_golden_testset.py [out_dir]   (default: next to this file)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
XLSX = HERE / "data" / "test_data.xlsx"
IN_COLS = ["mu", "fill_volume", "hGap0", "lNeedle", "dNeedle", "FSpring0", "kSpring",
           "kappa5", "kappa6", "kappa7"]
OUT_COLS = ["Needle displacement (m)", "Injection time (s)",
            "max. acceleration (m/s^2)", "max. deceleration (m/s^2)"]


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(path=XLSX):
    df = pd.read_excel(path)
    return df[IN_COLS].to_numpy(np.float64), df[OUT_COLS].to_numpy(np.float64)


def main(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    X, Y = load()
    assert X.shape == (500, 10) and Y.shape == (500, 4), (X.shape, Y.shape)
    np.save(out_dir / "X_test.npy", X)
    np.save(out_dir / "Y_test.npy", Y)
    man = {
        "case": "autoinjector",
        "generator": "workspace/gen_golden_testset.py",
        "source": "workspace/data/test_data.xlsx (500 held-out runs, same source table as training_data.xlsx)",
        "columns": {"X": IN_COLS, "Y": OUT_COLS},
        "shapes": {"X": list(X.shape), "Y": list(Y.shape)},
        "dtype": "float64",
        "sha256": {"X_test": sha(X), "Y_test": sha(Y)},
        "sha256_basis": "hashlib.sha256 of np.ascontiguousarray(float64 array).tobytes()",
    }
    (out_dir / "golden_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    print("X", X.shape, "Y", Y.shape)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE)
