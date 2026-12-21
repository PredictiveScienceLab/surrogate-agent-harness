#!/usr/bin/env python3
"""Grade one delivered model against one golden test set, outside any capsule.

    python harness/grade_model.py --case darcy --model-dir /path/to/deliverable [--out result.json]

`--model-dir` is a deliverable directory as the contract defines it (harness/deliverable_contract.py):
`model.py` with `load_model()` and `predict()`, plus whatever weights it loads. The golden test set of the
case must be on this machine as `cases/<case>/workspace/X_test.npy` and `Y_test.npy` (regenerate it with the
case's generator, see cases/README.md); its hashes are checked against `golden_manifest.json` first, and a
mismatch refuses to grade unless `--allow-hash-mismatch` is given (a test set regenerated on another machine
can differ in the last bits; the result then records that the hashes did not match).

The model is graded by the same evaluator, with the same gate, as every session of the study
(evaluation/evaluate.py with the case's expected.yaml). The model directory is not modified: it is
linked into a temporary staging directory together with a private copy of the golden arrays.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from harness import golden_grade  # noqa: E402


def grade(case: str, model_dir: Path, *, allow_hash_mismatch: bool = False, timeout: int = 3600,
          python: str = sys.executable) -> dict:
    model_dir = Path(model_dir).resolve()
    case_dir = REPO / "cases" / case
    if not (case_dir / "expected.yaml").exists():
        raise SystemExit(f"unknown case {case!r}: no {case_dir / 'expected.yaml'}")
    if not (model_dir / "model.py").exists():
        raise SystemExit(f"no model.py in {model_dir}")
    if not golden_grade.has_golden(case):
        raise SystemExit(f"the golden test set of {case} is not on this machine: need X_test.npy and Y_test.npy "
                         f"beside {golden_grade.golden_dir(case) / 'golden_manifest.json'} (see cases/README.md)")
    hashes_match = True
    try:
        golden_grade.verify_golden(case)
    except RuntimeError as e:
        if not allow_hash_mismatch:
            raise SystemExit(f"{e}\n(pass --allow-hash-mismatch to grade against these arrays anyway)")
        hashes_match = False
    with tempfile.TemporaryDirectory(prefix="grade_model_") as tmp:
        staging = Path(tmp)
        golden_grade.stage(model_dir, golden_grade.golden_dir(case), staging)
        res_path = staging / "results_golden.json"
        cmd = [python, str(REPO / "evaluation" / "evaluate.py"), "--workspace", str(staging),
               "--config", str(case_dir / "expected.yaml"), "--output", str(res_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=staging / "workspace")
        if not res_path.exists():
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
            raise SystemExit(f"evaluator exited {proc.returncode} without a result; stderr tail:\n{tail}")
        res = json.loads(res_path.read_text())
    res["case"] = case
    res["golden_hashes_match_manifest"] = hashes_match
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", required=True, help="a directory name under cases/")
    ap.add_argument("--model-dir", required=True, type=Path, help="directory holding model.py and its weights")
    ap.add_argument("--out", type=Path, help="write the full result as JSON here")
    ap.add_argument("--allow-hash-mismatch", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds allowed to the evaluator")
    ap.add_argument("--python", default=sys.executable, help="interpreter that has the model's dependencies")
    a = ap.parse_args(argv)
    res = grade(a.case, a.model_dir, allow_hash_mismatch=a.allow_hash_mismatch, timeout=a.timeout, python=a.python)
    if a.out:
        a.out.write_text(json.dumps(res, indent=2) + "\n")
    shown = {k: v for k, v in res.items() if isinstance(v, (int, float, bool, str)) and len(str(v)) < 200}
    print(json.dumps(shown, indent=2))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
