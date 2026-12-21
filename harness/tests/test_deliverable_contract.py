#!/usr/bin/env python3
"""Tests for the single-source deliverable contract.

Standalone:  ./venv/bin/python harness/tests/test_deliverable_contract.py
Also pytest-discoverable.
"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from harness.deliverable_contract import (
    REQUIRED_ARTIFACTS, check_deliverables, contract_prompt_block,
)

ARTIFACT_NAMES = {a.name for a in REQUIRED_ARTIFACTS}


def test_required_set_is_the_four_artifacts():
    assert ARTIFACT_NAMES == {"model.py", "X_test.npy", "Y_test.npy", "reproduce.py"}


def test_prompt_block_mentions_every_artifact_and_the_workspace():
    block = contract_prompt_block("/tmp/bench-xyz")
    for name in ARTIFACT_NAMES:
        assert name in block, f"contract block omits {name}"
    assert "/tmp/bench-xyz/workspace/" in block
    # The block is the single source; harness must not also hardcode its own copy.
    assert "load_model()" in block and "predict(model, X)" in block


def test_check_deliverables_empty_workspace_all_missing():
    inner = Path(tempfile.mkdtemp(prefix="contract-test-"))
    status = check_deliverables(inner)
    assert set(status["missing"]) == ARTIFACT_NAMES
    assert status["present"] == []


def test_warm_gate_needs_the_evaluate_set_not_reproduce():
    # Warm replay re-runs the evaluator, so it needs model.py + the test set,
    # but NOT reproduce.py (no retrain). A model-only workspace still lacks the
    # test arrays.
    inner = Path(tempfile.mkdtemp(prefix="contract-test-"))
    (inner / "model.py").write_text("def load_model(): return 0\n")
    warm = check_deliverables(inner, gate="warm")
    assert "model.py" in warm["present"]
    assert "reproduce.py" not in warm["missing"], "warm gate must not require reproduce.py"
    assert set(warm["missing"]) == {"X_test.npy", "Y_test.npy"}


def test_cold_gate_requires_reproduce_py():
    inner = Path(tempfile.mkdtemp(prefix="contract-test-"))
    (inner / "model.py").write_text("x=1\n")
    (inner / "X_test.npy").write_text("")
    (inner / "Y_test.npy").write_text("")
    cold = check_deliverables(inner, gate="cold")
    assert cold["missing"] == ["reproduce.py"], (
        "cold gate must flag a missing reproduce.py even when everything else is present"
    )


def test_evaluate_gate_does_not_require_reproduce_py():
    inner = Path(tempfile.mkdtemp(prefix="contract-test-"))
    for n in ("model.py", "X_test.npy", "Y_test.npy"):
        (inner / n).write_text("")
    ev = check_deliverables(inner, gate="evaluate")
    assert ev["missing"] == [], "reproduce.py is a cold-only artifact, not an evaluate one"


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _main()
