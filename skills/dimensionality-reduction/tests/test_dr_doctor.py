"""Calibration corpus for the DR (basis) doctor.

    python tests/test_dr_doctor.py     # plain-stdlib runner
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dr_doctor as dd  # noqa: E402


def _rules(r):
    return {f["rule_id"] for f in r["findings"]}


def test_adequate_basis_is_clean_and_positive():
    r = dd.diagnose_dr({"val_nrmse": 0.01, "train_nrmse": 0.008, "rank": 4,
                        "n_train": 400, "val_explained_var": 0.999})
    assert r["findings"] == []
    assert r["summary"]["passing"] is True
    assert {p["rule_id"] for p in r["positives"]} == {"basis_adequate"}


def test_no_hard_gate_even_at_near_zero_recon():
    # reconstruction nRMSE ~ 0 is GOOD for DR (low-rank data), NOT a passthrough
    r = dd.diagnose_dr({"val_nrmse": 1e-13, "train_nrmse": 1e-13, "rank": 3,
                        "n_train": 500})
    assert r["hard_gate_tripped"] is False
    assert r["ok"] is True


def test_recon_floor_flagged():
    r = dd.diagnose_dr({"val_nrmse": 0.20, "train_nrmse": 0.18, "rank": 10,
                        "n_train": 500, "val_explained_var": 0.80})
    assert "recon_floor" in _rules(r)
    assert r["summary"]["passing"] is False


def test_recon_floor_respects_custom_floor():
    m = {"val_nrmse": 0.03, "train_nrmse": 0.02, "rank": 8, "n_train": 500}
    assert "recon_floor" not in _rules(dd.diagnose_dr(m))            # 0.03 < default 0.05
    assert "recon_floor" in _rules(dd.diagnose_dr(m, floor=0.01))    # 0.03 > 0.01


def test_generalization_gap_flagged():
    # basis fits train but not val -> rank too high / dist-shift
    r = dd.diagnose_dr({"val_nrmse": 0.10, "train_nrmse": 0.01, "rank": 60,
                        "n_train": 80})
    assert "recon_generalization_gap" in _rules(r)


def test_rank_inflated_flagged():
    r = dd.diagnose_dr({"val_nrmse": 0.04, "train_nrmse": 0.035, "rank": 60,
                        "n_train": 80})
    assert "rank_inflated" in _rules(r)


def test_per_field_imbalance_flagged():
    r = dd.diagnose_dr({"val_nrmse": 0.04, "train_nrmse": 0.03, "rank": 6,
                        "n_train": 500,
                        "per_field_val_nrmse": [0.02, 0.02, 0.40]})
    assert "per_field_imbalance" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "per_field_imbalance")
    assert "field 2" in f["message"]


def test_dr_findings_have_prose_fixes():
    # every DR finding must carry a non-empty suggested_fix + next_action
    r = dd.diagnose_dr({"val_nrmse": 0.30, "train_nrmse": 0.02, "rank": 70,
                        "n_train": 80, "per_field_val_nrmse": [0.1, 0.1, 0.9]})
    assert r["findings"]
    for f in r["findings"]:
        assert f["suggested_fix"].strip()
        assert f["next_action"].strip()


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
