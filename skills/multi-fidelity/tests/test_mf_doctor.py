"""Calibration corpus for the multi-fidelity (fusion) doctor.

    python tests/test_mf_doctor.py     # plain-stdlib runner
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import mf_doctor as mf  # noqa: E402

MF_RULES = {"fusion_not_warranted", "negative_transfer", "rho_collapsed",
            "nonlinear_relationship", "hf_starved"}


def _rules(r):
    return {f["rule_id"] for f in r["findings"]}


def test_healthy_fusion_is_clean_and_positive():
    # Strong corr, abundant LF, ρ healthy, MF beats the HF-only baseline, passing.
    r = mf.diagnose_mf(
        {"nrmse": 0.03, "train_nrmse": 0.02, "gradient_ok": True, "gradient_norm": 1.0,
         "cross_fidelity_corr": 0.9, "n_lf": 200, "n_hf": 10, "rho": 0.8,
         "hf_only_nrmse": 0.06, "hf_residual_autocorr": 0.1, "d_in": 1, "n_test": 500},
        threshold=0.05,
    )
    assert r["findings"] == []
    assert r["summary"]["passing"] is True
    pos = {p["rule_id"] for p in r["positives"]}
    assert "positive_transfer" in pos          # fusion specific
    assert "meets_threshold" in pos            # inherited universal positive


def test_fusion_not_warranted_low_corr():
    r = mf.diagnose_mf(
        {"nrmse": 0.10, "gradient_ok": True, "cross_fidelity_corr": 0.2,
         "n_lf": 200, "n_hf": 10, "rho": 0.5, "hf_only_nrmse": 0.12},
        threshold=0.05,
    )
    assert "fusion_not_warranted" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "fusion_not_warranted")
    assert "correlation" in f["message"]


def test_fusion_not_warranted_thin_lf():
    # corr fine, but n_LF/n_HF = 1.2 < 3
    r = mf.diagnose_mf(
        {"nrmse": 0.04, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 12, "n_hf": 10, "rho": 0.7, "hf_only_nrmse": 0.05},
        threshold=0.05,
    )
    assert "fusion_not_warranted" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "fusion_not_warranted")
    assert "n_LF/n_HF" in f["message"]


def test_negative_transfer_flagged():
    # MF surrogate WORSE than the HF-only baseline -> LF is hurting.
    r = mf.diagnose_mf(
        {"nrmse": 0.10, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 200, "n_hf": 10, "rho": 0.6, "hf_only_nrmse": 0.06},
        threshold=0.05,
    )
    assert "negative_transfer" in _rules(r)
    assert r["ok"] is True   # advisory, not a hard gate


def test_positive_transfer_recorded_when_mf_beats_baseline():
    r = mf.diagnose_mf(
        {"nrmse": 0.04, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 200, "n_hf": 10, "rho": 0.6, "hf_only_nrmse": 0.08},
        threshold=0.05,
    )
    assert "negative_transfer" not in _rules(r)
    assert "positive_transfer" in {p["rule_id"] for p in r["positives"]}


def test_rho_collapsed_flagged():
    r = mf.diagnose_mf(
        {"nrmse": 0.04, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 200, "n_hf": 10, "rho": 0.01, "hf_only_nrmse": 0.05},
        threshold=0.05,
    )
    assert "rho_collapsed" in _rules(r)


def test_nonlinear_relationship_flagged():
    r = mf.diagnose_mf(
        {"nrmse": 0.04, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 200, "n_hf": 20, "rho": 0.7, "hf_only_nrmse": 0.05,
         "hf_residual_autocorr": 0.8, "d_in": 1},
        threshold=0.05,
    )
    assert "nonlinear_relationship" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "nonlinear_relationship")
    assert "NARGP" in f["suggested_fix"]


def test_hf_starved_flagged():
    # n_hf = 3 below floor max(5, 2*(d+1)=6) for d_in=2
    r = mf.diagnose_mf(
        {"nrmse": 0.04, "gradient_ok": True, "cross_fidelity_corr": 0.9,
         "n_lf": 200, "n_hf": 3, "rho": 0.7, "hf_only_nrmse": 0.05, "d_in": 2},
        threshold=0.05,
    )
    assert "hf_starved" in _rules(r)


def test_inherits_passthrough_hard_gate():
    # The MF surrogate is an X->Y predictor: a near-zero nRMSE must trip the
    # universal passthrough gate through composition.
    r = mf.diagnose_mf(
        {"nrmse": 3e-13, "gradient_ok": True, "gradient_norm": 0.9,
         "cross_fidelity_corr": 0.9, "n_lf": 200, "n_hf": 10, "rho": 0.7},
    )
    assert r["hard_gate_tripped"] is True
    assert r["ok"] is False
    assert "passthrough" in _rules(r)


def test_mf_keys_optional():
    # Only universal keys present -> no MF-specific findings, no crash.
    r = mf.diagnose_mf({"nrmse": 0.04, "gradient_ok": True}, threshold=0.05)
    assert not (MF_RULES & _rules(r))


def test_mf_findings_have_prose_fixes():
    r = mf.diagnose_mf(
        {"nrmse": 0.20, "gradient_ok": True, "cross_fidelity_corr": 0.2,
         "n_lf": 8, "n_hf": 2, "rho": 0.01, "hf_only_nrmse": 0.05,
         "hf_residual_autocorr": 0.9, "d_in": 5},
        threshold=0.05,
    )
    fired = MF_RULES & _rules(r)
    assert fired                                   # several MF findings present
    for f in r["findings"]:
        if f["rule_id"] in MF_RULES:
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
