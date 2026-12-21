"""Calibration corpus for the metric doctor.

Labeled known-good / known-bad metric fixtures, asserted the way jax-fast-code
asserts its audit against fixtures/. Run from the diagnostics dir:

    python -m pytest tests/test_metric_doctor.py        # if pytest present
    python tests/test_metric_doctor.py                  # plain-stdlib fallback
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metric_doctor as md  # noqa: E402


def _rules(report):
    return {f["rule_id"] for f in report["findings"]}


def test_healthy_is_clean_and_passing():
    r = md.diagnose(
        {"nrmse": 0.03, "train_nrmse": 0.02, "gradient_ok": True,
         "gradient_norm": 1.2, "precision": 0.05, "n_test": 500},
        threshold=0.08,
    )
    assert r["ok"] is True
    assert r["hard_gate_tripped"] is False
    assert r["findings"] == []
    assert r["summary"]["passing"] is True
    assert {p["rule_id"] for p in r["positives"]} == {"differentiable", "meets_threshold"}


def test_passthrough_is_the_hard_gate():
    r = md.diagnose({"nrmse": 3e-13, "gradient_ok": True, "gradient_norm": 0.9},
                    threshold=0.08)
    assert r["hard_gate_tripped"] is True
    assert r["ok"] is False
    assert "passthrough" in _rules(r)
    # the passthrough finding must be the one carrying hard_gate
    pf = next(f for f in r["findings"] if f["rule_id"] == "passthrough")
    assert pf["hard_gate"] is True and pf["severity"] == "critical"


def test_passthrough_eps_boundary_is_exclusive():
    # exactly at eps must NOT trip (strictly-less-than gate)
    r = md.diagnose({"nrmse": md.DEFAULT_THRESHOLDS["passthrough"]["nrmse_eps"]})
    assert r["hard_gate_tripped"] is False


def test_overfit_flagged():
    r = md.diagnose({"nrmse": 0.30, "train_nrmse": 0.02, "gradient_ok": True})
    assert "overfit" in _rules(r)
    assert r["ok"] is True  # advisory, not a hard gate


def test_overfit_not_flagged_when_absolute_error_tiny():
    # 10x ratio but both errors below the floor -> no overfit cry
    r = md.diagnose({"nrmse": 5e-4, "train_nrmse": 5e-5, "gradient_ok": True})
    assert "overfit" not in _rules(r)


def test_interpolator_not_misflagged_as_overfit():
    # exact GP: train nRMSE ~ 0, but val and test are comparable & passing.
    # train/test ratio is huge (7x) yet this is NOT overfitting — the fix must
    # compare test-vs-val (1.6x) and stay silent. (friedman1 loop, round 1.)
    r = md.diagnose({"train_nrmse": 0.0005, "val_nrmse": 0.0023, "nrmse": 0.0036,
                     "gradient_ok": True}, threshold=0.01)
    assert "overfit" not in _rules(r)
    assert r["summary"]["passing"] is True


def test_interpolator_real_gap_flagged_via_val():
    # interpolator that nails train AND val but fails test -> real gap (test/val 25x)
    r = md.diagnose({"train_nrmse": 0.0003, "val_nrmse": 0.002, "nrmse": 0.05,
                     "gradient_ok": True})
    assert "overfit" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "overfit")
    assert "held-out" in f["message"] and "validation" in f["message"]


def test_parametric_overfit_still_uses_train():
    # non-interpolator (train above the floor): keep the classic train-vs-test signal
    r = md.diagnose({"train_nrmse": 0.05, "nrmse": 0.30, "gradient_ok": True})
    assert "overfit" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "overfit")
    assert "train" in f["message"]


def test_plateau_above_threshold_escalates_by_output_type():
    hist = [0.42, 0.41, 0.405]
    r_field = md.diagnose({"nrmse": 0.404, "gradient_ok": True}, threshold=0.1,
                          history=hist, output_type="grid_field")
    assert "plateau" in _rules(r_field)
    pf = next(f for f in r_field["findings"] if f["rule_id"] == "plateau")
    assert "neural-operator" in pf["suggested_fix"]

    r_scalar = md.diagnose({"nrmse": 0.404, "gradient_ok": True}, threshold=0.1,
                           history=hist, output_type="scalar")
    pf2 = next(f for f in r_scalar["findings"] if f["rule_id"] == "plateau")
    assert "MLP" in pf2["suggested_fix"]


def test_plateau_suppressed_once_below_threshold():
    # flat but already passing -> not a plateau-to-escalate
    r = md.diagnose({"nrmse": 0.02, "gradient_ok": True}, threshold=0.08,
                    history=[0.021, 0.0205, 0.0202])
    assert "plateau" not in _rules(r)


def test_still_improving_is_not_a_plateau():
    r = md.diagnose({"nrmse": 0.20, "gradient_ok": True}, threshold=0.08,
                    history=[0.5, 0.35, 0.20])
    assert "plateau" not in _rules(r)
    assert "above_threshold" in _rules(r)  # failing but still moving


def test_nondifferentiable_flagged_both_ways():
    assert "nondifferentiable" in _rules(md.diagnose({"nrmse": 0.1, "gradient_ok": False}))
    assert "nondifferentiable" in _rules(
        md.diagnose({"nrmse": 0.1, "gradient_ok": True, "gradient_norm": 1e-12}))


def test_imprecise_metric_flagged():
    r = md.diagnose({"nrmse": 0.05, "gradient_ok": True, "precision": 0.5},
                    threshold=0.08)
    assert "imprecise_metric" in _rules(r)


def test_inf_nrmse_from_json_is_coerced():
    # _json_safe stringifies inf; the doctor must parse it, not crash
    r = md.diagnose({"nrmse": "inf", "gradient_ok": True}, threshold=0.08)
    assert r["hard_gate_tripped"] is False
    assert "above_threshold" in _rules(r)


def test_findings_sorted_by_severity():
    r = md.diagnose({"nrmse": 3e-13, "gradient_ok": False, "precision": 0.9})
    sevs = [md._SEVERITY_RANK[f["severity"]] for f in r["findings"]]
    assert sevs == sorted(sevs, reverse=True)


def test_healthy_with_full_panel_stays_clean():
    r = md.diagnose(
        {"nrmse": 0.03, "train_nrmse": 0.02, "gradient_ok": True, "gradient_norm": 1.0,
         "precision": 0.05, "bias_norm": 0.01, "rmse_mae_ratio": 1.25,
         "max_abs_err_norm": 3.0, "concentration_frac": 0.1, "hetero_corr": 0.05,
         "extrapolation_frac": 0.02, "n_test": 500},
        threshold=0.08,
    )
    assert r["findings"] == []
    assert r["ok"] is True


def test_underfit_distinct_from_overfit():
    # high train AND high test -> underfit, NOT overfit
    r = md.diagnose({"nrmse": 0.40, "train_nrmse": 0.38, "gradient_ok": True},
                    threshold=0.10)
    assert "underfit" in _rules(r)
    assert "overfit" not in _rules(r)


def test_overfit_not_misread_as_underfit():
    # low train, high test -> overfit, NOT underfit
    r = md.diagnose({"nrmse": 0.40, "train_nrmse": 0.05, "gradient_ok": True},
                    threshold=0.10)
    assert "overfit" in _rules(r)
    assert "underfit" not in _rules(r)


def test_biased_flagged_with_sign():
    r = md.diagnose({"nrmse": 0.1, "bias_norm": -0.3, "gradient_ok": True})
    assert "biased" in _rules(r)
    f = next(x for x in r["findings"] if x["rule_id"] == "biased")
    assert "under" in f["message"]


def test_heavy_tail_triggers_on_any_signal():
    for k, v in [("rmse_mae_ratio", 2.0), ("max_abs_err_norm", 6.0),
                 ("concentration_frac", 0.8)]:
        r = md.diagnose({"nrmse": 0.1, k: v, "gradient_ok": True})
        assert "heavy_tail" in _rules(r), k


def test_heteroscedastic_flagged():
    r = md.diagnose({"nrmse": 0.1, "hetero_corr": 0.7, "gradient_ok": True})
    assert "heteroscedastic" in _rules(r)


def test_extrapolation_flagged():
    r = md.diagnose({"nrmse": 0.1, "extrapolation_frac": 0.4, "gradient_ok": True})
    assert "extrapolation" in _rules(r)
    r2 = md.diagnose({"nrmse": 0.1, "extrapolation_frac": 0.02, "gradient_ok": True})
    assert "extrapolation" not in _rules(r2)


def test_new_stats_are_optional():
    # none of the new keys present -> no new findings, no crash
    r = md.diagnose({"nrmse": 0.1, "gradient_ok": True}, threshold=0.08)
    for rid in ("biased", "heavy_tail", "heteroscedastic", "extrapolation", "underfit"):
        assert rid not in _rules(r)


def test_embedded_defaults_match_yaml():
    """The embedded fallback must not drift from the canonical YAML table."""
    yaml_path = Path(md.__file__).with_name("thresholds.yaml")
    loaded = md.load_thresholds(yaml_path)
    assert loaded == md.DEFAULT_THRESHOLDS, (
        "thresholds.yaml and DEFAULT_THRESHOLDS have drifted — update both.")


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
