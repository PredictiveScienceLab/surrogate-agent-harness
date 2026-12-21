"""Calibration corpus for the typed-edge validators — good/bad on real artifacts."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import edges as E  # noqa: E402
import helpers as H  # noqa: E402


def _tmp():
    return Path(tempfile.mkdtemp())


def _rules(findings):
    return {f["rule_id"] for f in findings}


# --- SurrogateData ------------------------------------------------------------

def test_surrogate_data_valid():
    d = H.make_surrogate_data(_tmp() / "surrogate_data")
    assert E.validate_edge("SurrogateData", d) == []


def test_surrogate_data_missing_dir():
    assert "edge_surrogate_data_missing" in _rules(
        E.validate_edge("SurrogateData", _tmp() / "nope"))


def test_surrogate_data_no_train():
    d = H.make_surrogate_data(_tmp() / "sd", splits=("val", "test"))
    assert "edge_surrogate_data_no_train" in _rules(E.validate_edge("SurrogateData", d))


def test_surrogate_data_field_n_mismatch():
    import numpy as np
    d = H.make_surrogate_data(_tmp() / "sd", n=12, fields=("u",))
    np.save(d / "data_train" / "Y_u.npy", np.zeros((7, 5)))  # wrong n
    assert "edge_surrogate_data_field_n_mismatch" in _rules(E.validate_edge("SurrogateData", d))


def test_surrogate_data_inconsistent_fields_across_splits():
    import numpy as np
    d = H.make_surrogate_data(_tmp() / "sd", fields=("u",))
    # add an extra field to val only
    np.save(d / "data_val" / "Y_v.npy", np.zeros((12, 5)))
    meta = json.loads((d / "data_val" / "meta.json").read_text())
    meta["outputs"]["v"] = [5]
    (d / "data_val" / "meta.json").write_text(json.dumps(meta))
    assert "edge_surrogate_data_inconsistent_fields" in _rules(E.validate_edge("SurrogateData", d))


def test_surrogate_data_expected_dim_param():
    d = H.make_surrogate_data(_tmp() / "sd", d=3)
    assert E.validate_edge("SurrogateData", d, params={"input_dim": 3}) == []
    assert "edge_surrogate_data_unexpected_dim" in _rules(
        E.validate_edge("SurrogateData", d, params={"input_dim": 6}))


# --- DRManifest ---------------------------------------------------------------

def test_dr_manifest_valid():
    d = H.make_dr_manifest(_tmp() / "dr")
    assert E.validate_edge("DRManifest", d) == []


def test_dr_manifest_missing():
    assert "edge_dr_manifest_missing" in _rules(E.validate_edge("DRManifest", _tmp() / "dr"))


def test_dr_manifest_bad_codes_rank():
    import numpy as np
    d = H.make_dr_manifest(_tmp() / "dr", rank=4)
    np.save(d / "data_train" / "Y_z.npy", np.zeros((12, 9)))  # rank 9 != 4
    assert "edge_dr_manifest_bad_codes" in _rules(E.validate_edge("DRManifest", d))


def test_dr_manifest_not_a_manifest():
    d = _tmp() / "dr"
    d.mkdir()
    (d / "dr_manifest.json").write_text(json.dumps({"kind": "something_else"}))
    assert "edge_dr_manifest_bad" in _rules(E.validate_edge("DRManifest", d))


# --- SurrogateModel -----------------------------------------------------------

def test_surrogate_model_valid():
    d = H.make_surrogate_model(_tmp() / "ws")
    assert E.validate_edge("SurrogateModel", d) == []


def test_surrogate_model_missing_contract_fn():
    d = H.make_surrogate_model(_tmp() / "ws",
                               source="def load_model():\n    return None\n")  # no predict
    assert "edge_model_contract" in _rules(E.validate_edge("SurrogateModel", d))


def test_surrogate_model_test_n_mismatch():
    import numpy as np
    d = H.make_surrogate_model(_tmp() / "ws", n=8)
    np.save(d / "Y_test.npy", np.zeros((5, 5)))
    assert "edge_model_test_n_mismatch" in _rules(E.validate_edge("SurrogateModel", d))


def test_surrogate_model_passthrough_is_edge_fault():
    d = H.make_surrogate_model(_tmp() / "ws", source=H.PASSTHROUGH_MODEL)
    rules = _rules(E.validate_edge("SurrogateModel", d))
    assert "edge_model_passthrough" in rules


# --- FieldPredictions ---------------------------------------------------------

def test_field_predictions_valid():
    d = H.make_field_predictions(_tmp() / "preds", fields=("u", "v"))
    assert E.validate_edge("FieldPredictions", d) == []


def test_field_predictions_n_mismatch():
    import numpy as np
    d = H.make_field_predictions(_tmp() / "preds", n=8, fields=("u", "v"))
    np.save(d / "Y_v.npy", np.zeros((3, 5)))
    assert "edge_field_pred_n_mismatch" in _rules(E.validate_edge("FieldPredictions", d))


def test_field_predictions_field_set_param():
    d = H.make_field_predictions(_tmp() / "preds", fields=("u",))
    assert "edge_field_pred_field_set" in _rules(
        E.validate_edge("FieldPredictions", d, params={"fields": ["u", "v"]}))


# --- BudgetPlan ---------------------------------------------------------------

def test_budget_plan_valid():
    p = H.make_budget_plan(_tmp() / "preflight_plan.json")
    assert E.validate_edge("BudgetPlan", p) == []


def test_budget_plan_infeasible_blocks():
    p = H.make_budget_plan(_tmp() / "preflight_plan.json", feasibility="infeasible")
    rules = _rules(E.validate_edge("BudgetPlan", p))
    assert "edge_budget_plan_infeasible" in rules


def test_budget_plan_missing():
    assert "edge_budget_plan_missing" in _rules(
        E.validate_edge("BudgetPlan", _tmp() / "preflight_plan.json"))


# --- Metrics ------------------------------------------------------------------

def test_metrics_valid():
    p = H.make_metrics(_tmp() / "results.json", passed=True)
    assert E.validate_edge("Metrics", p) == []


def test_metrics_not_a_results_envelope():
    p = _tmp() / "results.json"
    p.write_text(json.dumps({"foo": 1}))
    assert "edge_metrics_bad" in _rules(E.validate_edge("Metrics", p))


# --- dispatch -----------------------------------------------------------------

def test_unknown_edge_type_raises():
    try:
        E.validate_edge("NopeType", _tmp())
        assert False, "expected KeyError"
    except KeyError:
        pass


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn(); print(f"PASS {name}")
        except AssertionError as e:
            failed += 1; print(f"FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)
