"""Field/image inputs through the graph (note 225): N-D X on the data edge, the operator
graph and the encode-then-regress graph checked end to end through the CLI."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "surrogate-modeling" / "scripts"))

import build as B  # noqa: E402
import dag_cli  # noqa: E402
import edges as E  # noqa: E402
import helpers as H  # noqa: E402
import spend as S  # noqa: E402
import preflight as pf  # noqa: E402

BUDGET = {"simulation": {"max_seconds": 36000, "cost_per_call_seconds": 1.0},
          "compute": {"gpu_hours": 4}, "session": {}}


def field_data(root, *, n=12, shape=(10, 64), yshape=(20, 64), meta_shape="same"):
    for s in ("train", "val", "test"):
        sd = Path(root) / f"data_{s}"
        sd.mkdir(parents=True, exist_ok=True)
        np.save(sd / "X.npy", np.zeros((n, *shape)))
        np.save(sd / "Y_u.npy", np.zeros((n, *yshape)))
        meta = {"n_samples": n, "input_dim": int(np.prod(shape)), "outputs": {"u": list(yshape)}}
        if meta_shape == "same":
            meta["input_shape"] = list(shape)
        elif meta_shape is not None:
            meta["input_shape"] = list(meta_shape)
        (sd / "meta.json").write_text(json.dumps(meta))
    return Path(root)


def rules(findings):
    return [f["rule_id"] for f in findings]


def test_data_edge_accepts_field_inputs_and_checks_the_shape(tmp_path):
    assert E.validate_surrogate_data(field_data(tmp_path / "a")) == []
    assert E.validate_surrogate_data(field_data(tmp_path / "img", shape=(8, 8, 2), yshape=(3, 8, 8, 2))) == []
    assert rules(E.validate_surrogate_data(field_data(tmp_path / "b", meta_shape=None))) == \
        ["edge_surrogate_data_shape_mismatch"] * 3
    assert rules(E.validate_surrogate_data(field_data(tmp_path / "c", meta_shape=(64, 10)))) == \
        ["edge_surrogate_data_shape_mismatch"] * 3
    assert E.validate_surrogate_data(tmp_path / "a", {"input_shape": [10, 64]}) == []
    assert rules(E.validate_surrogate_data(tmp_path / "a", {"input_shape": [5, 64]})) == \
        ["edge_surrogate_data_unexpected_shape"]
    np.save(tmp_path / "a" / "data_val" / "X.npy", np.zeros((12, 10, 32)))
    assert "edge_surrogate_data_inconsistent_dim" in rules(E.validate_surrogate_data(tmp_path / "a"))
    np.save(tmp_path / "a" / "data_val" / "X.npy", np.zeros((12,)))
    assert "edge_surrogate_data_bad_X" in rules(E.validate_surrogate_data(tmp_path / "a"))
    # scalar data unchanged
    assert E.validate_surrogate_data(H.make_surrogate_data(tmp_path / "s")) == []


def _finish(dag, path):
    for n in dag.nodes:
        n.status = "done"
    path.write_text(json.dumps(dag.to_dict()))


def test_operator_graph_checks_end_to_end(tmp_path, capsys):
    plan = pf.plan_case(input_dim=640, output_type="field", budget=BUDGET, input_kind="field")
    (tmp_path / "surrogate").mkdir()
    (tmp_path / "surrogate" / "preflight_plan.json").write_text(json.dumps(plan))
    dag = B.from_preflight(plan, base_dir=str(tmp_path))
    assert [n.id for n in dag.nodes] == ["preflight", "collect", "operator", "evaluate"]
    field_data(tmp_path / "surrogate" / "surrogate_data")
    H.make_surrogate_model(tmp_path)
    (tmp_path / "results.json").write_text(json.dumps({"passed": True, "metrics": {"nrmse": 0.01}}))
    _finish(dag, tmp_path / "dag.json")
    rc = dag_cli.main(["check", "--dag", str(tmp_path / "dag.json"), "--final"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "collect.data->operator.data" in out and "FAIL" not in out


def test_encode_graph_checks_end_to_end(tmp_path, capsys):
    plan = pf.plan_case(input_dim=784, output_type="scalar", budget=BUDGET, input_kind="field")
    assert plan["method_key"] == "inpca_gp"
    (tmp_path / "surrogate").mkdir()
    (tmp_path / "surrogate" / "preflight_plan.json").write_text(json.dumps(plan))
    dag = B.from_preflight(plan, base_dir=str(tmp_path))
    assert [n.id for n in dag.nodes] == ["preflight", "collect", "encode", "regress", "evaluate"]
    assert dag.node("regress").skill == "regression"
    field_data(tmp_path / "surrogate" / "surrogate_data", shape=(28, 28), yshape=(1,))
    H.make_surrogate_data(tmp_path / "surrogate" / "surrogate_data_encoded", d=7)
    H.make_surrogate_model(tmp_path)
    (tmp_path / "results.json").write_text(json.dumps({"passed": True, "metrics": {"mape": 0.4}}))
    _finish(dag, tmp_path / "dag.json")
    rc = dag_cli.main(["check", "--dag", str(tmp_path / "dag.json"), "--final"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "collect.data->encode.data" in out and "encode.data->regress.data" in out


def test_replan_keeps_the_input_kind():
    spent = S.normalize_spend({})
    a = S.replan_against_remaining(BUDGET, spent, input_dim=640, output_type="field", input_kind="field")
    b = S.replan_against_remaining(BUDGET, spent, input_dim=640, output_type="field")
    assert a["method_key"] == "fno" and b["method_key"] == "pca_gp"
