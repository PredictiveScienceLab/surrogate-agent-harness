"""Tests for DAG integrity + the edge-validating topological pass (no skill engine)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import DAG, Node, Edge, Artifact  # noqa: E402
import executor as X  # noqa: E402
import helpers as H  # noqa: E402


def _rules(findings):
    return {f["rule_id"] for f in findings}


# --- validate_structure (DAG-definition integrity, no disk) -------------------

def _good_linear():
    nodes = [
        Node(id="collect", kind="collect", outputs=[Artifact("data", "SurrogateData", "sd")]),
        Node(id="regress", kind="regress", outputs=[Artifact("model", "SurrogateModel", "ws")]),
        Node(id="evaluate", kind="evaluate", outputs=[Artifact("m", "Metrics", "results.json")]),
    ]
    edges = [
        Edge("collect", "data", "regress", "data", "SurrogateData"),
        Edge("regress", "model", "evaluate", "model", "SurrogateModel"),
    ]
    return DAG(id="d", nodes=nodes, edges=edges)


def test_structure_valid():
    assert X.validate_structure(_good_linear()) == []


def test_structure_unknown_edge_type():
    d = _good_linear()
    d.edges[0].type = "Nope"
    assert "dag_unknown_edge_type" in _rules(X.validate_structure(d))


def test_structure_missing_source_output():
    d = _good_linear()
    d.edges[0].src_output = "ghost"
    assert "dag_edge_bad_output" in _rules(X.validate_structure(d))


def test_structure_edge_type_mismatch():
    d = _good_linear()
    # edge claims SurrogateData but the source artifact is typed otherwise
    d.nodes[0].outputs[0].type = "DRManifest"
    assert "dag_edge_type_mismatch" in _rules(X.validate_structure(d))


def test_structure_unknown_node_kind():
    d = _good_linear()
    d.nodes[0].kind = "frobnicate"
    assert "dag_unknown_node_kind" in _rules(X.validate_structure(d))


def test_structure_cycle():
    d = _good_linear()
    d.edges.append(Edge("evaluate", "m", "collect", "x", "Metrics"))
    assert "dag_cycle" in _rules(X.validate_structure(d))


# --- a real multi-field DAG with on-disk artifacts ----------------------------

def _multifield_dag(base):
    """preflight -> collect -> {reduce_u, reduce_v} -> {regress_u, regress_v}
       -> combine -> evaluate. Genuine fan-out + fan-in."""
    base = Path(base)
    # build artifacts on disk
    H.make_budget_plan(base / "preflight_plan.json")
    H.make_surrogate_data(base / "sd", fields=("u", "v"))
    H.make_dr_manifest(base / "dr_u", output_name="z")
    H.make_dr_manifest(base / "dr_v", output_name="z")
    H.make_field_predictions(base / "pred_u", fields=("u",))
    H.make_field_predictions(base / "pred_v", fields=("v",))
    H.make_surrogate_model(base / "ws")

    nodes = [
        Node("preflight", "preflight", outputs=[Artifact("plan", "BudgetPlan", "preflight_plan.json")]),
        Node("collect", "collect", outputs=[Artifact("data", "SurrogateData", "sd")]),
        Node("reduce_u", "reduce", outputs=[Artifact("dr", "DRManifest", "dr_u")]),
        Node("reduce_v", "reduce", outputs=[Artifact("dr", "DRManifest", "dr_v")]),
        Node("regress_u", "regress", outputs=[Artifact("pred", "FieldPredictions", "pred_u")]),
        Node("regress_v", "regress", outputs=[Artifact("pred", "FieldPredictions", "pred_v")]),
        Node("combine", "combine", outputs=[Artifact("model", "SurrogateModel", "ws")]),
        Node("evaluate", "evaluate", outputs=[Artifact("metrics", "Metrics", "results.json")]),
    ]
    edges = [
        Edge("preflight", "plan", "collect", "plan", "BudgetPlan"),
        Edge("collect", "data", "reduce_u", "data", "SurrogateData"),
        Edge("collect", "data", "reduce_v", "data", "SurrogateData"),
        Edge("reduce_u", "dr", "regress_u", "dr", "DRManifest"),
        Edge("reduce_v", "dr", "regress_v", "dr", "DRManifest"),
        Edge("regress_u", "pred", "combine", "u", "FieldPredictions"),
        Edge("regress_v", "pred", "combine", "v", "FieldPredictions"),
        Edge("combine", "model", "evaluate", "model", "SurrogateModel"),
    ]
    return DAG(id="mf", strategy="pca_gp_multifield", base_dir=str(base),
               nodes=nodes, edges=edges)


def test_multifield_structure_and_edges_valid():
    base = Path(tempfile.mkdtemp())
    d = _multifield_dag(base)
    assert X.validate_structure(d) == []
    for n in d.nodes:                                 # a fully-built DAG
        d.set_status(n.id, "done")
    report = X.validate_edges(d)
    assert report["ok"] is True
    assert report["n_checked"] == len(d.edges)        # all producers done -> all checked
    assert all(r["status"] == "valid" for r in report["edge_results"])
    # the pass ledgered an event per edge
    assert sum(1 for e in d.events if e["event"] == "edge_validated") == len(d.edges)


def test_multifield_broken_artifact_flags_just_that_edge():
    base = Path(tempfile.mkdtemp())
    d = _multifield_dag(base)
    for n in d.nodes:
        d.set_status(n.id, "done")
    # corrupt the u-field DR codes (rank mismatch)
    import numpy as np
    np.save(base / "dr_u" / "data_train" / "Y_z.npy", np.zeros((12, 99)))
    report = X.validate_edges(d)
    assert report["ok"] is False
    bad = [r for r in report["edge_results"] if r["status"] == "invalid"]
    assert len(bad) == 1 and "reduce_u" in bad[0]["edge"]
    assert "edge_dr_manifest_bad_codes" in _rules(report["findings"])


def test_validate_edges_gates_on_producer_status():
    # only a DONE producer's edge is validated; a pending producer's edge is skipped,
    # even if its destination dir happens to exist (the empty-workspace trap).
    base = Path(tempfile.mkdtemp())
    H.make_budget_plan(base / "preflight_plan.json")
    (base / "ws").mkdir()                                  # empty dest dir pre-exists
    nodes = [
        Node("preflight", "preflight", outputs=[Artifact("plan", "BudgetPlan", "preflight_plan.json")]),
        Node("collect", "collect", outputs=[Artifact("data", "SurrogateData", "sd")]),
        Node("regress", "regress", outputs=[Artifact("model", "SurrogateModel", "ws")]),
    ]
    edges = [
        Edge("preflight", "plan", "collect", "plan", "BudgetPlan"),
        Edge("collect", "data", "regress", "data", "SurrogateData"),
    ]
    d = DAG(id="p", base_dir=str(base), nodes=nodes, edges=edges)
    d.set_status("preflight", "done")                      # only preflight has run
    report = X.validate_edges(d)
    assert report["ok"] is True
    statuses = {r["edge"].split("->")[0]: r["status"] for r in report["edge_results"]}
    assert statuses["preflight.plan"] == "valid"          # producer done -> validated
    assert statuses["collect.data"] == "pending"          # collect not done -> skipped


def test_validate_edges_scope_all_audits_everything():
    base = Path(tempfile.mkdtemp())
    H.make_budget_plan(base / "preflight_plan.json")
    nodes = [
        Node("preflight", "preflight", outputs=[Artifact("plan", "BudgetPlan", "preflight_plan.json")]),
        Node("collect", "collect", outputs=[Artifact("data", "SurrogateData", "sd")]),  # missing
    ]
    edges = [Edge("preflight", "plan", "collect", "plan", "BudgetPlan")]
    d = DAG(id="p", base_dir=str(base), nodes=nodes, edges=edges)
    # scope="all" validates even though no node is `done`
    report = X.validate_edges(d, scope="all")
    assert report["n_checked"] == 1 and report["ok"] is True


# --- ready_nodes --------------------------------------------------------------

def test_ready_nodes_progression():
    d = _good_linear()
    assert X.ready_nodes(d) == ["collect"]                 # no upstream deps
    d.set_status("collect", "done")
    assert X.ready_nodes(d) == ["regress"]
    d.set_status("regress", "done")
    assert X.ready_nodes(d) == ["evaluate"]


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
