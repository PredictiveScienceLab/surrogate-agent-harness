"""Tests for the DAG schema: topology, cycle detection, ledger, serialization."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema import DAG, Node, Edge, Artifact  # noqa: E402


def _linear_dag():
    nodes = [
        Node(id="collect", kind="collect",
             outputs=[Artifact("data", "SurrogateData", "surrogate_data")]),
        Node(id="regress", kind="regress",
             outputs=[Artifact("model", "SurrogateModel", "ws")]),
        Node(id="evaluate", kind="evaluate",
             outputs=[Artifact("metrics", "Metrics", "results.json")]),
    ]
    edges = [
        Edge("collect", "data", "regress", "data", "SurrogateData"),
        Edge("regress", "model", "evaluate", "model", "SurrogateModel"),
    ]
    return DAG(id="d1", strategy="scalar_gp", nodes=nodes, edges=edges)


def test_topological_order_linear():
    d = _linear_dag()
    assert d.topological_order() == ["collect", "regress", "evaluate"]


def test_topological_order_detects_cycle():
    d = _linear_dag()
    d.edges.append(Edge("evaluate", "metrics", "collect", "x", "Metrics"))  # back-edge
    try:
        d.topological_order()
        assert False, "expected a cycle error"
    except ValueError:
        pass


def test_fanout_fanin_orders_deps_first():
    nodes = [
        Node(id="c", kind="collect", outputs=[Artifact("data", "SurrogateData", "sd")]),
        Node(id="ru", kind="reduce", outputs=[Artifact("dr", "DRManifest", "dru")]),
        Node(id="rv", kind="reduce", outputs=[Artifact("dr", "DRManifest", "drv")]),
        Node(id="cmb", kind="combine", outputs=[Artifact("m", "SurrogateModel", "ws")]),
    ]
    edges = [
        Edge("c", "data", "ru", "data", "SurrogateData"),
        Edge("c", "data", "rv", "data", "SurrogateData"),
        Edge("ru", "dr", "cmb", "u", "DRManifest"),
        Edge("rv", "dr", "cmb", "v", "DRManifest"),
    ]
    d = DAG(id="mf", nodes=nodes, edges=edges)
    order = d.topological_order()
    assert order.index("c") < order.index("ru") < order.index("cmb")
    assert order.index("c") < order.index("rv") < order.index("cmb")


def test_set_status_logs_and_validates():
    d = _linear_dag()
    d.set_status("collect", "done")
    assert d.node("collect").status == "done"
    assert d.events[-1] == {"event": "status", "node": "collect", "status": "done"}
    try:
        d.set_status("collect", "bogus")
        assert False
    except ValueError:
        pass
    try:
        d.set_status("nope", "done")
        assert False
    except KeyError:
        pass


def test_incoming_outgoing():
    d = _linear_dag()
    assert [e.src_node for e in d.incoming("regress")] == ["collect"]
    assert [e.dst_node for e in d.outgoing("regress")] == ["evaluate"]


def test_serialization_roundtrip():
    d = _linear_dag()
    d.set_status("collect", "done")
    d.node("regress").metrics = {"nrmse": 0.03}
    restored = DAG.from_dict(d.to_dict())
    assert restored.to_dict() == d.to_dict()
    assert restored.node("regress").metrics == {"nrmse": 0.03}
    assert restored.node("collect").status == "done"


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
