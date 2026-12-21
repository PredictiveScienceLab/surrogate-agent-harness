"""Tests for the two-currency spend ledger + replan-against-remaining (B1b)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema import DAG, Node, Artifact  # noqa: E402
import spend as S  # noqa: E402


def _collect(metrics):
    return Node("collect", "collect",
                outputs=[Artifact("data", "SurrogateData", "d")], metrics=metrics)


def _train(node_id, kind, metrics):
    return Node(node_id, kind,
                outputs=[Artifact("model", "SurrogateModel", "w")], metrics=metrics)


def _dag(nodes, dag_id="d1"):
    return DAG(id=dag_id, base_dir=tempfile.mkdtemp(), nodes=nodes, edges=[])


# --- spend currency math ------------------------------------------------------

def test_add_is_currencywise():
    a = {"sim_calls": 100, "compute_seconds": 30}
    b = {"sim_calls": 50, "gpu_hours": 2}
    t = S.add(a, b)
    assert t["sim_calls"] == 150 and t["compute_seconds"] == 30 and t["gpu_hours"] == 2


def test_normalize_fills_all_currencies():
    n = S.normalize_spend({"sim_calls": 7})
    assert set(n) == set(S.CURRENCIES) and n["sim_calls"] == 7 and n["gpu_hours"] == 0.0


# --- reading spend off a DAG --------------------------------------------------

def test_spend_from_dag_reads_collect_and_train():
    d = _dag([_collect({"sim_calls": 210}),
              _train("regress", "regress", {"compute_seconds": 45})])
    sp = S.spend_from_dag(d)
    assert sp["sim_calls"] == 210 and sp["compute_seconds"] == 45


def test_sim_calls_fallback_to_split_sizes():
    d = _dag([_collect({"n_train": 140, "n_val": 40, "n_test": 20})])
    assert S.spend_from_dag(d)["sim_calls"] == 200


def test_empty_metrics_contribute_nothing():
    d = _dag([_collect({}), _train("regress", "regress", {})])
    assert S.spend_from_dag(d) == S.empty_spend()


def test_accumulate_chain_sums_attempts():
    d1 = _dag([_collect({"sim_calls": 200}), _train("regress", "regress", {"compute_seconds": 30})], "d1")
    # a reuse replan: no collect spend, only new compute
    d2 = _dag([_train("operator", "operator", {"compute_seconds": 120})], "d2")
    t = S.accumulate_chain([d1, d2])
    assert t["sim_calls"] == 200            # data collected once, reused
    assert t["compute_seconds"] == 150      # compute re-spent each attempt


# --- remaining budget ---------------------------------------------------------

def test_remaining_reduces_declared_caps():
    budget = {"simulation": {"max_calls": 2000, "cost_per_call_seconds": 0.5},
              "compute": {"max_wall_seconds": 3600}}
    rem, ex = S.remaining_budget(budget, {"sim_calls": 1800, "compute_seconds": 600})
    assert rem["simulation"]["max_calls"] == 200
    assert rem["simulation"]["cost_per_call_seconds"] == 0.5    # non-cap field preserved
    assert rem["compute"]["max_wall_seconds"] == 3000
    assert ex == []


def test_remaining_floors_at_zero_and_flags_exhausted():
    budget = {"simulation": {"max_calls": 500}, "compute": {"max_gpu_hours": 4}}
    rem, ex = S.remaining_budget(budget, {"sim_calls": 700, "gpu_hours": 4})
    assert rem["simulation"]["max_calls"] == 0
    assert "sim_calls" in ex and "gpu_hours" in ex


def test_remaining_leaves_undeclared_caps_unbounded():
    # no max_calls declared -> stays absent (unbounded - spend is still unbounded)
    budget = {"simulation": {"cost_per_call_seconds": 0.1}, "compute": {}}
    rem, ex = S.remaining_budget(budget, {"sim_calls": 99})
    assert "max_calls" not in rem["simulation"] and ex == []


# --- the ledger ---------------------------------------------------------------

def test_ledger_records_and_persists():
    path = Path(tempfile.mkdtemp()) / "budget_spend.json"
    led = S.load_ledger(path)
    S.record_attempt(led, "d1", {"sim_calls": 200, "compute_seconds": 30})
    S.record_attempt(led, "d2", {"compute_seconds": 120}, reused_data=True)
    S.save_ledger(led, path)
    reloaded = S.load_ledger(path)
    assert reloaded["total"]["sim_calls"] == 200
    assert reloaded["total"]["compute_seconds"] == 150
    assert reloaded["attempts"][1]["reused_data"] is True


# --- replan against remaining (the anticipation step) -------------------------

def _budget(max_calls, cost=0.002, **comp):
    return {"simulation": {"max_calls": max_calls, "cost_per_call_seconds": cost},
            "compute": comp}


def test_replan_feasible_when_plenty_remains():
    plan = S.replan_against_remaining(_budget(2000), {"sim_calls": 100},
                                      input_dim=10, output_type="scalar")
    assert plan["feasibility"] in ("feasible", "modest")
    assert plan["replan"]["remaining_caps"]["max_calls"] == 1900


def test_replan_turns_infeasible_when_remaining_below_split_min():
    # spent almost all of 2000 calls -> only a handful left -> can't even split
    plan = S.replan_against_remaining(_budget(2000), {"sim_calls": 1995},
                                      input_dim=10, output_type="scalar")
    assert plan["feasibility"] == "infeasible"
    assert plan["replan"]["exhausted_axes"] == [] or "sim_calls" not in plan["replan"]["exhausted_axes"]


def test_replan_tightens_as_spend_grows():
    # GP-ARD floor for d=10 is ~100; leave ~80 -> below floor -> tight (still builds)
    plan = S.replan_against_remaining(_budget(2000), {"sim_calls": 1920},
                                      input_dim=10, output_type="scalar")
    assert plan["feasibility"] == "tight"


def test_replan_blocks_on_exhausted_compute():
    # the dr+gp -> FNO story: data reusable, but compute budget spent -> can't train again
    budget = _budget(5000, max_gpu_hours=4)
    plan = S.replan_against_remaining(budget, {"sim_calls": 600, "gpu_hours": 4},
                                      input_dim=8, output_type="field")
    assert plan["feasibility"] == "infeasible"
    assert "gpu_hours" in plan["replan"]["exhausted_axes"]
    assert any(w["rule_id"] == "compute_exhausted_on_replan" for w in plan["warnings"])


def test_remaining_reduces_renamed_training_cap():
    budget = {"simulation": {}, "compute": {"max_training_seconds": 3600}}
    rem, exhausted = S.remaining_budget(budget, {"compute_seconds": 600})
    assert rem["compute"]["max_training_seconds"] == 3000
    assert exhausted == []


def test_remaining_reduces_alias_only_budget():
    # a caller that still says max_wall_seconds (pre-rename budget dict)
    budget = {"simulation": {}, "compute": {"max_wall_seconds": 3600}}
    rem, exhausted = S.remaining_budget(budget, {"compute_seconds": 600})
    assert rem["compute"]["max_training_seconds"] == 3000
    assert rem["compute"]["max_wall_seconds"] == 3000   # mirrored for old readers


def test_replan_remaining_caps_reports_both_spellings():
    budget = {"simulation": {"max_calls": 500, "cost_per_call_seconds": 1.0},
              "compute": {"max_wall_seconds": 3600}}
    plan = S.replan_against_remaining(budget, {"compute_seconds": 600},
                                      input_dim=2, output_type="scalar")
    caps = plan["replan"]["remaining_caps"]
    assert caps["max_training_seconds"] == 3000
    assert caps["max_wall_seconds"] == 3000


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
