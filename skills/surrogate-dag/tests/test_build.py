"""Tests for from_preflight (plan -> starting DAG) and the DAG CLI."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build as B  # noqa: E402
from schema import DAG  # noqa: E402
import executor as X  # noqa: E402
import dag_cli  # noqa: E402
import helpers as H  # noqa: E402


def _plan(method_key, feasibility="feasible"):
    return {"feasibility": feasibility, "ok": feasibility != "infeasible",
            "method": method_key, "method_key": method_key,
            "data_budget": {"n_train_target": 200}}


def _ids(dag):
    return [n.id for n in dag.nodes]


def _edge_pairs(dag):
    return {(e.src_node, e.dst_node, e.type) for e in dag.edges}


# --- topologies ---------------------------------------------------------------

def test_scalar_gp_topology():
    d = B.from_preflight(_plan("gp_ard"))
    assert _ids(d) == ["preflight", "collect", "regress", "evaluate"]
    assert ("collect", "regress", "SurrogateData") in _edge_pairs(d)
    assert ("regress", "evaluate", "SurrogateModel") in _edge_pairs(d)
    assert X.validate_structure(d) == []


def test_mlp_uses_regression_skill():
    d = B.from_preflight(_plan("mlp"))
    assert d.node("regress").skill == "regression"
    assert X.validate_structure(d) == []


def test_pca_gp_single_field_inserts_reduce():
    d = B.from_preflight(_plan("pca_gp"))
    assert _ids(d) == ["preflight", "collect", "reduce", "regress", "evaluate"]
    assert ("collect", "reduce", "SurrogateData") in _edge_pairs(d)
    assert ("reduce", "regress", "DRManifest") in _edge_pairs(d)
    assert X.validate_structure(d) == []


def test_pca_gp_multifield_fans_out_and_combines():
    d = B.from_preflight(_plan("pca_gp"), fields=["u", "v"])
    ids = _ids(d)
    for nid in ("reduce_u", "regress_u", "reduce_v", "regress_v", "combine"):
        assert nid in ids
    pairs = _edge_pairs(d)
    assert ("regress_u", "combine", "FieldPredictions") in pairs
    assert ("regress_v", "combine", "FieldPredictions") in pairs
    assert ("combine", "evaluate", "SurrogateModel") in pairs
    assert d.strategy.endswith("multifield")
    assert X.validate_structure(d) == []
    # combine must NOT carry an all-fields `expect` — validate_edges broadcasts a
    # node's expect to EVERY incoming edge, which would wrongly require each single-
    # field FieldPredictions edge to contain all fields (the beam e2e bug).
    assert "expect" not in d.node("combine").params
    # genuine fan-out/in: combine depends on both field branches
    order = d.topological_order()
    assert order.index("reduce_u") < order.index("regress_u") < order.index("combine")


def test_fno_topology():
    d = B.from_preflight(_plan("fno"))
    assert _ids(d) == ["preflight", "collect", "operator", "evaluate"]
    assert ("collect", "operator", "SurrogateData") in _edge_pairs(d)
    assert d.node("operator").skill == "neural-operator"
    assert X.validate_structure(d) == []


# --- B1: budget plan -> collect node params -----------------------------------

def test_collect_carries_budgeted_train_cap():
    # n_train_target reaches the collect node as max_train_samples (the run.py knob),
    # so grow-until stops at the budgeted draw instead of the 10000 default.
    d = B.from_preflight(_plan("gp_ard"))   # _plan sets n_train_target=200
    assert d.node("collect").params["max_train_samples"] == 200


def test_collect_carries_sim_call_budget_and_cost():
    plan = {
        "feasibility": "feasible", "ok": True, "method": "GP-ARD", "method_key": "gp_ard",
        "cost": {"per_call_seconds": 3.5, "source": "declared"},
        "data_budget": {"n_train_target": 180, "affordable_n": 240},
    }
    p = B.from_preflight(plan).node("collect").params
    assert p["max_train_samples"] == 180        # the train cap run.py honors
    assert p["sim_call_budget"] == 240          # hard total-calls cap (context for B1b)
    assert p["cost_per_call_seconds"] == 3.5 and p["cost_source"] == "declared"


def test_collect_params_omit_absent_budget_keys():
    # a no-budget case (no n_train_target / affordable_n / cost) leaves collect clean —
    # no None noise, so an unbounded run still falls back to the run.py default.
    plan = {"feasibility": "feasible", "ok": True, "method_key": "gp_ard",
            "data_budget": {}}
    p = B.from_preflight(plan).node("collect").params
    assert "max_train_samples" not in p and "sim_call_budget" not in p
    assert "cost_per_call_seconds" not in p


def test_tight_plan_still_passes_its_smaller_cap():
    plan = {"feasibility": "tight", "ok": True, "method_key": "gp_ard",
            "data_budget": {"n_train_target": 35, "affordable_n": 50},
            "warnings": []}
    p = B.from_preflight(plan).node("collect").params
    assert p["max_train_samples"] == 35 and p["sim_call_budget"] == 50


def test_feasible_plan_has_no_budget_flag():
    d = B.from_preflight(_plan("gp_ard"))
    assert d.node("preflight").metrics["feasibility"] == "feasible"
    assert not any(e["event"] == "budget_flag" for e in d.events)
    assert d.node("preflight").doctor == {}


def test_tight_plan_is_flagged_in_node_and_ledger():
    # a tight (below-floor) plan still BUILDS (advisory gate) but is stamped loudly
    plan = {
        "feasibility": "tight", "ok": True, "method": "GP-ARD", "method_key": "gp_ard",
        "data_budget": {"n_train_target": 35},
        "warnings": [{"rule_id": "tight_low_fidelity", "severity": "high",
                      "message": "the budget affords ~50 samples, below the ~100 ..."}],
    }
    d = B.from_preflight(plan)
    pf = d.node("preflight")
    assert pf.metrics["feasibility"] == "tight"
    assert pf.doctor["feasibility"] == "tight"
    assert pf.doctor["warnings"][0]["rule_id"] == "tight_low_fidelity"
    flags = [e for e in d.events if e["event"] == "budget_flag"]
    assert len(flags) == 1 and flags[0]["feasibility"] == "tight"


def test_infeasible_plan_refused():
    try:
        B.from_preflight(_plan("pca_gp", feasibility="infeasible"))
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_unknown_method_refused():
    try:
        B.from_preflight({"feasibility": "feasible", "method_key": "bogus"})
        assert False, "expected ValueError"
    except ValueError:
        pass


# --- CLI ----------------------------------------------------------------------

def test_cli_build_then_status_then_check():
    base = Path(tempfile.mkdtemp())
    plan_path = base / "preflight_plan.json"
    plan_path.write_text(json.dumps(_plan("gp_ard")))
    dag_path = base / "dag.json"

    rc = dag_cli.main(["build", "--plan", str(plan_path), "--out", str(dag_path),
                       "--base-dir", str(base)])
    assert rc == 0 and dag_path.exists()

    # nothing collected yet: the preflight->collect edge has a real plan, the rest pending
    rc = dag_cli.main(["check", "--dag", str(dag_path)])
    assert rc == 0   # in-progress: missing artifacts are 'pending', not faults

    # advance + persist
    rc = dag_cli.main(["set-status", "--dag", str(dag_path), "--node", "preflight",
                       "--status", "done"])
    assert rc == 0
    saved = json.loads(dag_path.read_text())
    assert any(e.get("event") == "status" for e in saved["events"])

    rc = dag_cli.main(["status", "--dag", str(dag_path)])
    assert rc == 0


def test_cli_check_final_flags_missing_and_passthrough():
    base = Path(tempfile.mkdtemp())
    plan_path = base / "preflight_plan.json"
    plan_path.write_text(json.dumps(_plan("gp_ard")))   # full plan (doubles as BudgetPlan artifact)
    dag_path = base / "dag.json"
    dag_cli.main(["build", "--plan", str(plan_path), "--out", str(dag_path),
                  "--base-dir", str(base)])
    # --final treats the not-yet-built collect/regress artifacts as faults
    rc = dag_cli.main(["check", "--dag", str(dag_path), "--final"])
    assert rc == 2


# --- R4 (note 198): build stamps the paths the leaf skills actually write ----------
#
# The project root is the directory holding `surrogate/` (the harness's
# `{workspace}/workspace/`, where model.py must land). preflight runs from `surrogate/`
# and writes `preflight_plan.json` THERE; collect writes `surrogate/surrogate_data`;
# the companion model.py lives at the root; DR at `dr/run`. In September every first
# `check` failed because build stamped `preflight_plan.json` and `workspace/model.py`.

def test_build_stamps_paths_the_leaf_skills_write():
    dag = B.from_preflight(_plan("gp_ard"))
    paths = {n.id: n.outputs[0].path for n in dag.nodes}
    assert paths["preflight"] == "surrogate/preflight_plan.json"
    assert paths["collect"] == "surrogate/surrogate_data"
    assert paths["regress"] == "."          # model.py at the project root
    dag = B.from_preflight(_plan("pca_gp"), fields=["u"])
    paths = {n.id: n.outputs[0].path for n in dag.nodes}
    assert paths["reduce"] == "dr/run"
    assert paths["regress"] == "."


def _skill_layout(base, plan):
    """Lay the project root out exactly as surrogate-modeling/SKILL.md steps 0-6b do."""
    sur = base / "surrogate"
    sur.mkdir()
    (sur / "preflight_plan.json").write_text(json.dumps(plan))
    H.make_surrogate_data(sur / "surrogate_data")
    H.make_surrogate_model(base)                      # model.py + X_test/Y_test at the root
    return base


def test_first_check_after_regress_passes_on_skill_layout():
    base = _skill_layout(Path(tempfile.mkdtemp()), _plan("gp_ard"))
    dag_path = base / "dag.json"
    rc = dag_cli.main(["build", "--plan", str(base / "surrogate" / "preflight_plan.json"),
                       "--out", str(dag_path), "--base-dir", str(base)])
    assert rc == 0
    for node in ("preflight", "collect", "regress"):
        assert dag_cli.main(["set-status", "--dag", str(dag_path), "--node", node,
                             "--status", "done"]) == 0
    assert dag_cli.main(["check", "--dag", str(dag_path)]) == 0
    dag = DAG.from_dict(json.loads(dag_path.read_text()))
    rules = {f["rule_id"] for f in X.validate_edges(dag, scope="produced")["findings"]}
    assert not {r for r in rules if r.endswith("_missing")}, rules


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


def test_check_final_passes_on_complete_skill_layout_without_results_json(tmp_path):
    """`check --final` validates every edge regardless of node status; it never looks for
    results.json (no edge has `evaluate` as producer), so on a complete build it passes
    even though the harness writes results.json only after the session (note 198 R4
    review finding 1)."""
    import json as _json
    import subprocess, sys
    base = tmp_path / "proj"
    base.mkdir()
    _skill_layout(base, _plan("gp_ard"))
    cli = Path(__file__).resolve().parents[1] / "dag_cli.py"
    run = lambda *a: subprocess.run([sys.executable, str(cli), *a], cwd=base, capture_output=True, text=True)
    r = run("build", "--plan", "surrogate/preflight_plan.json", "--out", "dag.json", "--base-dir", ".")
    assert r.returncode == 0, r.stdout + r.stderr
    for n in ("preflight", "collect", "regress", "evaluate"):
        assert run("set-status", "--dag", "dag.json", "--node", n, "--status", "done").returncode == 0
    r = run("check", "--dag", "dag.json", "--final")
    assert not (base / "results.json").exists()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "results.json" not in r.stdout
