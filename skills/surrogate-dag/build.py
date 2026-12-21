"""Build the STARTING DAG from a preflight plan.

`from_preflight(plan)` turns a `preflight_plan.json` (method_key + the case shape)
into the initial pipeline DAG — the topology the chosen method implies, with artifact
paths following the surrogate-modeling skill's directory conventions. This is the
plan -> DAG bridge; re-planning (designing the NEXT DAG) stays the agent's job and is
not done here.

Topologies (method_key -> nodes):
  gp_ard / mlp (scalar)     preflight -> collect -> regress -> evaluate
  pca_gp (single field)     preflight -> collect -> reduce  -> regress -> evaluate
  pca_gp (multi-field)      preflight -> collect -> {reduce_f -> regress_f}* -> combine -> evaluate
  fno (grid field)          preflight -> collect -> operator -> evaluate

Artifact path conventions (relative to base_dir; override via the kwargs):
  preflight_plan.json · surrogate/surrogate_data · dr[/_<field>]/run ·
  preds_<field> · workspace (model.py + X_test/Y_test) · results.json
"""

from __future__ import annotations

from schema import DAG, Node, Edge, Artifact  # type: ignore

# method_key -> skill label recorded on the producing node
_SKILL = {
    "gp_ard": "regression", "mlp": "regression",
    "pca_gp": "regression", "fno": "neural-operator",
    "inpca_gp": "regression",
}


def _n(node_id, kind, skill, out_name, out_type, out_path, **params):
    return Node(id=node_id, kind=kind, skill=skill, params=params or {},
                outputs=[Artifact(out_name, out_type, out_path)])


def _collect_params(plan):
    """The budget knobs the plan implies for the collect node (B1: plan -> run.py).

    Closes the plan->execution loop: preflight computes how many samples the budget
    affords, but until now that number never reached the collect runner, so
    `run.py grow-until` fell back to its default ceiling (max_train_samples=10000),
    untethered from the budget. We stamp it onto the collect node so the agent passes
    it into run.py's `--config`, and the grow loop stops at the budgeted draw.

    Carries (only when the plan supplies them, so a no-budget case stays clean):
      max_train_samples  <- data_budget.n_train_target  (the run.py knob)
      sim_call_budget    <- data_budget.affordable_n     (hard total-calls cap; context)
      cost_per_call_seconds / cost_source                (per-call cost + provenance)
    The last two are not consumed by run.py today; they are recorded so the run ledger
    can account simulator spend per attempt — the foundation B1b builds on.
    """
    db = plan.get("data_budget") or {}
    cost = plan.get("cost") or {}
    params = {}
    if db.get("n_train_target") is not None:
        params["max_train_samples"] = int(db["n_train_target"])
    if db.get("affordable_n") is not None:
        params["sim_call_budget"] = int(db["affordable_n"])
    if cost.get("per_call_seconds") is not None:
        params["cost_per_call_seconds"] = cost["per_call_seconds"]
        params["cost_source"] = cost.get("source")
    return params


def from_preflight(plan, *, fields=None, base_dir=".",
                   data_dir="surrogate/surrogate_data", workspace_dir=".",
                   plan_path="surrogate/preflight_plan.json", results_path="results.json",
                   dag_id="dag-1", encoded_dir="surrogate/surrogate_data_encoded"):
    """Construct the initial DAG implied by a preflight plan.

    Artifact paths are relative to `base_dir`, the PROJECT ROOT: the directory holding
    `surrogate/`, i.e. the harness's `{workspace}/workspace/` where `model.py` must
    land. The defaults are the paths the leaf skills actually write (note 198, R4):
    preflight runs from `surrogate/` and writes `preflight_plan.json` there, collect
    writes `surrogate/surrogate_data`, the companion `model.py` sits at the root
    (`workspace_dir="."`), DR at `dr/run` (`dr_<f>/run` per field). In September the
    stamps were `preflight_plan.json` and `workspace/model.py`, and the first `check`
    failed in every run that ran it.

    Parameters
    ----------
    plan : dict
        A preflight plan envelope (preflight.plan_case / plan_from_problem output).
        Must carry `method_key` and not be `infeasible`.
    fields : list[str] | None
        Output field names. With >1 and a reduced (pca_gp) method, build the
        multi-field fan-out + combine. Defaults to a single output.
    """
    feas = plan.get("feasibility")
    if feas == "infeasible":
        raise ValueError(
            "cannot build a DAG from an INFEASIBLE preflight plan — re-plan with a "
            "larger budget or a different strategy before constructing a pipeline.")
    method = plan.get("method_key")
    if method not in _SKILL:
        raise ValueError(f"preflight plan has unknown method_key {method!r}; "
                         f"expected one of {sorted(_SKILL)}.")
    skill = _SKILL[method]
    strategy = f"{method}" + ("_multifield" if (fields and len(fields) > 1) else "")

    nodes = [
        _n("preflight", "preflight", "surrogate-modeling", "plan", "BudgetPlan", plan_path),
        _n("collect", "collect", "surrogate-modeling", "data", "SurrogateData", data_dir,
           **_collect_params(plan)),
    ]
    edges = [Edge("preflight", "plan", "collect", "plan", "BudgetPlan")]

    def _add_evaluate(model_src_node):
        nodes.append(_n("evaluate", "evaluate", "harness", "metrics", "Metrics", results_path))
        edges.append(Edge(model_src_node, "model", "evaluate", "model", "SurrogateModel"))

    if method in ("gp_ard", "mlp"):
        # scalar: regress directly from SurrogateData
        nodes.append(_n("regress", "regress", skill, "model", "SurrogateModel", workspace_dir))
        edges.append(Edge("collect", "data", "regress", "data", "SurrogateData"))
        _add_evaluate("regress")

    elif method == "fno":
        nodes.append(_n("operator", "operator", skill, "model", "SurrogateModel", workspace_dir))
        edges.append(Edge("collect", "data", "operator", "data", "SurrogateData"))
        _add_evaluate("operator")

    elif method == "inpca_gp":
        # field/image input, scalar output: encode X to PCA scores (encode_inputs.py
        # writes a SurrogateData dir with 2-D X), then the ordinary scalar regress.
        nodes.append(_n("encode", "encode", "surrogate-modeling", "data", "SurrogateData",
                        encoded_dir))
        nodes.append(_n("regress", "regress", skill, "model", "SurrogateModel", workspace_dir))
        edges.append(Edge("collect", "data", "encode", "data", "SurrogateData"))
        edges.append(Edge("encode", "data", "regress", "data", "SurrogateData"))
        _add_evaluate("regress")

    elif method == "pca_gp":
        flds = list(fields) if fields else ["y"]
        if len(flds) == 1:
            f = flds[0]
            nodes.append(_n("reduce", "reduce", "dimensionality-reduction",
                            "dr", "DRManifest", "dr/run", field=f))
            nodes.append(_n("regress", "regress", skill, "model", "SurrogateModel",
                            workspace_dir, field=f))
            edges.append(Edge("collect", "data", "reduce", "data", "SurrogateData"))
            edges.append(Edge("reduce", "dr", "regress", "dr", "DRManifest"))
            _add_evaluate("regress")
        else:
            # multi-field fan-out: per-field reduce -> regress, then combine.
            # NOTE: do NOT put expect={"fields": flds} on combine — validate_edges
            # broadcasts a node's `expect` to EVERY incoming edge, so the all-fields
            # set would be wrongly required of each single-field FieldPredictions edge
            # (each carries one field). Per-field identity is encoded by the edge slot
            # + the preds_<f> path; precise per-edge field checks are a follow-up.
            nodes.append(_n("combine", "combine", "surrogate-modeling",
                            "model", "SurrogateModel", workspace_dir))
            for f in flds:
                rn, gn = f"reduce_{f}", f"regress_{f}"
                nodes.append(_n(rn, "reduce", "dimensionality-reduction",
                                "dr", "DRManifest", f"dr_{f}/run", field=f))
                nodes.append(_n(gn, "regress", skill, "pred", "FieldPredictions",
                                f"preds_{f}", field=f))
                edges.append(Edge("collect", "data", rn, "data", "SurrogateData"))
                edges.append(Edge(rn, "dr", gn, "dr", "DRManifest"))
                edges.append(Edge(gn, "pred", "combine", f, "FieldPredictions"))
            _add_evaluate("combine")

    dag = DAG(id=dag_id, strategy=strategy, base_dir=base_dir,
              nodes=nodes, edges=edges)
    _annotate_budget(dag, plan)
    return dag


def _annotate_budget(dag, plan):
    """Record the preflight verdict on the DAG so a non-clean budget is LOUD.

    A `tight` (likely-low-fidelity) plan still builds — the budget gate is advisory
    (decided 2026-06-26) — but the verdict and its high-severity warnings are stamped
    onto the preflight node and the ledger, so a low-fidelity build is unmissable on
    review (the "proceed but flag loudly" behavior, the only signal a headless run gets).
    """
    feas = plan.get("feasibility", "feasible")
    pf = dag.node("preflight")
    if pf is not None:
        pf.metrics = {"feasibility": feas,
                      "n_train_target": (plan.get("data_budget") or {}).get("n_train_target")}
    if feas == "feasible":
        return
    warns = [{"rule_id": w.get("rule_id"), "severity": w.get("severity"),
              "message": w.get("message")}
             for w in plan.get("warnings", [])
             if w.get("severity") in ("critical", "high")]
    if pf is not None:
        pf.doctor = {"feasibility": feas, "warnings": warns}
    dag.log("budget_flag", feasibility=feas,
            warnings=[w["rule_id"] for w in warns])
