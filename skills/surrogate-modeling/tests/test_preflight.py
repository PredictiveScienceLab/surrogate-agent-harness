"""Calibration corpus for the budget-aware preflight planner (slice 1).

Labeled feasible / modest / tight / infeasible / unknown-cost scenarios for the
PURE feasibility core, plus cost-resolution and budget-loader cases. Mirrors the
metric-doctor / passthrough-probe test style. Run from the scripts dir's sibling:

    python -m pytest skills/surrogate-modeling/tests/test_preflight.py
    python skills/surrogate-modeling/tests/test_preflight.py        # stdlib fallback
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pytest  # noqa: E402

import preflight as pf  # noqa: E402


def _warns(plan):
    return {w["rule_id"] for w in plan["warnings"]}


# --- budget loader ------------------------------------------------------------

def test_missing_budget_file_is_empty_not_error():
    b = pf.read_budget(Path("/nonexistent/budget.yaml"))
    assert b == {"simulation": {}, "compute": {}, "session": {}}


def test_read_budget_top_level_block(tmp_path=None):
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "budget.yaml").write_text(
        "budget:\n"
        "  simulation:\n"
        "    max_calls: 500\n"
        "    cost_per_call_seconds: 2.0\n"
        "  compute:\n"
        "    where: cluster\n")
    b = pf.read_budget(d / "budget.yaml")
    assert b["simulation"]["max_calls"] == 500
    assert b["simulation"]["cost_per_call_seconds"] == 2.0
    assert b["compute"]["where"] == "cluster"
    assert b["session"] == {}


# --- cost resolution: declared > measured > problem-estimate > unknown --------

def test_read_budget_malformed_file_degrades_to_empty():
    # a PRESENT but unparseable budget must not crash; it degrades to empty (and
    # warns on stderr) rather than silently masking a declared budget elsewhere.
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "budget.yaml").write_text("budget:\n  simulation: [unterminated\n")
    assert pf.read_budget(d / "budget.yaml") == {"simulation": {}, "compute": {}, "session": {}}


# --- session section + max_training_seconds alias (session-budget design) -----

def test_read_budget_session_section():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "budget.yaml").write_text(
        "budget:\n"
        "  session:\n"
        "    max_seconds: 1800\n")
    b = pf.read_budget(d / "budget.yaml")
    assert b["session"]["max_seconds"] == 1800
    assert b["simulation"] == {} and b["compute"] == {}


def test_max_wall_seconds_aliases_to_max_training_seconds():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "budget.yaml").write_text(
        "budget:\n"
        "  compute:\n"
        "    max_wall_seconds: 14400\n")
    b = pf.read_budget(d / "budget.yaml")
    assert b["compute"]["max_training_seconds"] == 14400
    assert b["compute"]["max_wall_seconds"] == 14400   # old readers keep working


def test_max_training_seconds_wins_over_alias():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "budget.yaml").write_text(
        "budget:\n"
        "  compute:\n"
        "    max_wall_seconds: 100\n"
        "    max_training_seconds: 200\n")
    b = pf.read_budget(d / "budget.yaml")
    assert b["compute"]["max_training_seconds"] == 200   # explicit new name is never clobbered


def test_declared_cost_overrides_measured():
    b = {"simulation": {"cost_per_call_seconds": 5.0}, "compute": {}}
    cost, source, conf = pf.resolve_cost(b, problem_estimate=1.0, collected_cost=3.0)
    assert (cost, source) == (5.0, "declared")


def test_measured_used_when_no_declaration():
    b = {"simulation": {}, "compute": {}}
    cost, source, conf = pf.resolve_cost(b, problem_estimate=1.0, collected_cost=3.0)
    assert (cost, source) == (3.0, "measured")
    assert conf > 0.9


def test_problem_estimate_is_low_confidence_fallback():
    b = {"simulation": {}, "compute": {}}
    cost, source, conf = pf.resolve_cost(b, problem_estimate=1.0, collected_cost=None)
    assert (cost, source) == (1.0, "problem_estimate")
    assert conf < 0.5


def test_cost_unknown_when_nothing_available():
    b = {"simulation": {}, "compute": {}}
    cost, source, conf = pf.resolve_cost(b)
    assert cost is None and source == "unknown"


def test_cost_from_collected_data_reads_meta(tmp_path=None):
    import json
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "data_train").mkdir()
    (d / "data_train" / "meta.json").write_text(json.dumps({"n_samples": 10, "wall_time": 50.0}))
    (d / "data_val").mkdir()
    (d / "data_val" / "meta.json").write_text(json.dumps({"n_samples": 5, "wall_time": 25.0}))
    # 75s / 15 samples = 5s per call
    assert pf.cost_from_collected_data(d) == 5.0


def test_cost_from_collected_data_none_when_untimed(tmp_path=None):
    import json
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "data_train").mkdir()
    (d / "data_train" / "meta.json").write_text(json.dumps({"n_samples": 10, "wall_time": 0.0}))
    assert pf.cost_from_collected_data(d) is None


# --- feasibility ladder -------------------------------------------------------

def test_feasible_when_budget_exceeds_recommended():
    b = {"simulation": {"max_calls": 2000}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=1.0, cost_source="declared",
                                 data_floor=200, recommended_n=800, method_name="PCA+GP")
    assert plan["feasibility"] == "feasible"
    assert plan["ok"] is True
    assert plan["data_budget"]["n_train_target"] == int(800 * 0.7)


def test_modest_between_floor_and_recommended():
    b = {"simulation": {"max_calls": 400}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=1.0, cost_source="declared",
                                 data_floor=200, recommended_n=800, method_name="PCA+GP")
    assert plan["feasibility"] == "modest"
    assert "modest_budget" in _warns(plan)
    assert plan["ok"] is True


def test_tight_below_data_floor_warns_low_fidelity():
    b = {"simulation": {"max_calls": 120}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=1.0, cost_source="declared",
                                 data_floor=500, recommended_n=1000, method_name="FNO")
    assert plan["feasibility"] == "tight"
    assert "tight_low_fidelity" in _warns(plan)
    assert plan["ok"] is True   # tight is a warning, not a hard stop
    # the user-facing 'warn before low-fidelity' next-action is present
    assert any("low fidelity" in a.lower() for a in plan["next_actions"])


def test_infeasible_below_split_minimum():
    b = {"simulation": {"max_calls": 10}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=1.0, cost_source="declared",
                                 data_floor=200, recommended_n=800)
    assert plan["feasibility"] == "infeasible"
    assert plan["ok"] is False
    assert "below_split_minimum" in _warns(plan)


def test_infeasible_single_call_stops_before_running():
    # one call costs 100s; the whole sim budget is 60s -> cannot afford one sample
    b = {"simulation": {"max_seconds": 60}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=100.0, cost_source="declared",
                                 data_floor=200, recommended_n=800, method_name="FEM solve")
    assert plan["feasibility"] == "infeasible"
    assert plan["ok"] is False
    assert "infeasible_single_call" in _warns(plan)
    # the decisive guidance: do not start collection
    assert any("do not" in a.lower() or "stop" in a.lower() for a in plan["next_actions"])


def test_time_budget_with_unknown_cost_is_unknown_not_guess():
    b = {"simulation": {"max_seconds": 3600}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=None, cost_source="unknown",
                                 data_floor=200, recommended_n=800)
    assert plan["feasibility"] == "unknown_cost"
    assert "unknown_cost" in _warns(plan)
    assert any("measure" in a.lower() for a in plan["next_actions"])


def test_no_sim_budget_is_unbounded_feasible():
    b = {"simulation": {}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=None, cost_source="unknown",
                                 data_floor=200, recommended_n=800)
    assert plan["feasibility"] == "feasible"
    assert plan["data_budget"]["affordable_n"] is None


def test_time_budget_converts_to_call_count():
    # 1000s budget / 4s per call = 250 affordable calls
    b = {"simulation": {"max_seconds": 1000}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=4.0, cost_source="measured",
                                 data_floor=200, recommended_n=800, method_name="PCA+GP")
    assert plan["data_budget"]["affordable_n"] == 250
    assert plan["feasibility"] == "modest"   # 250 between floor 200 and recommended 800


def test_tighter_of_calls_and_time_binds():
    # max_calls 100 vs time-affords 250 -> 100 binds
    b = {"simulation": {"max_calls": 100, "max_seconds": 1000}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=4.0, cost_source="measured",
                                 data_floor=200, recommended_n=800)
    assert plan["data_budget"]["affordable_n"] == 100


def test_problem_estimate_adds_confirmation_warning():
    b = {"simulation": {"max_calls": 2000}, "compute": {}}
    plan = pf.assess_feasibility(b, cost_per_call=1.0, cost_source="problem_estimate",
                                 data_floor=200, recommended_n=800)
    assert "cost_is_an_estimate" in _warns(plan)


# --- method router (slice 3) --------------------------------------------------

def test_route_scalar_lowdim_to_gp():
    key, spec, rows, esc = pf.select_method(5, "scalar")
    assert key == "gp_ard" and spec["compute_class"] == "cheap_local"
    assert esc is None


def test_route_scalar_highdim_to_mlp():
    key, spec, rows, esc = pf.select_method(40, "scalar")
    assert key == "mlp"


def test_route_curve_to_pca_gp():
    key, spec, rows, esc = pf.select_method(8, "curve")
    assert key == "pca_gp"


def test_route_field_starts_pca_gp_with_fno_escalation():
    key, spec, rows, esc = pf.select_method(8, "grid_field")
    assert key == "pca_gp"                 # data-efficient start, not FNO
    assert esc is not None and "neural-operator" in esc


def test_gp_floor_scales_with_dim():
    floor, rec = pf._resolve_floor(pf.METHODS["gp_ard"], 10)
    assert floor == 100 and rec == 300


def test_plan_case_field_tight_names_pca_gp_alternative():
    # force FNO path by injecting its floor via a field+big-n scenario is not how
    # routing works (field -> pca_gp), so test the alternative naming on MLP instead:
    b = {"simulation": {"max_calls": 120}, "compute": {}}
    plan = pf.plan_case(input_dim=40, output_type="scalar", budget=b,
                        problem_estimate=1.0)
    assert plan["method"] == "MLP"
    assert plan["feasibility"] == "tight"
    tw = next(w for w in plan["warnings"] if w["rule_id"] == "tight_low_fidelity")
    assert "GP-ARD" in tw["suggested_fix"]        # MLP's data-efficient alternative


def test_plan_case_fno_compute_mismatch_flagged():
    # a field case with a big sim budget still STARTS as PCA+GP (no FNO compute class),
    # so to exercise compute_mismatch we route FNO directly via the spec check:
    cm = pf._compute_check(pf.METHODS["fno"], {"compute": {"where": "local"}})
    assert cm is not None and cm["rule_id"] == "compute_mismatch"
    ok = pf._compute_check(pf.METHODS["fno"], {"compute": {"where": "cluster", "max_gpu_hours": 4}})
    assert ok is None


def test_plan_case_feasible_scalar_end_to_end():
    b = {"simulation": {"max_calls": 1000}, "compute": {}}
    plan = pf.plan_case(input_dim=5, output_type="scalar", budget=b,
                        problem_estimate=1.0)
    assert plan["method"] == "GP-ARD"
    assert plan["skill_path"] == "regression"
    assert plan["feasibility"] == "feasible"
    # routing trace is prepended
    assert plan["decision_trace"][0]["step"] == "inputs"


def test_plan_case_infeasible_single_call_field():
    b = {"simulation": {"max_seconds": 30}, "compute": {}}
    plan = pf.plan_case(input_dim=3, output_type="field", budget=b,
                        problem_estimate=120.0)   # one solve ~120s > 30s budget
    assert plan["feasibility"] == "infeasible"
    assert any(w["rule_id"] == "infeasible_single_call" for w in plan["warnings"])


# --- session budget: run_context discovery + session_tight ---------------------

def _ctx(remaining, now_iso="2026-08-05T12:00:00+00:00"):
    """A run_context whose deadline is `remaining` seconds after the injected now."""
    from datetime import datetime, timedelta
    now = datetime.fromisoformat(now_iso)
    dl = (now + timedelta(seconds=remaining)).isoformat().replace("+00:00", "Z")
    return ({"session_max_seconds": 3600, "started_at": "2026-08-05T11:00:00Z",
             "deadline_utc": dl, "source": "budget"}, now)


def test_read_run_context_walks_up():
    import json as _json, tempfile
    root = Path(tempfile.mkdtemp())
    (root / "run_context.json").write_text(_json.dumps(
        {"session_max_seconds": 1800, "started_at": "2026-08-05T11:00:00Z",
         "deadline_utc": "2026-08-05T11:30:00Z", "source": "cli"}))
    nested = root / "workspace" / "surrogate"
    nested.mkdir(parents=True)
    ctx = pf.read_run_context(start_dir=nested)
    assert ctx and ctx["session_max_seconds"] == 1800


def test_read_run_context_absent_is_none():
    import tempfile
    assert pf.read_run_context(start_dir=Path(tempfile.mkdtemp())) is None


def test_read_run_context_garbage_is_none():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "run_context.json").write_text("{not json")
    assert pf.read_run_context(start_dir=d) is None


def test_session_remaining_seconds_pure():
    ctx, now = _ctx(1200)
    assert pf.session_remaining_seconds(ctx, now=now) == 1200
    assert pf.session_remaining_seconds(None) is None
    assert pf.session_remaining_seconds({"no": "deadline"}) is None


def test_plan_unchanged_without_run_context():
    budget = {"simulation": {"max_calls": 500, "cost_per_call_seconds": 1.0},
              "compute": {}, "session": {}}
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget)
    assert plan["feasibility"] == "feasible"
    assert plan["session"]["remaining_seconds"] is None


def test_session_tight_when_work_exceeds_remaining():
    # 500 calls x 10s = 5000s of collection alone against 1200s remaining
    budget = {"simulation": {"max_calls": 500, "cost_per_call_seconds": 10.0},
              "compute": {}, "session": {}}
    ctx, now = _ctx(1200)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "session_tight"
    assert plan["ok"] is True                      # advisory, like `tight`
    assert "session_tight" in _warns(plan)


def test_session_fits_leaves_verdict_alone():
    budget = {"simulation": {"max_calls": 500, "cost_per_call_seconds": 0.1},
              "compute": {}, "session": {}}
    ctx, now = _ctx(3600)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "feasible"


def test_training_cap_counts_against_session():
    # collection is trivial but the declared training cap alone exceeds the session
    budget = {"simulation": {"max_calls": 100, "cost_per_call_seconds": 0.1},
              "compute": {"max_training_seconds": 7200}, "session": {}}
    ctx, now = _ctx(1800)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "session_tight"


def test_deadline_passed_is_hard_gate():
    budget = {"simulation": {"max_calls": 100, "cost_per_call_seconds": 0.1},
              "compute": {}, "session": {}}
    ctx, now = _ctx(-60)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "session_tight"
    assert plan["ok"] is False
    assert any(w["hard_gate"] for w in plan["warnings"] if w["rule_id"] == "session_tight")


def test_infeasible_not_downgraded_by_session():
    budget = {"simulation": {"max_calls": 10}, "compute": {}, "session": {}}  # below split min
    ctx, now = _ctx(60)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "infeasible"


def test_infeasible_not_downgraded_by_session_even_past_deadline():
    # below split min AND the deadline has already passed — the hard-gate downstream
    # DAG check hard-blocks only on the literal string "infeasible", so the label
    # must survive; the session_tight warning still fires alongside it.
    budget = {"simulation": {"max_calls": 10}, "compute": {}, "session": {}}
    ctx, now = _ctx(-60)
    plan = pf.plan_case(input_dim=2, output_type="scalar", budget=budget,
                        run_context=ctx, now=now)
    assert plan["feasibility"] == "infeasible"
    assert plan["ok"] is False
    assert "session_tight" in _warns(plan)


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run_all() else 0)


# --- CLI without a budget file (note 198, R2) -----------------------------------
#
# The harness never ships budget.yaml; it writes run_context.json with the enforced
# session deadline. The CLI's default `--budget budget.yaml` must therefore fall
# through to an empty budget and still read run_context.json, exit 0, and write the
# plan — not fail on the missing file.

def test_cli_runs_without_budget_file_and_reads_run_context(tmp_path, monkeypatch):
    import json as _json
    (tmp_path / "run_context.json").write_text(_json.dumps(
        {"session_max_seconds": 1800, "started_at": "2030-01-01T00:00:00Z",
         "deadline_utc": "2030-01-01T00:30:00Z", "source": "cli"}))
    sur = tmp_path / "surrogate"
    sur.mkdir()
    (sur / "problem_def.py").write_text(
        "class _P:\n    input_dim = 2\n    outputs = []\n    cost_per_sample = 0.5\n"
        "problem = _P()\n")
    monkeypatch.chdir(sur)
    monkeypatch.delitem(sys.modules, "problem_def", raising=False)
    rc = pf.main(["--problem", "problem_def", "--out", "preflight_plan.json", "--quiet"])
    assert rc == 0
    plan = _json.loads((sur / "preflight_plan.json").read_text())
    assert plan["session"]["deadline_utc"] == "2030-01-01T00:30:00Z"
    assert plan["feasibility"] != "infeasible"


# ---------------------------------------------------------------------------
# Field / image inputs (note 225)
# ---------------------------------------------------------------------------

def _budget():
    return {"simulation": {"max_seconds": 36000, "cost_per_call_seconds": 1.0},
            "compute": {"gpu_hours": 4}, "session": {}}


def test_scalar_inputs_plan_exactly_as_before():
    for d, ot in ((6, "scalar"), (40, "scalar"), (6, "field"), (3, "curve")):
        a = pf.plan_case(input_dim=d, output_type=ot, budget=_budget(), now=0)
        b = pf.plan_case(input_dim=d, output_type=ot, budget=_budget(), now=0, input_kind="scalar")
        assert a == b and "input_kind" not in a
    assert pf.select_method(6, "field")[0] == "pca_gp"


def test_field_input_field_output_goes_to_the_operator():
    key, spec, rows, esc = pf.select_method(1024, "field", "field")
    assert key == "fno" and spec["skill_path"] == "neural-operator" and esc is None
    assert "PCA+GP over scalar inputs does not apply" in rows[-1]["detail"]
    plan = pf.plan_case(input_dim=1024, output_type="spatiotemporal", budget=_budget(), input_kind="field")
    assert plan["method_key"] == "fno" and plan["input_kind"] == "field"


def test_field_input_scalar_output_encodes_then_regresses():
    key, spec, rows, esc = pf.select_method(5001, "scalar", "field")
    assert key == "inpca_gp" and "convolutional" in esc
    plan = pf.plan_case(input_dim=784, output_type="scalar", budget=_budget(), input_kind="field")
    assert plan["method_key"] == "inpca_gp" and any("convolutional" in n for n in plan["notes"])
    with pytest.raises(ValueError):
        pf.select_method(3, "scalar", "image")


def test_problem_input_kind_and_refusals():
    from _internals import InputVar, OutputVar, ProblemSpec
    out = [OutputVar("u", "grid_field")]
    scalar = ProblemSpec(name="s", inputs=[InputVar("a", "scalar_continuous", 0.0, 1.0)], outputs=out)
    field = ProblemSpec(name="f", inputs=[InputVar("u0", "field", shape=(10, 64))], outputs=out,
                        generator=lambda n, seed: None)
    assert pf.problem_input_kind(scalar) == "scalar" and pf.problem_input_kind(field) == "field"
    assert pf.plan_from_problem(field)["method_key"] == "fno"
    noshape = ProblemSpec(name="n", inputs=[InputVar("u0", "field")], outputs=out, generator=lambda n, seed: None)
    with pytest.raises(ValueError, match="needs a shape"):
        pf.plan_from_problem(noshape)
    disc = ProblemSpec(name="d", inputs=[InputVar("k", "scalar_discrete")], outputs=out)
    with pytest.raises(ValueError, match="scalar_discrete"):
        pf.plan_from_problem(disc)


def test_field_plan_reports_data_size_and_cluster_only_advice():
    budget = {"simulation": {}, "compute": {}, "session": {}}
    big = pf.plan_case(input_dim=0, output_type="field", budget=budget, input_kind="field",
                              sample_bytes=168_000_000)
    assert big["data_size"]["bytes_per_sample"] == 168_000_000 and big["data_size"]["gb_at_train_target"] > 20
    assert any("collect what fits" in n for n in big["notes"])
    cm = [w for w in big["warnings"] if w["rule_id"] == "compute_mismatch"][0]
    assert "PCA+GP" not in cm["suggested_fix"] and "no CPU-friendly method" in cm["suggested_fix"]
    small = pf.plan_case(input_dim=0, output_type="field", budget=budget, input_kind="field", sample_bytes=8000)
    assert not any("collect what fits" in n for n in small.get("notes", []))
    scalar = pf.plan_case(input_dim=3, output_type="scalar", budget=budget)
    assert "data_size" not in scalar
