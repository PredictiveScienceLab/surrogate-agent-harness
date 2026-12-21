"""Budget-aware preflight planner for the surrogate-modeling orchestrator.

The orchestrator's method-selection and data-budgeting are today PROSE the agent
has to remember (SKILL.md 6c: "PCA+GP plateau -> neural-operator", "d>20 -> MLP").
And nothing reads a BUDGET: a case can ask for a surrogate under a wall-time / CPU /
GPU constraint, and we only discover infeasibility after burning simulator calls.

This planner is the executable, side-effect-free FRONT END to that — modelled on
cluster-slurm's `plan-workload` (returns a decision trace, runs nothing) and the
metric doctor (a pure function emitting structured findings). It reads a case +
its budget and emits a plan BEFORE any simulator call:

    feasibility  : feasible | modest | tight | infeasible | unknown_cost
    data_budget  : how many samples the budget affords vs the method needs
    decision_trace, warnings, next_actions

Two user-driven feedback rules are first-class here:
  * infeasible_single_call — if ONE simulator call already exceeds the whole
    simulation budget, stop and say so BEFORE running it (never burn the run).
  * tight_low_fidelity — if the budget only affords fewer points than the
    recommended method's data floor, warn that the result will likely miss the
    threshold and offer options, BEFORE committing.

Design boundaries (agreed 2026-06-26):
  * The planner is PURE BY DEFAULT — it never calls the simulator. The "measure
    cost by running one sample" path is an explicit, opt-in action (see
    `measure_cost_via_one_call`), so the planner can stay a no-side-effect plan.
  * It is a SEPARATE module from run.py — run.py stays focused on data collection.
  * Budget lives in a standalone per-case `budget.yaml` read only here; the
    data-collection core (run.py / _internals.py) is untouched.

Slice 1 (this file) ships: the budget schema + loader, cost resolution, and the
pure feasibility core + plan envelope. The method-selection ROUTER and the
per-method data-floor / compute-cost TABLE are slice 3 — for now `assess_feasibility`
takes `data_floor` / `recommended_n` as parameters so the core is testable in
isolation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

# Reuse the shared finding schema for warnings, so a plan's warnings render in the
# same shape as doctor/probe findings. Falls back to a local maker matching the schema
# when the shared module isn't reachable.
#
# Sandbox-safe discovery (note 198, R1). The agent runs a WORKSPACE COPY of this file
# inside an iar capsule whose seatbelt profile is `(deny default)`: a `Path.exists()` on
# any path outside the capsule raises PermissionError instead of returning False, and
# the September walk-up crashed on its first probe past the capsule root (note 197).
# So: (1) every probe is guarded, (2) the installed copy under $CLAUDE_CONFIG_DIR/skills
# is tried first, (3) the dev-time walk-up stops at `capsules/` or $HOME. These three
# helpers duplicate skills/surrogate-dag/_locate.py on purpose: this file travels alone.
def _safe_exists(p):
    try:
        return Path(p).exists()
    except OSError:
        return False


def _walk_roots(start):
    """Yield `start` and its ancestors, stopping before `capsules/` or `$HOME`."""
    import os
    start = Path(start).resolve()
    home = Path(os.environ["HOME"]).resolve() if os.environ.get("HOME") else None
    for p in [start, *start.parents]:
        if p.name == "capsules" or (home is not None and p == home):
            return
        yield p


def _find_shared_diagnostics():
    import os
    cand = (Path(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser()
            / "skills" / "surrogate-shared" / "diagnostics")
    if _safe_exists(cand / "metric_doctor.py"):
        return cand
    for root in _walk_roots(Path(__file__).resolve()):
        cand = root / "skills" / "surrogate-shared" / "diagnostics"
        if _safe_exists(cand / "metric_doctor.py"):
            return cand
    return None


def _load_make_finding():
    import sys
    cand = _find_shared_diagnostics()
    if cand is not None:
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        try:
            import metric_doctor  # type: ignore
            return metric_doctor.make_finding
        except Exception:
            pass

    def _mf(rule_id, severity, message, suggested_fix, *, confidence=0.9,
            needs_measurement=False, next_action=None, hard_gate=False):
        return {"rule_id": rule_id, "severity": severity,
                "confidence": round(float(confidence), 3), "message": message,
                "suggested_fix": suggested_fix,
                "needs_measurement": bool(needs_measurement),
                "next_action": next_action, "hard_gate": bool(hard_gate)}
    return _mf


make_finding = _load_make_finding()


SCHEMA_VERSION = "1"

# Smallest dataset that can still form the 70/20/10 train/val/test split with
# run.py's per-split minimum of 8 each (compute_sample_plan). Below this, the case
# cannot produce a usable split at all.
DEFAULT_SPLITS_MIN = 24


# ---------------------------------------------------------------------------
# Budget schema + loader
#
# A standalone per-case `budget.yaml`. EVERY field is optional — the planner uses
# whatever is present and records what was missing in the decision trace.
#
#   budget:
#     simulation:
#       max_calls: 2000             # cap on simulator calls
#       max_seconds: 7200           # OR total simulator wall-time budget
#       cost_per_call_seconds: 3.5  # hand-declared OVERRIDE of the measured cost
#     compute:
#       max_training_seconds: 14400 # surrogate-TRAINING wall-clock (alias: max_wall_seconds)
#       max_gpu_hours: 4            # GPU-hours / Purdue SUs
#       where: cluster              # local | cluster
#     session:
#       max_seconds: 3600           # the AGENT'S OWN TURN — distinct from training compute
# ---------------------------------------------------------------------------

_EMPTY_BUDGET = {"simulation": {}, "compute": {}, "session": {}}


def read_budget(path):
    """Load a case `budget.yaml` into a normalized dict.

    Returns {"simulation": {...}, "compute": {...}, "session": {...}} with missing
    sections as empty dicts. A missing file is a valid 'no declared budget' (returns
    empty sections), NOT an error — many cases have no budget constraint.

    compute.max_wall_seconds is a back-compat ALIAS for compute.max_training_seconds
    (renamed 2026-08-05: "wall" was ambiguous with the agent's own session time);
    the loader canonicalizes so downstream code reads max_training_seconds only.
    """
    path = Path(path)
    if not path.exists():
        return {"simulation": {}, "compute": {}, "session": {}}        # legitimately no budget
    # A PRESENT-but-unparseable file is NOT silently ignored (CLAUDE.md: don't guess
    # silently) — a declared budget that fails to load would otherwise be masked,
    # which is exactly how a real run lost its budget when PyYAML was absent.
    text = path.read_text()
    try:
        import yaml  # type: ignore
        raw = yaml.safe_load(text)
    except ImportError:
        try:
            raw = json.loads(text)                       # a .json budget still works
        except Exception:
            print(f"WARNING: {path} exists but PyYAML is not installed and it is not "
                  "JSON — proceeding with NO declared budget. Run `uv pip install "
                  "pyyaml` so the budget is honored.", file=sys.stderr)
            return {"simulation": {}, "compute": {}, "session": {}}
    except Exception as e:
        print(f"WARNING: {path} exists but could not be parsed ({e}) — proceeding with "
              "NO declared budget. Fix the file so the budget is honored.", file=sys.stderr)
        return {"simulation": {}, "compute": {}, "session": {}}
    # accept either a top-level `budget:` block or the fields at the root
    b = raw.get("budget", raw) if isinstance(raw, dict) else {}
    sim = dict(b.get("simulation", {}) or {})
    comp = dict(b.get("compute", {}) or {})
    ses = dict(b.get("session", {}) or {})
    if "max_wall_seconds" in comp and "max_training_seconds" not in comp:
        comp["max_training_seconds"] = comp["max_wall_seconds"]
    return {"simulation": sim, "compute": comp, "session": ses}


# ---------------------------------------------------------------------------
# Session budget — the agent's OWN turn (third currency, 2026-08-05 design)
#
# The harness resolves the effective session limit and EMITS it as
# <workspace>/run_context.json. Preflight reads that file, never budget.yaml's
# session declaration: the emitted value IS the enforced value, so drift between
# declaration and enforcement is structurally impossible. A missing file means
# "no session budget known" (skills may be vendored with no harness present) —
# fall back to the checkpoint-first doctrine alone.
# ---------------------------------------------------------------------------

def read_run_context(start_dir=None):
    """Find and parse run_context.json by walking up from start_dir (default: cwd).

    The harness writes it at the workspace root, one or more levels above the
    surrogate dir preflight runs in. Returns the parsed dict, or None when the
    file is absent or unreadable — never raises.
    """
    d = Path(start_dir or Path.cwd()).resolve()
    for p in _walk_roots(d):          # guarded; never leaves the capsule (note 198 R1)
        f = p / "run_context.json"
        if _safe_exists(f):
            try:
                ctx = json.loads(f.read_text())
            except Exception:
                return None
            return ctx if isinstance(ctx, dict) else None
    return None


def session_remaining_seconds(run_context, now=None):
    """Seconds until run_context's deadline_utc (negative = passed), or None."""
    if not isinstance(run_context, dict):
        return None
    dl = run_context.get("deadline_utc")
    if not dl:
        return None
    try:
        from datetime import datetime, timezone
        deadline = datetime.fromisoformat(str(dl).replace("Z", "+00:00"))
        now = now or datetime.now(timezone.utc)
        return (deadline - now).total_seconds()
    except Exception:
        return None


def _session_check(plan, budget, remaining):
    """Annotate a plan with the session axis; may set the session_tight verdict.

    required = estimated collection time (affordable_n x cost/call, when both are
    known) + the declared training cap (compute.max_training_seconds, when declared).
    Coarse on purpose: it answers "can the planned work possibly finish before the
    enforced deadline", the judgment agents measurably failed at.
    """
    cost = plan["cost"]["per_call_seconds"]
    n = plan["data_budget"]["affordable_n"]
    collect_s = float(n) * float(cost) if (n is not None and cost is not None) else None
    train_s = _num(budget.get("compute", {}), "max_training_seconds")
    parts = [p for p in (collect_s, train_s) if p is not None]
    required = sum(parts) if parts else None
    plan["session"] = {"deadline_utc": None, "remaining_seconds": remaining,
                       "required_estimate_seconds": required}
    if remaining is None:
        return plan
    if remaining <= 0:
        if plan["feasibility"] != "infeasible":
            plan["feasibility"] = "session_tight"
        plan["ok"] = False
        plan["warnings"].insert(0, make_finding(
            "session_tight", "critical",
            f"the session deadline has already passed ({-remaining:.0f}s ago). There is "
            "no time left in this agent session for new collection or training.",
            "Do NOT start new work. Checkpoint whatever exists into a gradeable "
            "model.py + weights NOW — the harness grades what is on disk when the "
            "session ends.",
            confidence=0.95, hard_gate=True,
            next_action="STOP planning; write/verify the deliverable immediately"))
        plan["next_actions"].insert(0, "STOP: session deadline passed — checkpoint the deliverable now")
    elif required is not None and required > remaining and plan["feasibility"] != "infeasible":
        plan["feasibility"] = "session_tight"
        plan["warnings"].insert(0, make_finding(
            "session_tight", "high",
            f"the planned work needs ~{required:.0f}s (collection"
            f"{'' if train_s is None else ' + declared training cap'}), but only "
            f"~{remaining:.0f}s remain before the enforced session deadline.",
            "Shrink the plan to fit the session (fewer samples, shorter training), or "
            "checkpoint a gradeable baseline model FIRST and only then spend the "
            "remainder on a better one. Never start a training you cannot see finish.",
            confidence=0.7,
            next_action="re-plan to fit the remaining session, or checkpoint a baseline first"))
        plan["next_actions"].insert(0,
            f"fit the plan inside ~{remaining:.0f}s of session, or checkpoint a baseline first")
    plan["decision_trace"].append({
        "step": "session_budget",
        "detail": f"remaining {remaining:.0f}s vs required ~{'unknown' if required is None else format(required, '.0f')}s",
        "result": plan["feasibility"]})
    return plan


def _num(d, key):
    """Coerce a present numeric field to float, else None."""
    v = d.get(key)
    if v is None:
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Cost resolution — declared override > measured (ledger/data) > unknown
#
# Priority agreed 2026-06-26: a hand-declared cost OVERRIDES the measured value;
# absent a declaration, use timing from already-collected data; absent both, the
# cost is UNKNOWN and the planner recommends the opt-in one-call measurement
# rather than guessing (or silently running the simulator itself).
# ---------------------------------------------------------------------------

def cost_from_collected_data(data_dir):
    """Per-call wall seconds from already-collected data, or None.

    Reads the per-split `meta.json` (Dataset.save writes wall_time + n_samples) under
    `data_dir` and returns total wall_time / total samples. This is the 'ledger'
    path: a measured cost from sims that already ran. Returns None if no timed data
    is found (e.g. nothing collected yet, or wall_time recorded as 0).
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return None
    total_wall = 0.0
    total_n = 0
    for meta in data_dir.rglob("meta.json"):
        try:
            m = json.loads(meta.read_text())
        except Exception:
            continue
        n = int(m.get("n_samples", 0) or 0)
        wall = float(m.get("wall_time", 0.0) or 0.0)
        if n > 0 and wall > 0:
            total_n += n
            total_wall += wall
    if total_n == 0 or total_wall <= 0:
        return None
    return total_wall / total_n


def resolve_cost(budget, *, problem_estimate=None, collected_cost=None):
    """Resolve per-call simulator cost in seconds and record its provenance.

    Parameters
    ----------
    budget : dict           normalized budget (read_budget output)
    problem_estimate : float|None
        A hand-declared estimate from the case (budget.simulation.cost_per_call_seconds
        takes precedence; this is the problem_def `cost_per_sample` fallback).
    collected_cost : float|None
        Measured per-call cost from already-collected data (cost_from_collected_data).

    Returns
    -------
    (cost_per_call | None, source, confidence)
        source ∈ {"declared", "problem_estimate", "measured", "unknown"}.
    """
    declared = _num(budget.get("simulation", {}), "cost_per_call_seconds")
    if declared is not None:
        return declared, "declared", 0.9          # hand-declared override wins
    if collected_cost is not None and collected_cost > 0:
        return float(collected_cost), "measured", 0.95  # real timing from the ledger
    if problem_estimate is not None and problem_estimate > 0:
        return float(problem_estimate), "problem_estimate", 0.4  # weak guess
    return None, "unknown", 0.0


# ---------------------------------------------------------------------------
# Feasibility core — pure
# ---------------------------------------------------------------------------

def _affordable_n(sim, cost_per_call):
    """How many simulator calls the simulation budget affords (None = unbounded).

    The tighter of a call cap and a wall-time cap binds. Returns (n, trace_rows).
    """
    rows = []
    bounds = []
    max_calls = _num(sim, "max_calls")
    max_seconds = _num(sim, "max_seconds")
    if max_calls is not None:
        bounds.append(int(max_calls))
        rows.append(("sim.max_calls", f"{int(max_calls)} calls"))
    if max_seconds is not None:
        if cost_per_call is not None and cost_per_call > 0:
            n_time = int(math.floor(max_seconds / cost_per_call))
            bounds.append(n_time)
            rows.append(("sim.max_seconds",
                         f"{max_seconds:g}s / {cost_per_call:g}s per call = {n_time} calls"))
        else:
            rows.append(("sim.max_seconds",
                         f"{max_seconds:g}s budget but no cost estimate — cannot convert to a call count"))
    n = min(bounds) if bounds else None
    return n, rows


def assess_feasibility(budget, *, cost_per_call, cost_source, data_floor,
                       recommended_n, method_name="(method TBD)",
                       splits_min=DEFAULT_SPLITS_MIN, alternative_method=None):
    """Decide whether a case is buildable under its budget. Pure.

    `data_floor` / `recommended_n` describe the (slice-3) recommended method:
    the minimum samples for it to engage, and a comfortable target. Here they are
    injected so the core is testable independently of the method router.

    Returns a plan envelope (see module docstring).
    """
    sim = budget.get("simulation", {})
    trace = []
    warnings = []
    next_actions = []

    has_sim_budget = bool(_num(sim, "max_calls") is not None
                          or _num(sim, "max_seconds") is not None)

    affordable_n, aff_rows = _affordable_n(sim, cost_per_call)
    for k, detail in aff_rows:
        trace.append({"step": k, "detail": detail})

    verdict = "feasible"
    n_train_target = None

    # --- rule: infeasible single call (stop BEFORE running) ----------------
    max_seconds = _num(sim, "max_seconds")
    if (max_seconds is not None and cost_per_call is not None
            and cost_per_call > max_seconds):
        verdict = "infeasible"
        warnings.append(make_finding(
            "infeasible_single_call", "critical",
            f"one simulator call costs ~{cost_per_call:g}s, which exceeds the entire "
            f"simulation budget of {max_seconds:g}s. Even a single sample cannot be "
            "collected within budget.",
            "This task is not achievable as posed. Raise the simulation budget to at "
            "least a few calls, use a cheaper/lower-fidelity simulator, or supply "
            "pre-existing data so no new simulation is needed.",
            confidence=0.95, hard_gate=True,
            next_action="raise the sim budget or supply pre-existing data — do NOT start collection",
        ))
        next_actions.append("STOP: do not run the simulator; the budget cannot afford one call")
        trace.append({"step": "single_call_check",
                      "detail": f"cost/call {cost_per_call:g}s > budget {max_seconds:g}s",
                      "result": "infeasible"})
        return _envelope(verdict, method_name, cost_per_call, cost_source,
                         affordable_n, n_train_target, data_floor, recommended_n,
                         warnings, trace, next_actions)

    # --- cost unknown: can't judge a time budget without it ----------------
    if cost_source == "unknown" and max_seconds is not None and _num(sim, "max_calls") is None:
        verdict = "unknown_cost"
        warnings.append(make_finding(
            "unknown_cost", "high",
            "the simulation budget is a wall-time limit but the per-call cost is "
            "unknown, so feasibility cannot be judged yet.",
            "Declare `simulation.cost_per_call_seconds` in budget.yaml if you have an "
            "estimate, or run the opt-in one-call measurement to learn it. Until then "
            "the time budget cannot be converted to a sample count.",
            confidence=0.8, needs_measurement=True,
            next_action="measure cost with one simulator call (preflight --measure) or declare it",
        ))
        next_actions.append("measure per-call cost (1 sim) or declare cost_per_call_seconds, then re-plan")
        trace.append({"step": "cost_resolution", "detail": "no cost estimate available",
                      "result": "unknown_cost"})
        return _envelope(verdict, method_name, cost_per_call, cost_source,
                         affordable_n, n_train_target, data_floor, recommended_n,
                         warnings, trace, next_actions)

    # --- sample-budget feasibility ladder ----------------------------------
    if affordable_n is None:
        # No simulation budget declared — sim side is unbounded.
        trace.append({"step": "sim_budget", "detail": "no simulation budget declared",
                      "result": "unbounded"})
        n_train_target = int(recommended_n) if recommended_n else None
        verdict = "feasible"
    else:
        trace.append({"step": "affordable_samples",
                      "detail": f"budget affords ~{affordable_n} simulator calls",
                      "result": str(affordable_n)})
        if affordable_n < splits_min:
            verdict = "infeasible"
            warnings.append(make_finding(
                "below_split_minimum", "critical",
                f"the budget affords only {affordable_n} samples, below the {splits_min} "
                "needed to form a train/val/test split at all.",
                "Raise the simulation budget, or supply pre-existing data. A surrogate "
                "cannot be evaluated without a held-out split.",
                confidence=0.9, hard_gate=True,
                next_action="raise the sim budget to at least the split minimum, or supply data",
            ))
            next_actions.append("raise the sim budget — too few samples to even split")
        elif data_floor is not None and affordable_n < data_floor:
            verdict = "tight"
            if alternative_method:
                opts = ("Options, in order: (1) raise the budget to >= the data floor; "
                        "(2) accept a low-fidelity surrogate and say so up front; "
                        f"(3) switch to the more data-efficient {alternative_method}.")
            else:
                opts = (f"{method_name} is already the data-efficient choice, so there is "
                        "no cheaper method to fall back to: either (1) raise the budget to "
                        ">= the data floor, or (2) accept a low-fidelity surrogate and say "
                        "so up front.")
            warnings.append(make_finding(
                "tight_low_fidelity", "high",
                f"the budget affords ~{affordable_n} samples, below the ~{int(data_floor)} "
                f"that {method_name} needs to reach the threshold. Expect a low-fidelity "
                "result that likely misses the target.",
                opts, confidence=0.75, needs_measurement=True,
                next_action="confirm low-fidelity is acceptable, or raise budget / switch method",
            ))
            next_actions.append(f"WARN the user: ~{affordable_n} samples < {int(data_floor)} floor — low fidelity likely")
            n_train_target = _train_target(affordable_n)
        elif recommended_n is not None and affordable_n < recommended_n:
            verdict = "modest"
            warnings.append(make_finding(
                "modest_budget", "low",
                f"the budget affords ~{affordable_n} samples — above {method_name}'s floor "
                f"but below the comfortable ~{int(recommended_n)}. Workable, with less "
                "headroom for refinement.",
                "Proceed, but expect to spend most of the budget; leave room for one "
                "refinement `grow` if the first fit is short of the threshold.",
                confidence=0.6,
                next_action="proceed; plan to use most of the budget",
            ))
            n_train_target = _train_target(affordable_n)
        else:
            verdict = "feasible"
            n_train_target = _train_target(min(affordable_n,
                                               int(recommended_n) if recommended_n else affordable_n))

    if cost_source == "problem_estimate":
        warnings.append(make_finding(
            "cost_is_an_estimate", "low",
            "feasibility used a declared problem estimate for the per-call cost, not a "
            "measured value; the affordable-sample count could be off.",
            "Confirm with the opt-in one-call measurement before committing a large budget.",
            confidence=0.5, needs_measurement=True,
            next_action="measure per-call cost once to confirm the estimate",
        ))

    return _envelope(verdict, method_name, cost_per_call, cost_source,
                     affordable_n, n_train_target, data_floor, recommended_n,
                     warnings, trace, next_actions)


def _train_target(affordable_total):
    """Reserve ~30% for val+test (run.py's 70/20/10), the rest is the train target."""
    return max(8, int(math.floor(affordable_total * 0.7)))


def _envelope(verdict, method_name, cost_per_call, cost_source, affordable_n,
              n_train_target, data_floor, recommended_n, warnings, trace, next_actions):
    sev_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
    warnings = sorted(warnings, key=lambda f: -sev_rank.get(f["severity"], 0))
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": verdict != "infeasible",
        "feasibility": verdict,
        "method": method_name,
        "cost": {"per_call_seconds": cost_per_call, "source": cost_source},
        "data_budget": {
            "affordable_n": affordable_n,
            "n_train_target": n_train_target,
            "data_floor": int(data_floor) if data_floor is not None else None,
            "recommended_n": int(recommended_n) if recommended_n is not None else None,
        },
        "warnings": warnings,
        "decision_trace": trace,
        "next_actions": next_actions,
    }


# ---------------------------------------------------------------------------
# Opt-in cost measurement (the ONLY side-effecting helper; never auto-run)
# ---------------------------------------------------------------------------

def measure_cost_via_one_call(simulator, x_row):
    """Run the simulator on ONE input row and return measured seconds/call.

    This is the explicit, opt-in "run one sample then judge feasibility" path. It
    is NEVER called by `assess_feasibility` — the agent invokes it knowingly when no
    declared cost and no prior data exist, accepting the risk that a single call may
    be expensive. Records nothing; the caller decides what to persist.
    """
    import time
    import numpy as np
    x = np.asarray(x_row, dtype=float).reshape(1, -1)
    t0 = time.perf_counter()
    simulator(x)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Method router + per-method floor / compute table (slice 3)
#
# Makes SKILL.md 6c/6d PROSE executable. `data_floor` = min samples for the method
# to engage / reach a threshold; `recommended_n` = a comfortable target.
# `compute_class` is COARSE (agreed 2026-06-26): cheap_local | moderate |
# gpu_cluster — the planner flags an obvious budget mismatch and refines the real
# cost from the first training run. Budget never AUTO-switches the method; the
# planner advises and names the cheaper `alternative` (the tight-budget option).
# ---------------------------------------------------------------------------

def _gp_floor(d):
    return max(10 * int(d), 50)


def _gp_recommended(d):
    return max(30 * int(d), 150)


METHODS = {
    "gp_ard": {"label": "GP-ARD", "skill_path": "regression",
               "compute_class": "cheap_local", "alternative": None,
               "floor": _gp_floor, "recommended": _gp_recommended},
    "mlp": {"label": "MLP", "skill_path": "regression",
            "compute_class": "moderate", "alternative": "gp_ard",
            "floor": 200, "recommended": 1000},
    "pca_gp": {"label": "PCA+GP", "skill_path": "dimensionality-reduction + regression",
               "compute_class": "moderate", "alternative": None,
               "floor": 150, "recommended": 600},
    "fno": {"label": "neural-operator (FNO)", "skill_path": "neural-operator",
            "compute_class": "gpu_cluster", "alternative": "pca_gp",
            "floor": 500, "recommended": 2000},
    # field/image INPUT, scalar output: encode the input (PCA scores), then regress.
    "inpca_gp": {"label": "input PCA + GP", "skill_path": "encode_inputs.py + regression",
                 "compute_class": "moderate", "alternative": None,
                 "floor": 150, "recommended": 600},
}

INPUT_KINDS = ("scalar", "field")

_COMPUTE_RANK = {"cheap_local": 0, "moderate": 1, "gpu_cluster": 2}


def _normalize_output_type(output_type):
    """Collapse OutputVar types / aliases to scalar | curve | field."""
    t = (output_type or "scalar").lower()
    if t in ("grid_field", "field", "spatial_field", "spatiotemporal"):
        return "field"
    if t in ("curve", "sequence", "timeseries", "time_series"):
        return "curve"
    return "scalar"


def select_method(input_dim, output_type, input_kind="scalar"):
    """Pick the STARTING method from input dim + output type (SKILL.md 6c).

    input_kind="field" (the input is an array: initial condition, coefficient field,
    image, first frames) routes on its own: PCA+GP over scalar inputs does not apply.
    Field in, field/curve out -> neural operator directly. Field in, scalar out ->
    encode the input to PCA scores, then regress.

    Returns (method_key, method_spec, trace_rows, escalation_note). For a field the
    data-efficient PCA+GP is the start; FNO is a budget-gated ESCALATION note (6c:
    start cheap, escalate to neural-operator only once PCA+GP plateaus above the
    threshold with >= ~500 trajectories), not the preflight default.
    """
    d = int(input_dim)
    ot = _normalize_output_type(output_type)
    if input_kind not in INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {INPUT_KINDS}, got {input_kind!r}")
    escalation = None

    if input_kind == "field":
        rows = [{"step": "inputs", "detail": f"input_kind=field, output_type={ot}"}]
        if ot == "scalar":
            key = "inpca_gp"
            rows.append({"step": "route",
                         "detail": "field/image input, scalar output -> encode the input "
                                   "(PCA scores), then GP/MLP on the scores"})
            escalation = ("If the regressor on the input scores plateaus above the threshold, "
                          "the scores are losing what matters: raise the retained variance, or "
                          "train a small convolutional network on the raw input (no skill "
                          "ships one; write it in JAX).")
        else:
            key = "fno"
            rows.append({"step": "route",
                         "detail": "field input, field output -> neural operator (FNO); "
                                   "PCA+GP over scalar inputs does not apply"})
        return key, METHODS[key], rows, escalation

    rows = [{"step": "inputs", "detail": f"input_dim={d}, output_type={ot}"}]

    if ot == "scalar":
        key = "gp_ard" if d <= 20 else "mlp"
        rows.append({"step": "route",
                     "detail": f"scalar output, d{'<=' if d <= 20 else '>'}20 -> {METHODS[key]['label']}"})
    elif ot == "curve":
        key = "pca_gp"
        rows.append({"step": "route", "detail": "curve output -> reduce (PCA) then GP"})
    else:  # field
        key = "pca_gp"
        rows.append({"step": "route",
                     "detail": "grid/field output -> start with data-efficient PCA+GP"})
        escalation = ("If PCA+GP plateaus above the threshold AND the budget affords "
                      f">= {METHODS['fno']['floor']} trajectories, escalate to "
                      f"{METHODS['fno']['label']} (SKILL.md 6c).")
    return key, METHODS[key], rows, escalation


def _resolve_floor(method_spec, input_dim):
    f = method_spec["floor"]
    r = method_spec["recommended"]
    floor = f(input_dim) if callable(f) else f
    rec = r(input_dim) if callable(r) else r
    return int(floor), int(rec)


def _compute_check(method_spec, budget):
    """Coarse compute-budget mismatch check. Returns a finding or None.

    Only flags an OBVIOUS mismatch (a GPU/cluster-class method against a local-only
    or absent compute budget). The real training cost is refined from the first run.
    """
    comp = budget.get("compute", {})
    if method_spec["compute_class"] != "gpu_cluster":
        return None
    where = str(comp.get("where", "") or "").lower()
    has_gpu = _num(comp, "max_gpu_hours") is not None
    if where == "local" or (not has_gpu and where != "cluster"):
        return make_finding(
            "compute_mismatch", "high",
            f"{method_spec['label']} needs GPU/cluster compute, but the compute budget "
            f"is {'local-only' if where == 'local' else 'unspecified / has no GPU allocation'}.",
            "Run training on the cluster (cluster-slurm skill) with a GPU allocation, or "
            "choose a CPU-friendly method (e.g. PCA+GP). FNO training on a CPU dev box is "
            "not viable at scale.",
            confidence=0.7,
            next_action="allocate GPU/cluster compute, or pick a CPU-friendly method",
        )
    return None


DATA_SIZE_WARN_GB = 20.0


def plan_case(*, input_dim, output_type, budget, problem_estimate=None,
              collected_cost=None, splits_min=DEFAULT_SPLITS_MIN, run_context=None,
              now=None, input_kind="scalar", sample_bytes=None):
    """Full preflight plan from a case's shape + budget. Pure.

    Routes to a starting method, resolves the simulator cost, runs the feasibility
    core with that method's floor, and adds the coarse compute check + the field
    escalation note. Side-effect-free.
    """
    method_key, spec, route_rows, escalation = select_method(input_dim, output_type, input_kind)
    floor, rec = _resolve_floor(spec, input_dim)
    cost, source, _conf = resolve_cost(budget, problem_estimate=problem_estimate,
                                       collected_cost=collected_cost)
    alt = METHODS[spec["alternative"]]["label"] if spec.get("alternative") else None

    plan = assess_feasibility(
        budget, cost_per_call=cost, cost_source=source, data_floor=floor,
        recommended_n=rec, method_name=spec["label"], splits_min=splits_min,
        alternative_method=alt)

    # prepend routing trace; enrich the envelope with method metadata
    plan["decision_trace"] = route_rows + plan["decision_trace"]
    plan["method"] = spec["label"]
    plan["method_key"] = method_key
    plan["skill_path"] = spec["skill_path"]
    plan["compute_class"] = spec["compute_class"]
    if input_kind != "scalar":
        plan["input_kind"] = input_kind
        target = (plan.get("data_budget") or {}).get("n_train_target")
        if sample_bytes and target:
            gb = sample_bytes * target / 0.7 / 1e9          # train is about 70 % of what is collected
            plan["data_size"] = {"bytes_per_sample": int(sample_bytes), "gb_at_train_target": round(gb, 2)}
            plan["decision_trace"].append({"step": "data_size", "detail":
                f"{sample_bytes / 1e6:.3g} MB per sample (float64, X and Y) -> about {gb:.3g} GB for all splits at the train target"})
            if gb > DATA_SIZE_WARN_GB:
                plan.setdefault("notes", []).append(
                    f"The train target of {target} samples is about {gb:.0f} GB on disk and in memory. The target is "
                    "the method's usual appetite, not a requirement: collect what fits (generate on the cluster, "
                    "coarsen the grid in the wrapper, or stop earlier) and let the validation error decide.")
    if escalation:
        plan.setdefault("notes", []).append(escalation)

    cm = _compute_check(spec, budget)
    if cm is not None and input_kind != "scalar":
        cm = dict(cm, suggested_fix="Run training on the cluster (cluster-slurm skill) with a GPU allocation. "
                  "For a field input there is no CPU-friendly method to fall back on; a small model at a "
                  "coarse grid is only good for a smoke run.", next_action="allocate GPU/cluster compute")
    if cm is not None:
        plan["warnings"] = sorted(
            plan["warnings"] + [cm],
            key=lambda f: -{"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}
            .get(f["severity"], 0))
        plan["next_actions"].append(cm["next_action"])

    remaining = session_remaining_seconds(run_context, now=now)
    plan = _session_check(plan, budget, remaining)
    if run_context and plan["session"] is not None:
        plan["session"]["deadline_utc"] = run_context.get("deadline_utc")
    return plan


# ---------------------------------------------------------------------------
# Reading a case ProblemSpec (thin, importy wrapper around the pure core)
# ---------------------------------------------------------------------------

def _richest_output_type(problem):
    """field > curve > scalar across a problem's OutputVars."""
    rank = {"scalar": 0, "curve": 1, "field": 2}
    best = "scalar"
    for o in getattr(problem, "outputs", []) or []:
        t = _normalize_output_type(getattr(o, "type", "scalar"))
        if rank[t] > rank[best]:
            best = t
    return best


def plan_from_problem(problem, budget_path=None, data_dir=None, run_context=None):
    """Convenience: build a plan from a loaded ProblemSpec + a budget.yaml path."""
    budget = read_budget(budget_path) if budget_path else {"simulation": {}, "compute": {}, "session": {}}
    problem_estimate = getattr(problem, "cost_per_sample", None)
    # treat the run.py default of 1.0 as 'unset' to avoid a misleading estimate
    if problem_estimate == 1.0:
        problem_estimate = None
    collected_cost = cost_from_collected_data(data_dir) if data_dir else None
    return plan_case(input_dim=problem.input_dim,
                     output_type=_richest_output_type(problem),
                     budget=budget, problem_estimate=problem_estimate,
                     collected_cost=collected_cost, run_context=run_context,
                     input_kind=problem_input_kind(problem), sample_bytes=_sample_bytes(problem))


def _sample_bytes(problem):
    """Bytes of one collected sample (X and every output, float64); None when shapes are unknown."""
    try:
        import math
        xs = getattr(problem, "x_shape", None) or (int(problem.input_dim),)
        n = math.prod(int(k) for k in xs)
        for o in getattr(problem, "outputs", []) or []:
            n += math.prod(int(k) for k in (getattr(o, "shape", ()) or ()))
        return 8 * n
    except Exception:
        return None


def problem_input_kind(problem):
    """'scalar' or 'field' for a ProblemSpec; raises when the inputs cannot be planned.

    A problem with no scalar_continuous inputs and nothing that says what the input
    is used to be planned as input_dim=0. It is refused instead.
    """
    inputs = list(getattr(problem, "inputs", []) or [])
    if not inputs:
        if int(getattr(problem, "input_dim", 0) or 0) > 0:
            return "scalar"          # a bare object that only states input_dim
        raise ValueError("the problem declares no inputs")
    if all(getattr(v, "type", "") == "scalar_continuous" and not getattr(v, "shape", ()) for v in inputs):
        return "scalar"
    discrete = [v.name for v in inputs if getattr(v, "type", "") == "scalar_discrete"]
    if discrete:
        raise ValueError(f"inputs {discrete} are scalar_discrete: preflight cannot plan them. One-hot or "
                         "embed them into the input array and declare a single field input with its shape.")
    if getattr(problem, "x_shape", None) is None:
        raise ValueError("a field/functional input needs a shape: give InputVar(shape=...) or "
                         "ProblemSpec(input_shape=...) so the plan knows what the model is given.")
    return "field"


# ---------------------------------------------------------------------------
# Rendering + CLI
# ---------------------------------------------------------------------------

_SEV_TAG = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM",
            "low": "LOW", "info": "INFO"}


def render_plan(plan):
    lines = [f"PREFLIGHT PLAN — feasibility: {plan['feasibility'].upper()}"
             f"  (method: {plan.get('method')})"]
    c = plan["cost"]
    lines.append(f"  cost/call: {c['per_call_seconds']} s (source: {c['source']})")
    db = plan["data_budget"]
    lines.append(f"  data: affordable~{db['affordable_n']}  floor={db['data_floor']}  "
                 f"recommended={db['recommended_n']}  train_target={db['n_train_target']}")
    s = plan.get("session") or {}
    if s.get("remaining_seconds") is not None:
        lines.append(f"  session: ~{s['remaining_seconds']:.0f}s remaining"
                     f" (deadline {s.get('deadline_utc')}), required ~"
                     f"{'unknown' if s.get('required_estimate_seconds') is None else format(s['required_estimate_seconds'], '.0f')}s")
    for r in plan["decision_trace"]:
        res = f" -> {r['result']}" if r.get("result") else ""
        lines.append(f"    · {r['step']}: {r['detail']}{res}")
    for w in plan["warnings"]:
        lines.append(f"  [{_SEV_TAG.get(w['severity'], w['severity'])}] {w['rule_id']}: {w['message']}")
        lines.append(f"        fix: {w['suggested_fix']}")
    for n in plan.get("notes", []):
        lines.append(f"  note: {n}")
    for a in plan["next_actions"]:
        lines.append(f"  next: {a}")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    import importlib
    import sys as _sys

    ap = argparse.ArgumentParser(description="Budget-aware preflight planner.")
    ap.add_argument("--problem", required=True,
                    help="Problem module name (e.g. problem_def), importable from cwd.")
    ap.add_argument("--budget", default="budget.yaml", help="Path to the case budget.yaml.")
    ap.add_argument("--data", default=None,
                    help="Collected-data dir (e.g. surrogate_data) to measure cost from.")
    ap.add_argument("--out", default=None, help="Where to write the plan JSON.")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--run-context", default=None,
                    help="Path to the harness's run_context.json. Default: auto-discover "
                         "by walking up from cwd; absence is fine (no session budget known).")
    args = ap.parse_args(argv)

    _sys.path.insert(0, ".")
    problem = importlib.import_module(args.problem).problem
    if args.run_context:
        try:
            run_context = json.loads(Path(args.run_context).read_text())
        except Exception:
            run_context = None
    else:
        run_context = read_run_context()
    try:
        plan = plan_from_problem(problem, budget_path=args.budget, data_dir=args.data,
                                 run_context=run_context)
    except ValueError as e:
        print(f"PREFLIGHT REFUSED: {e}")
        return 2

    if not args.quiet:
        print(render_plan(plan))
    if args.out:
        Path(args.out).write_text(json.dumps(plan, indent=2))
    # exit 2 when infeasible, so a caller can branch on it (like the doctor's gate)
    return 2 if not plan["ok"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
