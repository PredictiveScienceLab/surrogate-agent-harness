"""Two-currency budget spend ledger + re-plan against the REMAINING budget (B1b).

B1 wired the budget plan INTO one collect node, so a single attempt honors its
sample cap. But replanning is a *sequence* of DAG attempts (parent_dag chain), each
spending — and `preflight.assess_feasibility` is called with the FULL declared budget
every time, blind to what attempts 1..k already burned. So today the orchestrator does
not anticipate running out across replans; it just hits the wall. This module closes
that gap: accumulate spend across attempts, then re-plan against `total − spent`.

Two currencies, DIFFERENT re-spend semantics (the crux):

  * simulator calls / seconds — spent ONCE at collect and REUSABLE across attempts
    (sunk, front-loaded). A replan that reuses the dataset adds ZERO new sim calls.
    So the sim spend is the cumulative count of NEW calls ever collected — exact and
    always measurable from the collect node / simulation ledger.

  * compute (training wall-seconds / GPU-hours) — RE-SPENT every attempt; training a
    new model never gives the old compute back. So compute spend is the SUM over
    attempts. Compute cost is coarse today (the METHODS `compute_class`), so the compute
    axis is enforced softly: recorded when a node reports it, and the remaining-compute
    guard fires only on a declared compute budget that is exhausted.

The highest-stakes replan is dr+gp → FNO: it usually REUSES the data (0 new sim calls)
but escalates the compute class (moderate → gpu_cluster). So "running out on replan" is
mostly a COMPUTE question — which is exactly why the two currencies must be tracked
apart, and why `remaining_budget` reduces the sim and compute caps independently.

Design: `remaining_budget(budget, spent)` returns a NEW budget dict with each cap
reduced, so re-planning is just `plan_case(budget=remaining_budget(...))` — the entire
feasibility ladder (feasible/tight/infeasible, infeasible_single_call, the compute
mismatch) is reused unchanged against what's LEFT.

Spend is recorded on the DAG nodes by the agent as it runs them (the DAG is agent-side):
  * collect node metrics:  {"sim_calls": <new calls>, "sim_seconds": <optional>}
  * regress/operator/combine metrics: {"compute_seconds": <t>, "gpu_hours": <optional>}
`spend_from_dag` reads those (with a couple of tolerant fallbacks).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parent))
import _locate as _loc  # noqa: E402

# Currency keys (all floats, additive, default 0.0).
CURRENCIES = ("sim_calls", "sim_seconds", "compute_seconds", "gpu_hours")

# Which budget caps each currency draws down.
#   currency -> (budget section, cap key)
# compute_seconds draws down max_training_seconds (renamed 2026-08-05 from
# max_wall_seconds — "wall" was ambiguous with the agent's session time);
# remaining_budget canonicalizes the old spelling before this table is applied.
_CAP_OF = {
    "sim_calls": ("simulation", "max_calls"),
    "sim_seconds": ("simulation", "max_seconds"),
    "compute_seconds": ("compute", "max_training_seconds"),
    "gpu_hours": ("compute", "max_gpu_hours"),
}

# Node kinds that spend each currency.
_SIM_NODES = ("collect",)
_COMPUTE_NODES = ("regress", "operator", "combine", "reduce")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def empty_spend():
    return {k: 0.0 for k in CURRENCIES}


def normalize_spend(d):
    """Coerce an arbitrary dict to a full {currency: float} spend record."""
    out = empty_spend()
    for k in CURRENCIES:
        v = _num((d or {}).get(k))
        if v is not None:
            out[k] = v
    return out


def add(*spends):
    """Sum spend records currency-wise."""
    out = empty_spend()
    for s in spends:
        s = normalize_spend(s)
        for k in CURRENCIES:
            out[k] += s[k]
    return out


# ---------------------------------------------------------------------------
# Read spend off a DAG's node metrics
# ---------------------------------------------------------------------------

def _sim_calls_from_metrics(m):
    """New simulator calls a collect node recorded. Tolerant of a few key names."""
    for k in ("sim_calls", "new_sim_calls", "new_simulations", "n_simulations"):
        v = _num(m.get(k))
        if v is not None:
            return v
    # last-resort fallback: a split-size sum if that is all the node recorded
    parts = [_num(m.get(k)) for k in ("n_train", "n_val", "n_test")]
    parts = [p for p in parts if p is not None]
    return float(sum(parts)) if parts else None


def spend_from_dag(dag):
    """Extract THIS DAG attempt's spend from its node metrics.

    sim currencies come from collect nodes; compute currencies from training nodes.
    A node that recorded nothing contributes nothing (it has not run / was reused).
    """
    total = empty_spend()
    for n in dag.nodes:
        m = getattr(n, "metrics", None) or {}
        if n.kind in _SIM_NODES:
            sc = _sim_calls_from_metrics(m)
            if sc is not None:
                total["sim_calls"] += sc
            ss = _num(m.get("sim_seconds"))
            if ss is not None:
                total["sim_seconds"] += ss
        if n.kind in _COMPUTE_NODES:
            cs = _num(m.get("compute_seconds"))
            if cs is not None:
                total["compute_seconds"] += cs
            gh = _num(m.get("gpu_hours"))
            if gh is not None:
                total["gpu_hours"] += gh
    return total


def accumulate_chain(dags):
    """Sum spend across a list of DAG attempts (the parent->child replan chain)."""
    return add(*[spend_from_dag(d) for d in dags])


# ---------------------------------------------------------------------------
# Remaining budget = declared budget - spent
# ---------------------------------------------------------------------------

def remaining_budget(budget, spent):
    """A NEW budget dict with each declared cap reduced by what's been spent.

    Only caps that are actually declared are reduced (an undeclared/unbounded cap
    stays absent — unbounded minus spend is still unbounded). Reduced caps floor at 0.
    Non-cap fields (cost_per_call_seconds, where, ...) are preserved verbatim.
    When compute's max_wall_seconds (pre-rename alias) is present but max_training_seconds
    is not, the value is canonicalized; both keys are then kept mirrored in the output.

    Returns (new_budget, exhausted) where `exhausted` is the list of currency names
    whose declared cap has hit 0 — the axes on which the campaign is out of budget.
    """
    spent = normalize_spend(spent)
    sim = dict(budget.get("simulation", {}) or {})
    comp = dict(budget.get("compute", {}) or {})

    # Canonicalize the alias: if max_wall_seconds is present but max_training_seconds is not,
    # copy it over.
    had_alias = "max_wall_seconds" in comp
    if had_alias and "max_training_seconds" not in comp:
        comp["max_training_seconds"] = comp["max_wall_seconds"]

    sections = {"simulation": sim, "compute": comp}
    exhausted = []
    for cur, (section, cap_key) in _CAP_OF.items():
        cap = _num(sections[section].get(cap_key))
        if cap is None:
            continue                       # undeclared -> unbounded -> leave absent
        left = cap - spent[cur]
        left = left if left > 0 else 0.0
        # keep int caps integral (max_calls), else float
        sections[section][cap_key] = int(left) if cap_key in ("max_calls",) else left
        if left <= 0:
            exhausted.append(cur)

    # Mirror the alias back if it was present.
    if had_alias:
        comp["max_wall_seconds"] = comp["max_training_seconds"]

    new_budget = dict(budget)
    new_budget["simulation"] = sim
    new_budget["compute"] = comp
    return new_budget, exhausted


# ---------------------------------------------------------------------------
# The spend ledger (persisted across attempts)
# ---------------------------------------------------------------------------

def load_ledger(path):
    """Load a spend ledger JSON, or a fresh empty one if absent."""
    p = Path(path)
    if p.exists():
        try:
            d = json.loads(p.read_text())
            d.setdefault("attempts", [])
            d["total"] = normalize_spend(d.get("total"))
            return d
        except Exception:
            pass
    return {"attempts": [], "total": empty_spend()}


def record_attempt(ledger, attempt_id, spend, *, reused_data=False, note=None):
    """Append one attempt's spend and re-sum the running total. In place; returns it."""
    spend = normalize_spend(spend)
    ledger.setdefault("attempts", [])
    ledger["attempts"].append({
        "attempt": attempt_id, "reused_data": bool(reused_data),
        "note": note, **spend,
    })
    ledger["total"] = add(*[a for a in ledger["attempts"]])
    return ledger


def save_ledger(ledger, path):
    Path(path).write_text(json.dumps(ledger, indent=2))


# ---------------------------------------------------------------------------
# Re-plan against the remaining budget (the anticipation step)
# ---------------------------------------------------------------------------

def _load_preflight():
    """Import the preflight core (skills/surrogate-modeling/scripts).

    Sandbox-safe (note 198 R1): the installed copy under CLAUDE_CONFIG_DIR first, then a
    guarded walk-up from this file that never leaves the capsule.
    """
    import sys
    here = Path(__file__).resolve()
    cand = (_loc.find_installed_skill(Path("surrogate-modeling") / "scripts")
            or _loc.find_up(Path("surrogate-modeling") / "scripts", here, probe="preflight.py")
            or _loc.find_up(Path("skills") / "surrogate-modeling" / "scripts", here,
                            probe="preflight.py"))
    if cand is not None and _loc.safe_exists(cand / "preflight.py"):
        sys.path.insert(0, str(cand))
        import preflight  # type: ignore
        return preflight
    raise ImportError("preflight core not found (skills/surrogate-modeling/scripts)")


def replan_against_remaining(budget, spent, *, input_dim, output_type,
                             problem_estimate=None, preflight=None, input_kind="scalar"):
    """Plan the NEXT strategy against `budget - spent` instead of the full budget.

    This is what lets the orchestrator anticipate replan exhaustion: feed the reduced
    budget through the same feasibility ladder, so it returns `tight`/`infeasible`
    when what's LEFT can't afford the next method — BEFORE collecting or training for
    it. Returns the plan envelope, enriched with a `replan` block (spent, remaining
    caps, exhausted axes). Pure apart from importing the preflight core.
    """
    pf = preflight or _load_preflight()
    rem, exhausted = remaining_budget(budget, spent)
    kw = {"input_kind": input_kind} if input_kind != "scalar" else {}
    plan = pf.plan_case(input_dim=input_dim, output_type=output_type, budget=rem,
                        problem_estimate=problem_estimate, **kw)

    # Compute-axis guard: a declared compute budget that is exhausted blocks any
    # method that still needs to train (coarse: the sim ladder can't see compute).
    if ("compute_seconds" in exhausted or "gpu_hours" in exhausted):
        warn = pf.make_finding(
            "compute_exhausted_on_replan", "critical",
            "the compute budget is exhausted by earlier attempts — no budget remains to "
            "TRAIN another model. Each replan re-spends compute (unlike the reusable "
            "simulation data), so an escalation like PCA+GP -> FNO cannot be afforded.",
            "Stop and tell the user: the replanning campaign is out of compute budget. "
            "Raise the compute budget (or GPU allocation) or accept the best model so far.",
            confidence=0.85, hard_gate=True,
            next_action="raise compute budget or stop replanning — do not train again",
        )
        plan["feasibility"] = "infeasible"
        plan["ok"] = False
        plan.setdefault("warnings", []).insert(0, warn)
        plan.setdefault("next_actions", []).insert(0, warn["next_action"])

    plan["replan"] = {
        "replanned_against_remaining": True,
        "spent": normalize_spend(spent),
        "remaining_caps": {
            "max_calls": (rem.get("simulation", {}) or {}).get("max_calls"),
            "max_seconds": (rem.get("simulation", {}) or {}).get("max_seconds"),
            "max_training_seconds": (rem.get("compute", {}) or {}).get("max_training_seconds"),
            "max_wall_seconds": (rem.get("compute", {}) or {}).get("max_wall_seconds"),
            "max_gpu_hours": (rem.get("compute", {}) or {}).get("max_gpu_hours"),
        },
        "exhausted_axes": exhausted,
    }
    return plan
