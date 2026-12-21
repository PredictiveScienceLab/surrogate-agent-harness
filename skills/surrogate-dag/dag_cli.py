"""DAG CLI — the wiring the agent runs to build, check, and advance a plan.

This is how `validate_edges` gets used in practice: after each skill step writes its
artifact, the agent runs `check` to confirm the handoff is well-formed BEFORE moving
to the next node. The DAG lives as a `dag.json` in the case workspace (the ledger).

    # 1. build the starting DAG from the preflight plan
    python dag_cli.py build --plan preflight_plan.json --out dag.json [--fields u,v]

    # 2. after each skill step, validate the handoff (exit 2 on a hard-gate fault)
    python dag_cli.py check --dag dag.json

    # 3. record progress (appends to the DAG ledger)
    python dag_cli.py set-status --dag dag.json --node collect --status done

    # 4. see where things stand + what's runnable next
    python dag_cli.py status --dag dag.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from schema import DAG  # noqa: E402
import build as _build  # noqa: E402
import executor as X  # noqa: E402
import veto as _veto  # noqa: E402
import spend as _spend  # noqa: E402

_SEV = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM", "low": "LOW", "info": "INFO"}


def _load_dag(path):
    return DAG.from_dict(json.loads(Path(path).read_text()))


def _save_dag(dag, path):
    Path(path).write_text(json.dumps(dag.to_dict(), indent=2))


def _cmd_build(args):
    plan = json.loads(Path(args.plan).read_text())
    fields = [f.strip() for f in args.fields.split(",")] if args.fields else None
    try:
        dag = _build.from_preflight(plan, fields=fields, base_dir=args.base_dir,
                                    dag_id=args.id)
    except ValueError as e:
        print(f"cannot build DAG: {e}", file=sys.stderr)
        return 2
    _save_dag(dag, args.out)
    print(f"built DAG '{dag.id}' (strategy: {dag.strategy}) -> {args.out}")
    print(f"  nodes: {' -> '.join(n.id for n in dag.nodes)}")
    banner = _budget_banner(dag)
    if banner:
        print(banner)
    return 0


def _render_findings(findings):
    for f in findings:
        edge = f" [{f['edge']}]" if f.get("edge") else ""
        print(f"  [{_SEV.get(f['severity'], f['severity'])}] {f['rule_id']}{edge}: {f['message']}")


def _cmd_check(args):
    dag = _load_dag(args.dag)
    struct = X.validate_structure(dag)
    if struct:
        print("DAG DEFINITION problems:")
        _render_findings(struct)
        return 2
    report = X.validate_edges(dag, scope="all" if args.final else "produced")
    print(f"edge check: {report['n_checked']}/{report['n_edges']} edges validated "
          f"({'OK' if report['ok'] else 'FAULTS'})")
    for r in report["edge_results"]:
        tag = {"valid": " ok ", "invalid": "FAIL", "pending": " .. "}.get(r["status"], r["status"])
        print(f"  [{tag}] {r['edge']}  ({r['type']})")
    if report["findings"]:
        print("findings:")
        _render_findings(report["findings"])
    if args.save:
        _save_dag(dag, args.dag)   # persist the ledgered edge_validated events
    return 0 if report["ok"] else 2


def _budget_banner(dag):
    """A loud banner when the DAG was built under a non-clean (e.g. tight) budget."""
    pf = dag.node("preflight")
    doc = (pf.doctor if pf else {}) or {}
    feas = doc.get("feasibility")
    if not feas or feas == "feasible":
        return
    lines = [f"  ⚠ BUILT UNDER A {feas.upper()} BUDGET — result quality is at risk:"]
    for w in doc.get("warnings", []):
        lines.append(f"      [{w.get('severity', '?').upper()}] {w.get('rule_id')}: {w.get('message')}")
    return "\n".join(lines)


def _cmd_status(args):
    dag = _load_dag(args.dag)
    print(f"DAG '{dag.id}' (strategy: {dag.strategy})"
          + (f"  re-plan of {dag.parent_dag}" if dag.parent_dag else ""))
    banner = _budget_banner(dag)
    if banner:
        print(banner)
    if dag.replan_reason:
        print(f"  replan_reason: {dag.replan_reason}")
    for nid in X._safe_topo(dag):
        n = dag.node(nid)
        m = f"  {n.metrics}" if n.metrics else ""
        print(f"  [{n.status:8}] {n.id:14} ({n.kind}){m}")
    ready = X.ready_nodes(dag)
    print(f"runnable next: {ready or '(none — done or blocked)'}")
    return 0


def _cmd_veto(args):
    dag = _load_dag(args.dag)
    report = _veto.lower_bound_vetoes(dag, args.threshold, margin=args.margin)
    print(f"lower-bound veto check (threshold {args.threshold}): "
          f"{report['checked']} reduce node(s) inspected -> {report['summary']}")
    for v in report["vetoes"]:
        print(f"  [VETO] {v['rule_id']} ({v.get('field')}): {v['message']}")
        print(f"        fix:  {v['suggested_fix']}")
        print(f"        next: {v['next_action']}")
    if args.save:
        _save_dag(dag, args.dag)
    return 2 if not report["ok"] else 0


def _cmd_set_status(args):
    dag = _load_dag(args.dag)
    dag.set_status(args.node, args.status)
    _save_dag(dag, args.dag)
    print(f"{args.node} -> {args.status}")
    return 0


def _fmt_spend(s):
    return (f"sim_calls={s['sim_calls']:g} sim_seconds={s['sim_seconds']:g} "
            f"compute_seconds={s['compute_seconds']:g} gpu_hours={s['gpu_hours']:g}")


def _cmd_spend(args):
    """Account replan spend (B1b): record an attempt, show totals, or re-plan.

    `record` reads this DAG attempt's spend off its node metrics and adds it to the
    campaign ledger. `replan` plans the NEXT strategy against (declared budget - spent)
    so an out-of-budget escalation is caught BEFORE collecting/training for it.
    """
    ledger = _spend.load_ledger(args.ledger)

    if args.action == "record":
        dag = _load_dag(args.dag)
        sp = _spend.spend_from_dag(dag)
        _spend.record_attempt(ledger, dag.id, sp, reused_data=args.reused_data,
                              note=args.note)
        _spend.save_ledger(ledger, args.ledger)
        print(f"recorded attempt '{dag.id}': {_fmt_spend(sp)}")
        print(f"campaign total: {_fmt_spend(ledger['total'])}")
        return 0

    if args.action == "show":
        print(f"campaign total ({len(ledger['attempts'])} attempt(s)): "
              f"{_fmt_spend(ledger['total'])}")
        for a in ledger["attempts"]:
            reuse = " (reused data)" if a.get("reused_data") else ""
            print(f"  {a['attempt']}{reuse}: {_fmt_spend(_spend.normalize_spend(a))}")
        return 0

    if args.action == "replan":
        budget = _read_budget(args.budget)
        plan = _spend.replan_against_remaining(
            budget, ledger["total"], input_dim=args.input_dim,
            output_type=args.output_type, input_kind=args.input_kind)
        rc = plan["replan"]["remaining_caps"]
        print(f"RE-PLAN against remaining budget (spent: {_fmt_spend(plan['replan']['spent'])})")
        print(f"  remaining caps: {rc}")
        if plan["replan"]["exhausted_axes"]:
            print(f"  EXHAUSTED axes: {', '.join(plan['replan']['exhausted_axes'])}")
        print(f"  verdict: {plan['feasibility'].upper()}  (method: {plan.get('method')})")
        for w in plan.get("warnings", []):
            if w.get("severity") in ("critical", "high"):
                print(f"    [{_SEV.get(w['severity'])}] {w['rule_id']}: {w['message']}")
        if args.out:
            Path(args.out).write_text(json.dumps(plan, indent=2))
        return 2 if plan["feasibility"] == "infeasible" else 0

    return 0


def _read_budget(path):
    """Load a budget.yaml/.json via the preflight loader (handles the no-PyYAML case)."""
    pf = _spend._load_preflight()
    return pf.read_budget(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Surrogate-build DAG: build / check / status.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build the starting DAG from a preflight plan")
    b.add_argument("--plan", required=True)
    b.add_argument("--out", default="dag.json")
    b.add_argument("--fields", default=None, help="comma-separated output field names")
    b.add_argument("--base-dir", default=".")
    b.add_argument("--id", default="dag-1")
    b.set_defaults(fn=_cmd_build)

    c = sub.add_parser("check", help="validate DAG definition + edge data contracts")
    c.add_argument("--dag", default="dag.json")
    c.add_argument("--final", action="store_true",
                   help="treat a missing artifact as a fault (final audit, not in-progress)")
    c.add_argument("--save", action="store_true", help="persist ledgered events back to the DAG")
    c.set_defaults(fn=_cmd_check)

    s = sub.add_parser("status", help="render node statuses + what's runnable next")
    s.add_argument("--dag", default="dag.json")
    s.set_defaults(fn=_cmd_status)

    v = sub.add_parser("veto", help="lower-bound vetoes: abort if a DR basis can't reach the threshold")
    v.add_argument("--dag", default="dag.json")
    v.add_argument("--threshold", type=float, required=True,
                   help="the case nRMSE threshold (from expected.yaml).")
    v.add_argument("--margin", type=float, default=0.0,
                   help="require the recon floor to exceed threshold by this fraction before vetoing.")
    v.add_argument("--save", action="store_true", help="persist the ledgered veto events.")
    v.set_defaults(fn=_cmd_veto)

    ss = sub.add_parser("set-status", help="update a node's status (appends to the ledger)")
    ss.add_argument("--dag", default="dag.json")
    ss.add_argument("--node", required=True)
    ss.add_argument("--status", required=True)
    ss.set_defaults(fn=_cmd_set_status)

    sp = sub.add_parser("spend", help="account replan spend + re-plan against the remaining budget (B1b)")
    sp.add_argument("action", choices=["record", "show", "replan"])
    sp.add_argument("--ledger", default="budget_spend.json",
                    help="campaign spend ledger JSON (accumulates across attempts)")
    sp.add_argument("--dag", default="dag.json", help="for `record`: the attempt DAG to read spend from")
    sp.add_argument("--reused-data", action="store_true",
                    help="for `record`: this attempt reused the collected data (0 new sim calls)")
    sp.add_argument("--note", default=None)
    sp.add_argument("--budget", default=None, help="for `replan`: the case budget.yaml")
    sp.add_argument("--input-dim", type=int, default=None, help="for `replan`: case input dimension")
    sp.add_argument("--output-type", default="scalar", help="for `replan`: scalar|curve|field")
    sp.add_argument("--input-kind", default="scalar", choices=("scalar", "field"),
                    help="for `replan`: `field` when the input is an array (initial condition, "
                         "coefficient field, image); the plan's `input_kind` says which")
    sp.add_argument("--out", default=None, help="for `replan`: write the plan JSON here")
    sp.set_defaults(fn=_cmd_spend)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
