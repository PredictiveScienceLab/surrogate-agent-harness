"""Typed-edge catalog + structural validators for the surrogate-build DAG.

Each EDGE between two skill nodes carries a typed data contract. `validate_edge`
checks the produced artifact against that type's STRUCTURAL invariants *before* the
consumer node runs, so a broken handoff surfaces as a precise edge error instead of
a mysterious downstream crash. This formalizes the conventions the skills already
share (the regression skill's `from_surrogate`, the DR manifest) into checked types.

Doctrine (RFC 2026-06-26):
  * Validation is STRUCTURAL, never performance — it asserts the handoff is
    *well-formed*, never that the pipeline will *pass*. A field surrogate with a
    high reconstruction floor still has a VALID DRManifest edge.
  * A failed edge contract is a CORRECTNESS hard gate (the consumer cannot run on a
    malformed input), so its findings carry hard_gate=True. Everything else stays
    soft / advisory per the gating doctrine.
  * Findings reuse the shared metric-doctor schema (make_finding) so edge errors
    render in the same tooling as doctor / probe findings.

Catalog (producer -> consumer):
  SurrogateData    collect            -> reduce / regress / operator
  DRManifest       reduce             -> regress
  SurrogateModel   regress / operator -> evaluate
  FieldPredictions regress (per-field)-> combine
  BudgetPlan       preflight          -> collect
  Metrics          evaluate           -> (terminal)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _locate as _loc  # noqa: E402


# --- shared finding schema + the passthrough static scan (vendored-friendly) ---
def _load_shared():
    """Return (make_finding, passthrough_probe_module).

    The finding kernel + passthrough probe live in the gate layer (evaluation/),
    present in the dev repo but never inside a capsule. Fall back to the installed
    surrogate-shared doctors' make_finding, then to a local copy. Every probe goes
    through _locate (sandbox-safe: see that module's docstring, note 198 R1).
    """
    here = Path(__file__).resolve()
    ev = _loc.find_up("evaluation", here, probe="findings.py")
    if ev is not None:
        root = str(ev.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            from evaluation.findings import make_finding  # type: ignore
            from evaluation import passthrough_probe  # type: ignore
            return make_finding, passthrough_probe
        except Exception:
            pass
    # Fallback: the skill doctors' make_finding (probe unavailable). Installed copy first.
    cand = (_loc.find_installed_skill(Path("surrogate-shared") / "diagnostics")
            or _loc.find_up(Path("skills") / "surrogate-shared" / "diagnostics", here,
                            probe="metric_doctor.py"))
    if cand is not None and _loc.safe_exists(cand / "metric_doctor.py"):
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        try:
            import metric_doctor  # type: ignore
            return metric_doctor.make_finding, None
        except Exception:
            pass
    # Last-resort local copy of make_finding.
    def _mf(rule_id, severity, message, suggested_fix, *, confidence=0.9,
            needs_measurement=False, next_action=None, hard_gate=False):
        return {"rule_id": rule_id, "severity": severity,
                "confidence": round(float(confidence), 3), "message": message,
                "suggested_fix": suggested_fix, "needs_measurement": bool(needs_measurement),
                "next_action": next_action, "hard_gate": bool(hard_gate)}
    return _mf, None


make_finding, _probe = _load_shared()


def _edge_finding(rule_id, message, fix, *, severity="high", next_action=None):
    """An edge-contract violation — always a (correctness) hard gate."""
    return make_finding(rule_id, severity, message, fix,
                        confidence=0.9, hard_gate=True,
                        next_action=next_action or "fix the producer node's output to satisfy the edge contract")


def _npy_shape(path):
    """Shape of a .npy without loading it fully; None if unreadable."""
    try:
        return tuple(np.load(path, mmap_mode="r").shape)
    except Exception:
        return None


def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Validators — each returns a list of findings; empty == valid.
# `params` (optional) carries cross-checks the orchestrator knows, e.g.
# {"input_dim": 6, "fields": ["u", "v"]}.
# ---------------------------------------------------------------------------

_SPLIT_DIRS = ("data_train", "data_val", "data_test")


def validate_surrogate_data(path, params=None):
    path = Path(path)
    params = params or {}
    out = []
    if not path.is_dir():
        return [_edge_finding("edge_surrogate_data_missing",
                              f"SurrogateData dir not found at {path}.",
                              "The collect node must write a surrogate_data/ directory with "
                              "data_train/ (and ideally data_val/ data_test/).")]
    present = [s for s in _SPLIT_DIRS if (path / s).is_dir()]
    if "data_train" not in present:
        out.append(_edge_finding("edge_surrogate_data_no_train",
                                 f"SurrogateData at {path} has no data_train/ split.",
                                 "collect must produce at least a training split."))
    field_sets = []
    dims = set()
    for s in present:
        sd = path / s
        xp, mp = sd / "X.npy", sd / "meta.json"
        if not xp.exists() or not mp.exists():
            out.append(_edge_finding("edge_surrogate_data_split_incomplete",
                                     f"{s}/ is missing X.npy or meta.json.",
                                     "Each split needs X.npy and meta.json (Dataset.save)."))
            continue
        meta = _load_json(mp) or {}
        xs = _npy_shape(xp)
        if xs is None or len(xs) < 2:
            out.append(_edge_finding("edge_surrogate_data_bad_X",
                                     f"{s}/X.npy is not a 2-D (n, d) array.",
                                     "X must be (n_samples, input_dim), or (n_samples, *input_shape) "
                                     "for field inputs."))
            continue
        if len(xs) > 2:
            # field inputs: X is (n, *input_shape) and meta.json must say so
            n, shp = xs[0], [int(k) for k in xs[1:]]
            dims.add(tuple(shp))
            if meta.get("input_shape") != shp:
                out.append(_edge_finding("edge_surrogate_data_shape_mismatch",
                                         f"{s}/meta.json input_shape={meta.get('input_shape')} != X shape {shp}.",
                                         "For field inputs meta.json must carry input_shape (Dataset.save writes it)."))
            d = None
        else:
            n, d = xs
            dims.add(d)
        if d is not None and meta.get("input_dim") not in (None, d):
            out.append(_edge_finding("edge_surrogate_data_dim_mismatch",
                                     f"{s}/meta.json input_dim={meta.get('input_dim')} != X dim {d}.",
                                     "meta.json must describe the X actually written."))
        if meta.get("n_samples") not in (None, n):
            out.append(_edge_finding("edge_surrogate_data_n_mismatch",
                                     f"{s}/meta.json n_samples={meta.get('n_samples')} != X rows {n}.",
                                     "meta.json n_samples must match X."))
        fields = set((meta.get("outputs") or {}).keys())
        for fname in fields:
            yp = sd / f"Y_{fname}.npy"
            ys = _npy_shape(yp)
            if ys is None:
                out.append(_edge_finding("edge_surrogate_data_missing_field",
                                         f"{s}/Y_{fname}.npy missing though meta lists field '{fname}'.",
                                         "Every field in meta.outputs needs its Y_<field>.npy."))
            elif ys[0] != n:
                out.append(_edge_finding("edge_surrogate_data_field_n_mismatch",
                                         f"{s}/Y_{fname}.npy has {ys[0]} rows, X has {n}.",
                                         "Inputs and outputs must have matching n per split."))
        field_sets.append(frozenset(fields))
    if len(set(field_sets)) > 1:
        out.append(_edge_finding("edge_surrogate_data_inconsistent_fields",
                                 f"splits disagree on the field set: {sorted(map(sorted, set(field_sets)))}.",
                                 "All splits must carry the same output fields."))
    if len(dims) > 1:
        out.append(_edge_finding("edge_surrogate_data_inconsistent_dim",
                                 f"splits disagree on input_dim: {sorted(dims, key=str)}.",
                                 "All splits must share the same input dimension."))
    if params.get("input_dim") is not None and dims and params["input_dim"] not in dims:
        out.append(_edge_finding("edge_surrogate_data_unexpected_dim",
                                 f"expected input_dim {params['input_dim']}, found {sorted(dims, key=str)}.",
                                 "The collect node's input_dim disagrees with the problem definition."))
    if params.get("input_shape") is not None and dims and tuple(params["input_shape"]) not in dims:
        out.append(_edge_finding("edge_surrogate_data_unexpected_shape",
                                 f"expected input_shape {list(params['input_shape'])}, found {sorted(dims, key=str)}.",
                                 "The collected X does not have the per-sample shape the problem declares."))
    return out


def validate_dr_manifest(path, params=None):
    path = Path(path)
    out = []
    mp = path / "dr_manifest.json"
    if not mp.exists():
        return [_edge_finding("edge_dr_manifest_missing",
                              f"dr_manifest.json not found at {path}.",
                              "The reduce node must write dr_manifest.json (dr_manifest.write).")]
    m = _load_json(mp)
    if not isinstance(m, dict) or m.get("kind") != "dr_manifest":
        return [_edge_finding("edge_dr_manifest_bad",
                              f"{mp} is not a dr_manifest (kind != 'dr_manifest').",
                              "Use the DR skill's manifest writer.")]
    rank = m.get("rank")
    if not isinstance(rank, int) or rank <= 0:
        out.append(_edge_finding("edge_dr_manifest_bad_rank",
                                 f"manifest rank={rank!r} is not a positive int.",
                                 "rank is the latent dimension; it must be a positive integer."))
    output_name = m.get("output_name")
    if not output_name:
        out.append(_edge_finding("edge_dr_manifest_no_output_name",
                                 "manifest has no output_name (where latent codes live).",
                                 "output_name names the Y_<output_name>.npy latent files."))
    decoder = m.get("decoder") or {}
    if not decoder.get("kind"):
        out.append(_edge_finding("edge_dr_manifest_no_decoder",
                                 "manifest has no decoder.kind (cannot decode Z back to the field).",
                                 "The manifest must describe how to decode scores to the field space."))
    # latent codes per split must be (n, rank)
    if output_name and isinstance(rank, int) and rank > 0:
        for s in (m.get("splits") or []):
            zp = path / f"data_{s}" / f"Y_{output_name}.npy"
            zs = _npy_shape(zp)
            if zs is None:
                out.append(_edge_finding("edge_dr_manifest_missing_codes",
                                         f"latent codes data_{s}/Y_{output_name}.npy missing.",
                                         "Each declared split needs its reduced scores."))
            elif len(zs) != 2 or zs[1] != rank:
                out.append(_edge_finding("edge_dr_manifest_bad_codes",
                                         f"data_{s}/Y_{output_name}.npy shape {zs} is not (n, rank={rank}).",
                                         "Latent scores must be (n_samples, rank)."))
    return out


def validate_surrogate_model(path, params=None):
    """SurrogateModel = a workspace dir holding model.py + X_test.npy + Y_test.npy.

    Structural checks: the contract callables exist (AST, no execution), the test
    arrays exist with matching n, and the passthrough STATIC scan is clean (a real
    surrogate never imports the simulator). The full predict-shape + latency checks
    are the evaluate node's job, not the edge's.
    """
    path = Path(path)
    out = []
    model_py = path / "model.py"
    if not model_py.exists():
        return [_edge_finding("edge_model_missing",
                              f"model.py not found at {path}.",
                              "regress/operator must export workspace/model.py.")]
    # contract callables present (parse, do not import — no side effects)
    try:
        import ast
        tree = ast.parse(model_py.read_text())
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for fn in ("load_model", "predict"):
            if fn not in defined:
                out.append(_edge_finding("edge_model_contract",
                                         f"model.py does not define `{fn}`.",
                                         "The evaluator requires load_model() and predict(model, X)."))
    except SyntaxError as e:
        out.append(_edge_finding("edge_model_syntax",
                                 f"model.py does not parse ({e}).",
                                 "Fix the syntax error in model.py."))
    xt, yt = path / "X_test.npy", path / "Y_test.npy"
    xs, ys = _npy_shape(xt), _npy_shape(yt)
    if xs is None:
        out.append(_edge_finding("edge_model_no_xtest", "X_test.npy missing beside model.py.",
                                 "Save X_test.npy alongside model.py."))
    if ys is None:
        out.append(_edge_finding("edge_model_no_ytest", "Y_test.npy missing beside model.py.",
                                 "Save Y_test.npy alongside model.py."))
    if xs is not None and ys is not None and xs[0] != ys[0]:
        out.append(_edge_finding("edge_model_test_n_mismatch",
                                 f"X_test has {xs[0]} rows, Y_test has {ys[0]}.",
                                 "Test inputs and outputs must have matching n."))
    # reuse the passthrough static scan — a simulator import here is a real edge fault
    if _probe is not None:
        for f in _probe.static_scan(model_py):
            if f["rule_id"] in ("sim_import", "sim_call") and f.get("hard_gate"):
                out.append(make_finding(
                    "edge_model_passthrough", "critical",
                    "model.py imports/calls the simulator — this is not a surrogate (passthrough).",
                    "predict()/load_model() must be self-contained; never import the solver.",
                    confidence=0.92, hard_gate=True,
                    next_action="remove the simulator import/call from model.py"))
    return out


def validate_field_predictions(path, params=None):
    """FieldPredictions = a dir of per-field decoded arrays Y_<field>.npy, all (n, *).

    Consumed by `combine` to assemble the multi-field output. All fields must share
    the leading sample count; if `params['fields']` is given, the set must match.
    """
    path = Path(path)
    params = params or {}
    out = []
    if not path.is_dir():
        return [_edge_finding("edge_field_pred_missing",
                              f"FieldPredictions dir not found at {path}.",
                              "Each per-field regressor must write Y_<field>.npy into this dir.")]
    files = sorted(path.glob("Y_*.npy"))
    if not files:
        return [_edge_finding("edge_field_pred_empty",
                              f"no Y_<field>.npy arrays in {path}.",
                              "combine needs at least one per-field prediction array.")]
    ns = set()
    found_fields = set()
    for fp in files:
        found_fields.add(fp.stem[2:])  # strip "Y_"
        s = _npy_shape(fp)
        if s is None or len(s) < 1:
            out.append(_edge_finding("edge_field_pred_bad",
                                     f"{fp.name} is not a readable array.",
                                     "Each field prediction must be an (n, *field_shape) array."))
        else:
            ns.add(s[0])
    if len(ns) > 1:
        out.append(_edge_finding("edge_field_pred_n_mismatch",
                                 f"per-field arrays disagree on n: {sorted(ns)}.",
                                 "All field predictions must cover the same samples."))
    want = params.get("fields")
    if want is not None and set(want) != found_fields:
        out.append(_edge_finding("edge_field_pred_field_set",
                                 f"expected fields {sorted(want)}, found {sorted(found_fields)}.",
                                 "combine expects exactly the case's output fields."))
    return out


def validate_budget_plan(path, params=None):
    path = Path(path)
    if not Path(path).exists():
        return [_edge_finding("edge_budget_plan_missing",
                              f"preflight_plan.json not found at {path}.",
                              "Run the preflight planner before collect.")]
    p = _load_json(path)
    if not isinstance(p, dict) or "feasibility" not in p:
        return [_edge_finding("edge_budget_plan_bad",
                              f"{path} is not a preflight plan (no feasibility field).",
                              "Produce the plan with preflight.py.")]
    out = []
    if p.get("feasibility") == "infeasible":
        out.append(_edge_finding("edge_budget_plan_infeasible",
                                 "the preflight plan is INFEASIBLE — collection should not start.",
                                 "Re-plan with a larger budget or a different strategy; do not collect.",
                                 severity="critical",
                                 next_action="STOP: do not start collect on an infeasible plan"))
    if (p.get("data_budget") or {}).get("n_train_target") is None \
            and p.get("feasibility") not in ("infeasible", "unknown_cost"):
        out.append(_edge_finding("edge_budget_plan_no_target",
                                 "feasible plan has no n_train_target for collect to aim at.",
                                 "The planner should emit a training-sample target."))
    return out


def validate_metrics(path, params=None):
    path = Path(path)
    if not Path(path).exists():
        return [_edge_finding("edge_metrics_missing",
                              f"results.json not found at {path}.",
                              "The evaluate node must write results.json.")]
    r = _load_json(path)
    if not isinstance(r, dict) or "passed" not in r:
        return [_edge_finding("edge_metrics_bad",
                              f"{path} has no 'passed' field — not a results envelope.",
                              "evaluate.py writes results.json with a 'passed' boolean.")]
    return []


EDGE_TYPES = {
    "SurrogateData": validate_surrogate_data,
    "DRManifest": validate_dr_manifest,
    "SurrogateModel": validate_surrogate_model,
    "FieldPredictions": validate_field_predictions,
    "BudgetPlan": validate_budget_plan,
    "Metrics": validate_metrics,
}


def validate_edge(edge_type, artifact_path, params=None):
    """Validate an artifact against an edge type's structural contract.

    Returns a list of findings (empty == the edge is well-formed). Raises KeyError
    for an unknown edge type — a typo in a DAG definition should fail loudly.
    """
    if edge_type not in EDGE_TYPES:
        raise KeyError(f"unknown edge type {edge_type!r}; known: {sorted(EDGE_TYPES)}")
    return EDGE_TYPES[edge_type](artifact_path, params)
