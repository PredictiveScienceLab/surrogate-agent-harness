"""Metric doctor — shared diagnostic layer for the surrogate-modeling skills.

A pure function over the metrics a skill just produced (test/val nRMSE, gradient
norm, precision, nRMSE history, the case threshold) that emits structured
symptom -> cause -> fix findings, modelled on jax-fast-code's `audit` and
sensitivity-analyzer's executable decision thresholds.

Doctrine (chosen 2026-06-22, see notes/080-skill-diagnostics-and-doctoring.md):
  * ADVISE BY DEFAULT — findings warn; the agent stays in control.
  * ONE HARD GATE — `passthrough` (test nRMSE ~ 0) exits nonzero, because
    CLAUDE.md makes "nRMSE near floating-point zero => you built a passthrough"
    a non-negotiable stop-and-ask.
  * RECORD PRESERVED-GOOD PATTERNS, not only faults, so a healthy model is told
    it is healthy instead of silently passing.

The finding record mirrors jax-fast-code's `make_finding`:
  rule_id, severity, confidence, message, suggested_fix, needs_measurement,
  next_action, hard_gate.

Usage as a library:
    from metric_doctor import diagnose
    report = diagnose(metrics, threshold=0.08, history=[...], output_type="scalar")

Usage as a CLI (vendored next to a skill's run.py):
    python metric_doctor.py --metrics eval_results.json \
        --train-info train_info.json --history nrmse_history.json \
        --threshold 0.08 --output-type scalar --out doctor_report.json
    # exit 0 = no hard gate tripped; exit 2 = passthrough suspected.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SCHEMA_VERSION = "1"

# Embedded mirror of thresholds.yaml — authoritative fallback when PyYAML is not
# importable in the workspace venv. test_metric_doctor.py asserts it matches the
# YAML so the two never drift.
DEFAULT_THRESHOLDS = {
    "schema_version": "1",
    "passthrough": {"nrmse_eps": 1.0e-4, "latency_min_speedup": 10.0,
                    "latency_repeats": 3},
    "gradient": {"min_norm": 1.0e-8},
    "overfit": {"val_over_train_ratio": 3.0, "min_val_nrmse": 1.0e-3,
                "interpolation_train_floor": 0.01},
    "plateau": {"rel_delta": 0.05, "min_points": 3},
    "precision": {"max_rel_halfwidth": 0.25},
    "residual": {"bias_norm": 0.10, "rmse_mae_ratio": 1.5,
                 "max_abs_err_norm": 4.0, "concentration_frac": 0.50,
                 "hetero_corr": 0.40},
    "underfit": {"train_over_threshold": 0.70, "abs_train_floor": 0.15},
    "extrapolation": {"margin_frac": 0.05, "max_frac": 0.20},
    "dr": {"recon_floor": 0.05, "recon_gap_ratio": 3.0, "recon_gap_floor": 1.0e-3,
           "rank_frac_of_n": 0.50, "per_field_imbalance": 3.0},
    "no": {"first_epoch_loss_ratio": 1.0, "rollout_ratio": 3.0, "high_freq_frac": 0.40},
    "mf": {"corr_min": 0.50, "ratio_min": 3.0, "rho_floor": 0.05,
           "negative_transfer_ratio": 1.0, "residual_autocorr": 0.50,
           "hf_per_dim": 2.0, "hf_abs_floor": 5.0},
}

# Severity ordering for sorting / "highest_severity".
_SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


# ---------------------------------------------------------------------------
# Threshold loading
# ---------------------------------------------------------------------------

def load_thresholds(path=None):
    """Load the threshold table from YAML, falling back to DEFAULT_THRESHOLDS.

    Resolution order: explicit `path` -> thresholds.yaml beside this module ->
    embedded defaults. If PyYAML is missing, returns the embedded defaults.
    """
    if path is None:
        path = Path(__file__).with_name("thresholds.yaml")
    path = Path(path)
    if not path.exists():
        return dict(DEFAULT_THRESHOLDS)
    try:
        import yaml  # type: ignore
    except Exception:
        return dict(DEFAULT_THRESHOLDS)
    try:
        loaded = yaml.safe_load(path.read_text())
        return loaded if isinstance(loaded, dict) else dict(DEFAULT_THRESHOLDS)
    except Exception:
        return dict(DEFAULT_THRESHOLDS)


# ---------------------------------------------------------------------------
# Coercion helpers — metrics arrive from JSON where inf was stringified
# ---------------------------------------------------------------------------

def _as_float(v):
    """Coerce a possibly-stringified/None numeric to float (NaN if unknown)."""
    if v is None:
        return float("nan")
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("inf", "+inf", "infinity"):
            return float("inf")
        if s in ("-inf", "-infinity"):
            return float("-inf")
        try:
            return float(s)
        except ValueError:
            return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _finite(v):
    return isinstance(v, float) and math.isfinite(v)


def make_finding(rule_id, severity, message, suggested_fix,
                 *, confidence=0.9, needs_measurement=False,
                 next_action=None, hard_gate=False):
    return {
        "rule_id": rule_id,
        "severity": severity,
        "confidence": round(float(confidence), 3),
        "message": message,
        "suggested_fix": suggested_fix,
        "needs_measurement": bool(needs_measurement),
        "next_action": next_action,
        "hard_gate": bool(hard_gate),
    }


def build_report(findings, positives=None, *, passing=None, metrics_seen=None):
    """Assemble the shared doctor report envelope from a list of findings.

    This is the infrastructure every skill's doctor reuses: it sorts findings by
    severity, detects the hard gate, and builds the summary + envelope. Each skill
    supplies its OWN findings (via make_finding) and its own positives/passing —
    the semantics are the skill's; only the packaging is shared.
    """
    positives = positives or []
    findings = sorted(findings,
                      key=lambda f: (-_SEVERITY_RANK.get(f["severity"], 0), f["rule_id"]))
    hard = any(f.get("hard_gate") for f in findings)
    highest = (max((f["severity"] for f in findings),
                   key=lambda s: _SEVERITY_RANK.get(s, 0)) if findings else None)
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": not hard,
        "hard_gate_tripped": hard,
        "summary": {
            "finding_count": len(findings),
            "highest_severity": highest,
            "positive_count": len(positives),
            "passing": passing,
        },
        "findings": findings,
        "positives": positives,
        "metrics_seen": metrics_seen or {},
    }


# ---------------------------------------------------------------------------
# The diagnosis
# ---------------------------------------------------------------------------

def diagnose(metrics, *, thresholds=None, threshold=None, history=None,
             output_type="scalar"):
    """Diagnose a fitted surrogate from its metrics.

    Parameters
    ----------
    metrics : dict
        Flat dict; recognised keys (all optional):
          nrmse           test nRMSE (the headline metric)
          train_nrmse     training-set nRMSE (for overfit)
          val_nrmse       validation nRMSE (used as train proxy if train_nrmse absent)
          gradient_ok     bool from the skill's gradient check
          gradient_norm   ‖∇x predict‖ if the skill recorded it
          precision       eval CI relative half-width (regression `precision`)
          n_test          test-set size (context only)
          bias_norm       mean signed residual / std(y)        -> systematic offset
          rmse_mae_ratio  RMSE / MAE                            -> heavy tails
          max_abs_err_norm  max|resid| / std(y)                -> worst-case point
          concentration_frac  share of SSE from worst 5% pts   -> localized failure
          hetero_corr     corr(|resid|, |y|)                   -> heteroscedasticity
          extrapolation_frac  frac of test inputs outside train hull -> dist. shift
    thresholds : dict, optional
        Threshold table; defaults to load_thresholds().
    threshold : float, optional
        The case PASS threshold (from expected.yaml). Enables above-threshold and
        plateau-above-threshold findings.
    history : list[float], optional
        Past test nRMSE, oldest -> newest (across grow cycles), for plateau.
    output_type : str
        "scalar" | "curve" | "grid_field" — tailors the escalation advice.

    Returns
    -------
    report : dict  (see module docstring)
    """
    T = thresholds or load_thresholds()
    findings = []
    positives = []

    nrmse = _as_float(metrics.get("nrmse"))
    train_nrmse = _as_float(metrics.get("train_nrmse"))
    val_nrmse = _as_float(metrics.get("val_nrmse"))
    grad_norm = _as_float(metrics.get("gradient_norm"))
    grad_ok = metrics.get("gradient_ok", None)
    precision = _as_float(metrics.get("precision"))
    # richer residual / input statistics (all optional)
    bias_norm = _as_float(metrics.get("bias_norm"))
    rmse_mae = _as_float(metrics.get("rmse_mae_ratio"))
    max_err = _as_float(metrics.get("max_abs_err_norm"))
    concentration = _as_float(metrics.get("concentration_frac"))
    hetero = _as_float(metrics.get("hetero_corr"))
    extrap = _as_float(metrics.get("extrapolation_frac"))

    eps = float(T["passthrough"]["nrmse_eps"])
    grad_min = float(T["gradient"]["min_norm"])
    of_ratio = float(T["overfit"]["val_over_train_ratio"])
    of_floor = float(T["overfit"]["min_val_nrmse"])
    pl_delta = float(T["plateau"]["rel_delta"])
    pl_min = int(T["plateau"]["min_points"])
    pr_max = float(T["precision"]["max_rel_halfwidth"])
    R = T["residual"]
    U = T["underfit"]

    # --- 1. passthrough (HARD GATE) -------------------------------------
    if _finite(nrmse) and nrmse < eps:
        findings.append(make_finding(
            "passthrough", "critical",
            f"test nRMSE = {nrmse:.3e} is below the passthrough floor {eps:.1e}; "
            "a real surrogate almost never reaches floating-point zero.",
            "Stop and inspect predict()/load_model(): confirm they do NOT call the "
            "simulator or any of its kernels (directly, via pure_callback, "
            "custom_vjp, or a subprocess). Per CLAUDE.md this does not pass even if "
            "the harness numbers look perfect.",
            confidence=0.95, needs_measurement=False, hard_gate=True,
            next_action="audit predict() for a simulator passthrough before trusting this result",
        ))

    # --- 2. non-differentiable predict() --------------------------------
    grad_is_zero = _finite(grad_norm) and grad_norm < grad_min
    if grad_ok is False or grad_is_zero:
        detail = (f"gradient norm {grad_norm:.3e} < {grad_min:.1e}"
                  if grad_is_zero else "the skill's gradient check failed")
        findings.append(make_finding(
            "nondifferentiable", "high",
            f"predict() is not usefully JAX-differentiable ({detail}).",
            "The harness requires gradients to flow through predict() w.r.t. X. "
            "Remove any np / .item() / host hops and any stop_gradient or zero-vjp "
            "shim; keep the whole predict path in JAX.",
            confidence=0.85,
            next_action="make predict() differentiable (grad_norm > 0) before submitting",
        ))

    # --- 3. overfit ------------------------------------------------------
    # An interpolating model (exact GP, 1-NN, an overparametrized net) drives
    # train nRMSE -> 0, which makes a held/train ratio structurally huge
    # regardless of generalization. When train error is near zero we therefore
    # compare the two HELD-OUT errors (test vs val) — the honest gap signal —
    # instead of test vs train.
    interp_floor = float(T["overfit"]["interpolation_train_floor"])
    is_interpolator = _finite(train_nrmse) and train_nrmse < interp_floor
    held = nrmse if _finite(nrmse) else val_nrmse
    if is_interpolator:
        ref, ref_name = val_nrmse, "validation"
    else:
        ref = train_nrmse if _finite(train_nrmse) else val_nrmse
        ref_name = "train" if _finite(train_nrmse) else "validation"
    if (_finite(held) and _finite(ref) and ref > 0 and held > of_floor
            and held / ref > of_ratio):
        detail = ("the model interpolates the training set (train nRMSE "
                  f"{train_nrmse:.4f} < {interp_floor:g}), so this compares the two "
                  "held-out errors — " if is_interpolator else "")
        findings.append(make_finding(
            "overfit", "medium",
            f"{detail}test nRMSE ({held:.4f}) is {held / ref:.1f}x the {ref_name} "
            f"nRMSE ({ref:.4f}), above the {of_ratio:.0f}x ratio.",
            "Collect more training data (grow), add regularization / weight decay, "
            "or reduce model capacity (fewer GP-irrelevant dims, smaller MLP).",
            confidence=0.7, needs_measurement=True,
            next_action="reduce the generalization gap: more data or stronger regularization",
        ))

    # --- 4. plateau (needs history) -------------------------------------
    plateaued = False
    if history:
        series = [h for h in (_as_float(x) for x in history) if _finite(h)]
        if _finite(nrmse):
            series = series + [nrmse]
        if len(series) >= pl_min:
            recent = series[-pl_min:]
            base = recent[0] if recent[0] > 0 else float("nan")
            if _finite(base):
                rel = max(abs(b - a) for a, b in zip(recent, recent[1:])) / base
                plateaued = rel < pl_delta
                still_failing = threshold is None or recent[-1] > float(threshold)
                if plateaued and still_failing:
                    findings.append(make_finding(
                        "plateau", "medium",
                        f"test nRMSE has flattened (max relative change {rel:.1%} over "
                        f"the last {pl_min} cycles at {recent[-1]:.4f})"
                        + ("" if threshold is None
                           else f", still above the {float(threshold):.4f} threshold") + ".",
                        _escalation_advice(output_type),
                        confidence=0.75, needs_measurement=True,
                        next_action=_escalation_next_action(output_type),
                    ))

    # --- 5. above threshold (not passing, but not yet a plateau) ---------
    # inf nRMSE (degenerate model; JSON-stringified as "inf") counts as failing.
    nrmse_fails = (not math.isnan(nrmse)) and nrmse > float(threshold) \
        if threshold is not None else False
    if nrmse_fails and not plateaued:
        findings.append(make_finding(
            "above_threshold", "medium",
            f"test nRMSE {nrmse:.4f} is above the case threshold {float(threshold):.4f}.",
            "Not passing yet. Collect more data (grow) and refit; re-run the doctor to "
            "see whether the metric is still improving or has plateaued.",
            confidence=0.8,
            next_action="grow + refit, then re-measure",
        ))

    # --- 6. imprecise metric (CI too wide) ------------------------------
    if _finite(precision) and precision > pr_max:
        findings.append(make_finding(
            "imprecise_metric", "low",
            f"eval precision is +/-{precision:.0%} (CI half-width / nRMSE), above the "
            f"{pr_max:.0%} bound; the reported nRMSE may not be trustworthy.",
            "The test set is too small to pin down nRMSE. Collect more test points "
            "before treating this metric as a pass/fail signal.",
            confidence=0.7, needs_measurement=True,
            next_action="enlarge the test set to tighten the nRMSE CI",
        ))

    # --- 7. underfit (high error even in-sample) ------------------------
    # Distinct from overfit: the model cannot even fit the training data, so it
    # lacks capacity / informative features rather than generalization.
    held = nrmse if _finite(nrmse) else val_nrmse
    uf_floor = (float(threshold) * float(U["train_over_threshold"])
                if threshold is not None else float(U["abs_train_floor"]))
    held_failing = (held > float(threshold) if threshold is not None
                    else (_finite(held) and held > float(U["abs_train_floor"])))
    if _finite(train_nrmse) and train_nrmse > uf_floor and held_failing:
        findings.append(make_finding(
            "underfit", "medium",
            f"train nRMSE itself is high ({train_nrmse:.4f} > {uf_floor:.4f}); the "
            "model leaves large error even in-sample, so this is underfitting, not a "
            "generalization gap.",
            "Increase model capacity (MLP / more Fourier modes / higher GP rank), add "
            "informative features, or check the inputs actually drive the output. More "
            "data will NOT help an underfit model.",
            confidence=0.75, needs_measurement=True,
            next_action="add capacity or features (not more data)",
        ))

    # --- 8. systematic bias --------------------------------------------
    if _finite(bias_norm) and abs(bias_norm) > float(R["bias_norm"]):
        findings.append(make_finding(
            "biased", "medium",
            f"mean residual is {bias_norm:+.3f} of output std — a systematic "
            f"{'over' if bias_norm > 0 else 'under'}-prediction, not just scatter.",
            "Check output normalization/standardization and any constant offset in "
            "predict(); a consistent sign means the conditional mean is shifted.",
            confidence=0.8,
            next_action="fix the output offset / normalization",
        ))

    # --- 9. heavy-tailed / localized error ------------------------------
    tail_bits = []
    if _finite(rmse_mae) and rmse_mae > float(R["rmse_mae_ratio"]):
        tail_bits.append(f"RMSE/MAE = {rmse_mae:.2f}")
    if _finite(max_err) and max_err > float(R["max_abs_err_norm"]):
        tail_bits.append(f"worst point = {max_err:.1f}×std")
    if _finite(concentration) and concentration > float(R["concentration_frac"]):
        tail_bits.append(f"{concentration:.0%} of squared error from the worst 5% of points")
    if tail_bits:
        findings.append(make_finding(
            "heavy_tail", "medium",
            "error is concentrated in a few points (" + "; ".join(tail_bits) + "), "
            "so the average metric understates the worst-case.",
            "Inspect the worst test points: they are usually extrapolation, label "
            "noise, or a region the training set under-covers. Add data there or model "
            "that region explicitly; do not trust the mean nRMSE for those inputs.",
            confidence=0.7, needs_measurement=True,
            next_action="inspect the worst-error points",
        ))

    # --- 10. heteroscedasticity ----------------------------------------
    if _finite(hetero) and abs(hetero) > float(R["hetero_corr"]):
        findings.append(make_finding(
            "heteroscedastic", "low",
            f"|residual| correlates with output magnitude (corr = {hetero:+.2f}); "
            "error grows with the response.",
            "Consider modelling in log space, using a relative/weighted loss, or a "
            "variance-aware (heteroscedastic) model so large-magnitude regions are not "
            "fit at the expense of small ones.",
            confidence=0.65, needs_measurement=True,
            next_action="try log-space or a variance-aware loss",
        ))

    # --- 11. extrapolation / distribution shift -------------------------
    if _finite(extrap) and extrap > float(T["extrapolation"]["max_frac"]):
        findings.append(make_finding(
            "extrapolation", "medium",
            f"{extrap:.0%} of test inputs fall outside the training range; the model is "
            "being asked to extrapolate.",
            "Collect training data covering the test region, or restrict the surrogate's "
            "claimed domain. Out-of-hull error is not fixed by a better fit on in-hull data.",
            confidence=0.75, needs_measurement=True,
            next_action="cover the test domain with training data, or restrict claims",
        ))

    # --- positives (preserved-good patterns) ----------------------------
    if grad_ok is True or (_finite(grad_norm) and grad_norm >= grad_min):
        positives.append({"rule_id": "differentiable",
                          "message": "predict() is JAX-differentiable (gradient flows)."})
    passing = None
    if threshold is not None and _finite(nrmse):
        passing = nrmse <= float(threshold)
        if passing:
            positives.append({"rule_id": "meets_threshold",
                              "message": f"test nRMSE {nrmse:.4f} <= threshold {float(threshold):.4f}."})

    metrics_seen = {k: metrics.get(k) for k in
                    ("nrmse", "train_nrmse", "val_nrmse", "gradient_ok",
                     "gradient_norm", "precision", "bias_norm",
                     "rmse_mae_ratio", "max_abs_err_norm", "concentration_frac",
                     "hetero_corr", "extrapolation_frac", "n_test")
                    if k in metrics}
    return build_report(findings, positives, passing=passing, metrics_seen=metrics_seen)


def _escalation_advice(output_type):
    if output_type in ("grid_field", "field"):
        return ("PCA+GP has plateaued on a grid field. Switch to the neural-operator "
                "skill (FNO direct from grid fields) — see surrogate-modeling SKILL.md "
                "step 6c. Confirm you have >= ~500 training trajectories first.")
    if output_type == "curve":
        return ("Reconstruction/regression has plateaued. Raise PCA rank/variance first; "
                "if the error floor is the PCA basis, collect more data or try a VAE "
                "(dimensionality-reduction skill).")
    return ("GP-ARD has plateaued. If d > 20 or n is large, swap to the MLP path "
            "(regression SKILL.md). Otherwise collect more data — more model rarely "
            "beats more data on a low-dim scalar.")


def _escalation_next_action(output_type):
    if output_type in ("grid_field", "field"):
        return "escalate to neural-operator (FNO)"
    if output_type == "curve":
        return "raise PCA rank or escalate to VAE"
    return "swap to MLP (if d>20) or grow more data"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_SEV_TAG = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM",
            "low": "LOW", "info": "INFO"}


def render_text(report):
    lines = []
    s = report["summary"]
    head = "METRIC DOCTOR"
    if report["hard_gate_tripped"]:
        head += "  ==> HARD GATE TRIPPED (passthrough suspected)"
    elif s["finding_count"] == 0:
        head += "  ==> clean"
    lines.append(head)
    if s.get("passing") is True:
        lines.append("  status: PASSING (nRMSE <= threshold)")
    elif s.get("passing") is False:
        lines.append("  status: not passing (nRMSE > threshold)")
    for f in report["findings"]:
        lines.append(f"  [{_SEV_TAG.get(f['severity'], f['severity'])}] "
                     f"{f['rule_id']}: {f['message']}")
        lines.append(f"        fix: {f['suggested_fix']}")
        if f.get("next_action"):
            lines.append(f"        next: {f['next_action']}")
    for p in report["positives"]:
        lines.append(f"  [ OK ] {p['rule_id']}: {p['message']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_json(path):
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Metric doctor for surrogate skills.")
    ap.add_argument("--metrics", required=True,
                    help="JSON of the metrics just produced (e.g. eval_results.json).")
    ap.add_argument("--train-info", default=None,
                    help="Optional train_info.json (adds train_nrmse / val_nrmse).")
    ap.add_argument("--history", default=None,
                    help="Optional JSON list of past test nRMSE (oldest->newest).")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Case pass threshold (enables above-threshold / plateau).")
    ap.add_argument("--output-type", default="scalar",
                    choices=["scalar", "curve", "grid_field", "field"])
    ap.add_argument("--thresholds", default=None, help="Override thresholds.yaml path.")
    ap.add_argument("--out", default=None, help="Where to write the JSON report.")
    ap.add_argument("--quiet", action="store_true", help="Suppress the text render.")
    args = ap.parse_args(argv)

    metrics = dict(_load_json(args.metrics))
    info = _load_json(args.train_info)
    # Pull the in-sample reference and any recorded gradient norm forward.
    for k in ("train_nrmse", "val_nrmse", "gradient_norm", "gradient_ok"):
        if k in info and k not in metrics:
            metrics[k] = info[k]
    history = _load_json(args.history) if args.history else None
    if isinstance(history, dict):
        history = history.get("nrmse")

    report = diagnose(metrics, threshold=args.threshold, history=history,
                      output_type=args.output_type,
                      thresholds=load_thresholds(args.thresholds))

    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))

    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
