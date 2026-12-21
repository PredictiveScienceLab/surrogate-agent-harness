"""Neural-operator (FNO) doctor — diagnoses the OPERATOR / dynamics.

An FNO IS an X→Y predictor, so this doctor REUSES the shared universal checks
(passthrough hard gate, gradient, overfit/underfit, plateau, above-threshold,
residual diagnostics) via `metric_doctor.diagnose(..., output_type="grid_field")`,
and ADDS the FNO-specific findings that point predictions can't see — divergence
from a bad init, autoregressive rollout instability, and unresolved high-frequency
content. The FNO-specific rows are ported from
`skills/neural-operator/references/methods/fno.md`'s pitfalls table.

STATUS: the neural-operator skill currently ships markdown only (no runner), so
this pack is not yet wired into a `run.py`. It is ready to import the moment the
FNO runner exists: feed it the training/eval metrics below and print the report.

FNO-specific metric keys (all optional; a future runner emits them):
    first_epoch_loss_ratio   loss[end of epoch 1] / loss[start]   -> divergence
    single_step_nrmse        one-step prediction nRMSE
    rollout_nrmse            long-horizon autoregressive nRMSE     -> rollout instability
    high_freq_error_frac     share of spectral error in the top half of frequencies
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_core():
    try:
        import metric_doctor as core
        return core
    except Exception:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "skills" / "surrogate-shared" / "diagnostics"
        if (cand / "metric_doctor.py").exists():
            sys.path.insert(0, str(cand))
            import metric_doctor as core
            return core
    raise ImportError("shared metric_doctor core not found (skills/surrogate-shared/diagnostics)")


core = _load_core()
make_finding = core.make_finding
build_report = core.build_report
render_text = core.render_text
load_thresholds = core.load_thresholds
_as_float = core._as_float
_finite = core._finite


def diagnose_no(metrics, *, thresholds=None, threshold=None, history=None):
    """Diagnose an FNO from its training + eval metrics.

    Runs the shared universal X→Y checks (output_type='grid_field') and appends
    the FNO-specific findings.
    """
    T = thresholds or load_thresholds()
    N = T.get("no", core.DEFAULT_THRESHOLDS["no"])

    # 1. universal predictor checks (passthrough gate, overfit, plateau, residual...)
    base = core.diagnose(metrics, thresholds=T, threshold=threshold,
                         history=history, output_type="grid_field")
    findings = list(base["findings"])
    positives = list(base["positives"])

    # 2. FNO-specific findings
    first_ratio = _as_float(metrics.get("first_epoch_loss_ratio"))
    if _finite(first_ratio) and first_ratio > float(N["first_epoch_loss_ratio"]):
        findings.append(make_finding(
            "loss_divergence", "high",
            f"training loss grew in the first epoch (ratio {first_ratio:.2f} > "
            f"{float(N['first_epoch_loss_ratio']):.2f}).",
            "Normalize the inputs and init the spectral weights at a 1/(in_ch·out_ch) "
            "scale; an over-large spectral init or unnormalized inputs blow up epoch 1.",
            confidence=0.8, next_action="normalize inputs; shrink spectral init"))

    single = _as_float(metrics.get("single_step_nrmse"))
    rollout = _as_float(metrics.get("rollout_nrmse"))
    if _finite(single) and _finite(rollout) and single > 0 \
            and rollout / single > float(N["rollout_ratio"]):
        findings.append(make_finding(
            "rollout_divergence", "high",
            f"long-horizon rollout nRMSE ({rollout:.4f}) is {rollout / single:.1f}× the "
            f"single-step nRMSE ({single:.4f}); the operator is autoregressively unstable.",
            "Train with an autoregressive rollout loss over ≥ 50 steps (scan the step "
            "function and backprop through the rollout) rather than single-step only.",
            confidence=0.8, needs_measurement=True,
            next_action="add an autoregressive rollout loss (≥50 steps)"))

    hf = _as_float(metrics.get("high_freq_error_frac"))
    if _finite(hf) and hf > float(N["high_freq_frac"]):
        findings.append(make_finding(
            "high_freq_error", "medium",
            f"{hf:.0%} of the spectral error sits in the top half of frequencies; sharp "
            "features (shocks, fronts) are being smeared by mode truncation.",
            "Increase n_modes, add a jifty-style Fourier-feature lift, or zero-pad before "
            "the FFT for non-periodic data.",
            confidence=0.7, needs_measurement=True,
            next_action="add modes / Fourier-feature lift for high-freq content"))

    metrics_seen = dict(base.get("metrics_seen", {}))
    for k in ("first_epoch_loss_ratio", "single_step_nrmse", "rollout_nrmse",
              "high_freq_error_frac"):
        if k in metrics:
            metrics_seen[k] = metrics[k]
    return build_report(findings, positives,
                        passing=base["summary"].get("passing"),
                        metrics_seen=metrics_seen)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Neural-operator (FNO) doctor.")
    ap.add_argument("--metrics", required=True, help="JSON of FNO train+eval metrics.")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--history", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    metrics = json.loads(Path(args.metrics).read_text())
    history = json.loads(Path(args.history).read_text()) if args.history else None
    report = diagnose_no(metrics, threshold=args.threshold, history=history)
    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
