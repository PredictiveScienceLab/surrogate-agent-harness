"""Multi-fidelity doctor — diagnoses the FUSION, on top of the universal X→Y checks.

The multi-fidelity surrogate predicts the HIGH-fidelity response, so it is an
X→Y predictor like `regression`: it inherits every universal finding (the
`passthrough` HARD GATE, `overfit`, `underfit`, `biased`, `heavy_tail`,
`extrapolation`, ...) from the shared core. This doctor ADDS the failure modes
that are unique to fusing two fidelity levels — the ones no single-fidelity
doctor can see:

  * fusion_not_warranted — the LF data isn't correlated/abundant enough to help
    (the go/no-go check failed); you should have used HF-only `regression`.
  * negative_transfer    — the fused surrogate is WORSE than an HF-only GP
    baseline: the cheap data is actively hurting. The signature MF failure.
  * rho_collapsed        — the trained autoregressive ρ ≈ 0, so the LF level
    contributes nothing; the model is an HF-only GP wearing a costume.
  * nonlinear_relationship — HF residuals under the linear-ρ AR model are
    structured (autocorrelated), i.e. the AR1 assumption is too weak → NARGP.
  * hf_starved           — too few HF points to identify the discrepancy GP, so
    predictions collapse toward ρ·LF.

Design follows the hybrid doctrine (notes/080-skill-diagnostics-and-doctoring.md
§5) and the `dr_doctor.py` precedent: SHARE THE PLUMBING (build_report,
make_finding, render_text, the universal diagnose), not the diagnoses.

Usage as a library:
    from mf_doctor import diagnose_mf
    report = diagnose_mf(metrics, threshold=0.05)

Usage as a CLI (vendored next to the skill's run.py / metrics):
    python mf_doctor.py --metrics mf_metrics.json --threshold 0.05 \
        --out mf_doctor_report.json
    # exit 0 = no hard gate; exit 2 = passthrough suspected (inherited gate).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_core():
    """Import the shared metric-doctor core (vendored beside this file, or repo-canonical)."""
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


def _mf_findings(metrics, M):
    """The multi-fidelity-specific findings (everything beyond the universal X→Y checks)."""
    findings, positives = [], []

    corr = _as_float(metrics.get("cross_fidelity_corr"))
    n_lf = _as_float(metrics.get("n_lf"))
    n_hf = _as_float(metrics.get("n_hf"))
    rho = _as_float(metrics.get("rho"))
    nrmse = _as_float(metrics.get("nrmse"))            # MF surrogate, HF test
    hf_only = _as_float(metrics.get("hf_only_nrmse"))  # HF-only GP baseline, HF test
    resid_ac = _as_float(metrics.get("hf_residual_autocorr"))
    d_in = _as_float(metrics.get("d_in"))

    corr_min = float(M["corr_min"])
    ratio_min = float(M["ratio_min"])
    ratio = (n_lf / n_hf) if (_finite(n_lf) and _finite(n_hf) and n_hf > 0) else float("nan")

    # 1. go/no-go: is fusion warranted at all?
    weak_corr = _finite(corr) and corr < corr_min
    thin_lf = _finite(ratio) and ratio < ratio_min
    if weak_corr or thin_lf:
        why = []
        if weak_corr:
            why.append(f"cross-fidelity correlation {corr:.2f} < {corr_min:.2f}")
        if thin_lf:
            why.append(f"n_LF/n_HF = {ratio:.1f} < {ratio_min:.0f}")
        findings.append(make_finding(
            "fusion_not_warranted", "high",
            "the low-fidelity data does not justify fusion (" + "; ".join(why) + ").",
            "Drop the LF data and fit an HF-only model with the `regression` skill. "
            "Report the measured ratio/correlation and that fusion was not used — a "
            "correct no-go is a valid outcome, not a failure.",
            confidence=0.8, needs_measurement=True,
            next_action="fall back to single-fidelity regression on HF",
        ))

    # 2. negative transfer: fused surrogate worse than the HF-only baseline.
    nt_ratio = float(M["negative_transfer_ratio"])
    if _finite(nrmse) and _finite(hf_only) and hf_only > 0 and nrmse > hf_only * nt_ratio:
        findings.append(make_finding(
            "negative_transfer", "high",
            f"the multi-fidelity surrogate (HF-test nRMSE {nrmse:.4f}) is worse than an "
            f"HF-only GP baseline ({hf_only:.4f}); the low-fidelity data is hurting, not helping.",
            "Fall back to single-fidelity `regression` on HF. If you believe the fidelities "
            "ARE related, the linear-ρ AR form is likely wrong — try NARGP (nonlinear AR GP) "
            "before abandoning fusion.",
            confidence=0.85, needs_measurement=True,
            next_action="drop LF (regression) or switch AR→NARGP",
        ))
    elif _finite(nrmse) and _finite(hf_only) and hf_only > 0 and nrmse < hf_only:
        positives.append({
            "rule_id": "positive_transfer",
            "message": (f"fusion helps: HF-test nRMSE {nrmse:.4f} beats the HF-only baseline "
                        f"{hf_only:.4f} ({(1 - nrmse / hf_only):.0%} lower).")})

    # 3. rho collapsed: LF contributes nothing.
    rho_floor = float(M["rho_floor"])
    if _finite(rho) and abs(rho) < rho_floor:
        findings.append(make_finding(
            "rho_collapsed", "medium",
            f"the trained autoregressive scaling |ρ| = {abs(rho):.3f} < {rho_floor:.2f}; the "
            "low-fidelity level contributes essentially nothing — this is an HF-only GP in disguise.",
            "If the go/no-go check passed, re-examine LF sampling/coverage. Otherwise accept that "
            "this problem is effectively single-fidelity and use `regression` on HF directly.",
            confidence=0.7, needs_measurement=True,
            next_action="reconsider fusion; check LF coverage or fall back to regression",
        ))

    # 4. nonlinear LF→HF relationship: linear-ρ AR leaves structured residuals.
    ac_t = float(M["residual_autocorr"])
    if _finite(resid_ac) and abs(resid_ac) > ac_t:
        findings.append(make_finding(
            "nonlinear_relationship", "medium",
            f"HF residuals under the linear-ρ AR model are autocorrelated "
            f"(lag-1 |autocorr| = {abs(resid_ac):.2f} > {ac_t:.2f}); the LF→HF map is not a "
            "constant scaling — structure remains that AR1 can't capture.",
            "Escalate from AR co-kriging to NARGP: replace ρ·y_L(x) with a GP over the "
            "augmented input [x, μ_L(x)]. See references/methods/cokriging.md → Nonlinear extension.",
            confidence=0.65, needs_measurement=True,
            next_action="switch AR co-kriging → NARGP",
        ))

    # 5. HF-starved: too few HF points to identify the discrepancy GP.
    per_dim = float(M["hf_per_dim"])
    abs_floor = float(M["hf_abs_floor"])
    if _finite(n_hf):
        need = abs_floor
        if _finite(d_in):
            need = max(abs_floor, per_dim * (d_in + 1.0))
        if n_hf < need:
            findings.append(make_finding(
                "hf_starved", "medium",
                f"only {int(n_hf)} high-fidelity samples"
                + (f" for d_in = {int(d_in)}" if _finite(d_in) else "")
                + f" (floor ≈ {need:.0f}); the additive discrepancy δ(x) is underdetermined and "
                "predictions collapse toward ρ·LF.",
                "Add HF samples — the expensive but necessary ones — ideally at the LF locations "
                "where LF and HF most disagree. More LF will not fix this.",
                confidence=0.7, needs_measurement=True,
                next_action="collect more high-fidelity samples",
            ))

    return findings, positives


def diagnose_mf(metrics, *, thresholds=None, threshold=None, history=None):
    """Diagnose a multi-fidelity surrogate: universal X→Y checks + fusion-specific findings.

    metrics : dict — universal keys (nrmse, train_nrmse, gradient_ok, gradient_norm,
        bias_norm, ... — see metric_doctor.diagnose) PLUS multi-fidelity keys:
        cross_fidelity_corr   Pearson/Spearman corr of LF evaluated at HF inputs vs HF
        n_lf, n_hf            sample counts per fidelity level
        rho                   trained autoregressive scaling
        hf_only_nrmse         HF-test nRMSE of an HF-only GP baseline (for negative-transfer)
        hf_residual_autocorr  lag-1 autocorr of HF residuals ordered by input
        d_in                  input dimension (for the HF-starved floor)
    threshold : float, optional — case pass nRMSE, forwarded to the universal checks.
    """
    T = (thresholds or load_thresholds())
    M = T.get("mf", core.DEFAULT_THRESHOLDS["mf"])

    # Universal X→Y diagnosis (carries the passthrough HARD GATE, overfit, residuals...).
    base = core.diagnose(metrics, thresholds=T, threshold=threshold,
                         history=history, output_type="scalar")

    mf_findings, mf_positives = _mf_findings(metrics, M)

    findings = list(base.get("findings", [])) + mf_findings
    positives = list(base.get("positives", [])) + mf_positives
    passing = base.get("summary", {}).get("passing")

    seen_keys = ("nrmse", "train_nrmse", "cross_fidelity_corr", "n_lf", "n_hf",
                 "rho", "hf_only_nrmse", "hf_residual_autocorr", "d_in")
    metrics_seen = {k: metrics.get(k) for k in seen_keys if k in metrics}
    return build_report(findings, positives, passing=passing, metrics_seen=metrics_seen)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="Multi-fidelity (fusion) doctor.")
    ap.add_argument("--metrics", required=True,
                    help="JSON of eval metrics (universal + multi-fidelity keys).")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Case pass nRMSE (forwarded to the universal checks).")
    ap.add_argument("--history", default=None, help="Optional nrmse_history.json for plateau.")
    ap.add_argument("--out", default=None, help="Where to write the JSON report.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    metrics = json.loads(Path(args.metrics).read_text())
    history = None
    if args.history and Path(args.history).exists():
        history = json.loads(Path(args.history).read_text())

    report = diagnose_mf(metrics, threshold=args.threshold, history=history)
    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    # Inherit the universal hard gate: passthrough ⇒ nonzero exit.
    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
