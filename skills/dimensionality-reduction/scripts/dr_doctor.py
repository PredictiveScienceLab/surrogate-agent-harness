"""Dimensionality-reduction doctor — diagnoses the BASIS, not an X→Y predictor.

It reuses the SHARED INFRASTRUCTURE from skills/surrogate-shared/diagnostics
(`build_report`, `make_finding`, `render_text`, `load_thresholds`, coercions) but
defines its OWN findings, because reconstruction error has different semantics than
prediction error:

  * A reconstruction nRMSE near zero is GOOD (the data is genuinely low-rank) — it
    is NEVER a "passthrough". So the DR doctor has NO hard gate.
  * The failure modes are about the basis: a floor too high, a basis that fits
    train but not held-out fields (rank ≫ data), an inflated rank, or one field
    swamping a joint basis.

This is the concrete payoff of the hybrid design (see
notes/080-skill-diagnostics-and-doctoring.md §5): share the plumbing,
not the diagnoses.
"""

from __future__ import annotations

import argparse
import json
import statistics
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


def diagnose_dr(metrics, *, thresholds=None, floor=None):
    """Diagnose a PCA/VAE reduction from its reconstruction metrics.

    metrics : dict — recognised keys (all optional):
        train_nrmse / val_nrmse / test_nrmse   reconstruction nRMSE per split
        val_explained_var                       explained-variance ratio (context)
        rank                                    number of retained components
        n_train                                 training-set size
        per_field_val_nrmse                     list, multi-field reconstruction
    floor : float, optional — target reconstruction nRMSE (else dr.recon_floor).
    """
    T = (thresholds or load_thresholds())
    D = T.get("dr", core.DEFAULT_THRESHOLDS["dr"])
    findings, positives = [], []

    val = _as_float(metrics.get("val_nrmse"))
    train = _as_float(metrics.get("train_nrmse"))
    rank = _as_float(metrics.get("rank"))
    n_train = _as_float(metrics.get("n_train"))
    ev = _as_float(metrics.get("val_explained_var"))
    floor_t = float(floor) if floor is not None else float(D["recon_floor"])

    # 1. reconstruction floor too high
    if _finite(val) and val > floor_t:
        findings.append(make_finding(
            "recon_floor", "medium",
            f"reconstruction nRMSE (val) = {val:.4f} exceeds the basis floor {floor_t:.4f}"
            + (f"; the basis explains {ev:.1%} of variance" if _finite(ev) else "")
            + ". This is the accuracy floor for ANY model built on this basis.",
            "Raise --variance / rank. If the floor plateaus as rank grows, the data is "
            "not low-rank: collect more trajectories or switch to a VAE (nonlinear basis).",
            confidence=0.85, needs_measurement=True,
            next_action="raise PCA rank/variance; if it plateaus, more data or VAE",
        ))

    # 2. reconstruction generalization gap (basis overfits the training fields)
    gap_ratio = float(D["recon_gap_ratio"])
    gap_floor = float(D["recon_gap_floor"])
    if (_finite(val) and _finite(train) and train > 0 and val > gap_floor
            and val / train > gap_ratio):
        findings.append(make_finding(
            "recon_generalization_gap", "medium",
            f"val reconstruction nRMSE ({val:.4f}) is {val / train:.1f}× the train value "
            f"({train:.4f}); the basis fits the training fields but not held-out ones.",
            "Usually the rank is too high for the sample count (the basis memorizes "
            "train) or train/val fields differ. Lower the variance target / rank, or "
            "collect more data.",
            confidence=0.7, needs_measurement=True,
            next_action="lower rank or collect more fields",
        ))

    # 3. rank inflated relative to the data
    rf = float(D["rank_frac_of_n"])
    if _finite(rank) and _finite(n_train) and n_train > 0 and rank > rf * n_train:
        findings.append(make_finding(
            "rank_inflated", "low",
            f"PCA rank {int(rank)} is {rank / n_train:.0%} of the {int(n_train)} "
            "training samples; the basis is data-starved and each downstream regressor "
            "input carries estimation noise.",
            "Lower the variance target to trim components, or collect more data. If the "
            "intrinsic dimension really is this high, PCA is inefficient — consider a VAE.",
            confidence=0.6, needs_measurement=True,
            next_action="trim components (lower variance target) or add data",
        ))

    # 4. per-field imbalance (multi-field only)
    pf = metrics.get("per_field_val_nrmse")
    if isinstance(pf, (list, tuple)) and len(pf) > 1:
        vals = [v for v in (_as_float(x) for x in pf) if _finite(v)]
        if len(vals) > 1:
            med = statistics.median(vals)
            worst = max(vals)
            if med > 0 and worst / med > float(D["per_field_imbalance"]):
                findings.append(make_finding(
                    "per_field_imbalance", "medium",
                    f"field {vals.index(worst)} reconstructs {worst / med:.1f}× worse than "
                    f"the median field (worst {worst:.4f} vs median {med:.4f}); one field "
                    "dominates the joint basis.",
                    "Give that field its own PCA rank, or check per-field scaling — a "
                    "high-variance field can swamp a shared basis.",
                    confidence=0.7,
                    next_action="separate or rescale the worst-reconstructed field",
                ))

    # positive: basis is adequate
    if _finite(val) and val <= floor_t and not findings:
        positives.append({
            "rule_id": "basis_adequate",
            "message": (f"PCA basis captures the data well (val recon nRMSE {val:.4f}"
                        + (f", {ev:.1%} variance" if _finite(ev) else "") + ").")})

    passing = (val <= floor_t) if _finite(val) else None
    metrics_seen = {k: metrics.get(k) for k in
                    ("train_nrmse", "val_nrmse", "test_nrmse", "val_explained_var",
                     "rank", "n_train") if k in metrics}
    return build_report(findings, positives, passing=passing, metrics_seen=metrics_seen)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _flatten_report(report_json):
    """DR report.json nests split sizes under `split`; lift n_train to top level."""
    m = dict(report_json)
    split = report_json.get("split")
    if isinstance(split, dict) and "n_train" in split:
        m.setdefault("n_train", split["n_train"])
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dimensionality-reduction (basis) doctor.")
    ap.add_argument("--report", required=True, help="DR run report.json")
    ap.add_argument("--floor", type=float, default=None,
                    help="Target reconstruction nRMSE floor (else dr.recon_floor).")
    ap.add_argument("--out", default=None, help="Where to write the JSON report.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    metrics = _flatten_report(json.loads(Path(args.report).read_text()))
    report = diagnose_dr(metrics, floor=args.floor)
    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0   # DR has no hard gate


if __name__ == "__main__":
    raise SystemExit(main())
