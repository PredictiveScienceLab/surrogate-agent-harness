"""Lower-bound vetoes — the safe fail-fast for the DAG.

A `veto` aborts a strategy (re-plan) when a node's metric is a PROVEN LOWER BOUND on the
final validation metric that already exceeds the threshold. Unlike an advisory (which the
agent may ignore) or a structural edge fault (which means "you built it wrong"), a veto
means "this DAG cannot pass — design a different one." Crucially, a lower-bound veto can
NEVER kill a strategy that would have passed, because the bound is mathematical, not an
estimate of future performance.

The one implemented here (the clearest case):

  DR reconstruction floor.  A reduced surrogate predicts latent scores Z and DECODES them
  through the DR basis. The best it can ever do is predict Z perfectly, in which case its
  output equals the basis's reconstruction of the field. So

        prediction_nRMSE  >=  reconstruction_nRMSE        (per field, same metric space)

  If the held-out reconstruction nRMSE already exceeds the case threshold, no regressor on
  this basis can pass. Veto BEFORE training the regressor: raise the PCA rank/variance,
  escalate the reduction (VAE), or switch to a grid neural-operator (FNO) that skips PCA.

This is the threshold-aware promotion of the DR doctor's advisory `recon_floor` finding to
a hard re-plan gate — only fired when the case threshold is known (passed in).

CAVEAT: the reconstruction floor is ESTIMATED on a finite held-out split. With a very
small test/val set the estimate is noisy, so a `margin` (default 0) can require the floor
to clear the threshold by a fraction before vetoing — biasing against a false veto (which
would wrongly kill a viable strategy) at the cost of occasionally wasting a regression.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _locate as _loc  # noqa: E402


def _load_make_finding():
    # Sandbox-safe lookup (note 198 R1): installed copy first, guarded walk-up second.
    cand = (_loc.find_installed_skill(Path("surrogate-shared") / "diagnostics")
            or _loc.find_up(Path("skills") / "surrogate-shared" / "diagnostics",
                            Path(__file__).resolve(), probe="metric_doctor.py"))
    if cand is not None and _loc.safe_exists(cand / "metric_doctor.py"):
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
                "suggested_fix": suggested_fix, "needs_measurement": bool(needs_measurement),
                "next_action": next_action, "hard_gate": bool(hard_gate)}
    return _mf


make_finding = _load_make_finding()


def recon_floor(manifest):
    """Held-out reconstruction nRMSE from a DR manifest (the lower bound).

    Prefers the TEST split (it bounds the final test metric); falls back to VAL.
    Returns (field_name, floor) with floor None if no held-out reconstruction is recorded.
    """
    rec = (manifest or {}).get("reconstruction", {}) or {}
    floor = rec.get("test_nrmse")
    if floor is None:
        floor = rec.get("val_nrmse")
    field = manifest.get("output_name") or manifest.get("name") or "field"
    return field, (float(floor) if floor is not None else None)


def dr_reconstruction_veto(manifest, threshold, *, margin=0.0, node_id=None):
    """Veto finding if a DR basis's reconstruction floor exceeds the threshold, else None."""
    field, floor = recon_floor(manifest)
    if floor is None or threshold is None:
        return None
    if floor <= float(threshold) * (1.0 + float(margin)):
        return None
    where = f" (node {node_id})" if node_id else ""
    f = make_finding(
        "dr_recon_lower_bound", "critical",
        f"the '{field}' PCA basis reconstructs the held-out field at nRMSE {floor:.4f}{where}, "
        f"already above the {float(threshold):.4f} case threshold. Reconstruction error is a "
        "LOWER BOUND on prediction error (the surrogate decodes through this basis), so NO "
        "regressor on this basis can reach the threshold — training one cannot help.",
        "Raise the PCA rank / --variance, escalate the reduction (VAE), or switch to a grid "
        "neural-operator (FNO) that skips PCA. Re-plan the DAG with a higher-capacity "
        "reduction BEFORE training the regressor.",
        confidence=0.95, hard_gate=True,
        next_action=f"RE-PLAN: raise rank / change DR for '{field}' — do not regress on this basis",
    )
    f["veto"] = True
    f["field"] = field
    f["recon_floor"] = floor
    f["threshold"] = float(threshold)
    return f


def lower_bound_vetoes(dag, threshold, *, margin=0.0):
    """Run lower-bound vetoes over a DAG's completed reduce nodes.

    Inspects each `reduce` node that is `done`, reads its DRManifest artifact's
    reconstruction floor, and vetoes the strategy if any field's floor exceeds the
    threshold. Returns {ok, checked, vetoes, summary}.
    """
    vetoes = []
    checked = 0
    for n in dag.nodes:
        if n.kind != "reduce" or n.status != "done":
            continue
        art = next((a for a in n.outputs if a.type == "DRManifest"), None)
        if art is None:
            continue
        manifest_path = (Path(dag.base_dir) / art.path / "dr_manifest.json").resolve()
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            continue
        checked += 1
        v = dr_reconstruction_veto(manifest, threshold, margin=margin, node_id=n.id)
        if v is not None:
            dag.log("veto", node=n.id, rule=v["rule_id"], field=v.get("field"),
                    recon_floor=v.get("recon_floor"), threshold=v.get("threshold"))
            vetoes.append(v)
    return {
        "ok": not vetoes,
        "checked": checked,
        "vetoes": vetoes,
        "summary": ("no lower-bound veto" if not vetoes
                    else f"{len(vetoes)} field(s) cannot reach the threshold on the current basis"),
    }
