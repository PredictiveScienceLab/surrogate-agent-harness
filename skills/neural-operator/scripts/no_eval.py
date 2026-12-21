"""Neural-operator evaluation + diagnostics layer (formulation-agnostic).

Vendor this next to the agent's FNO `model.py`. It does NOT define the FNO — the
agent writes the operator and training loop however `fno.md` guides. That split is
deliberate: the recorded A/B (notes/2026-05-26... scaffold-anchoring) shows that
vendoring the model/loss *anchors* the agent to the default formulation and hurt
the flagship case (test nRMSE 0.0524 vendored vs 0.0314 markdown-only). So this
layer only EVALUATES — it computes the metrics the FNO doctor reads and runs the
doctor.

Thin contract (what the workspace must provide):
  REQUIRED (the harness contract, already needed):
    - model.py: load_model() -> model ; predict(model, X) -> Y_pred  (original
      field space, the free-running rollout). X_test.npy / Y_test.npy present.
  OPTIONAL (unlock the richer, FNO-specific diagnoses):
    - model.py: single_step_predict(model, X_test, Y_test) -> Y_pred_tf
        Teacher-forced one-step predictions aligned with Y_test (feed the TRUE
        preceding frames at every step). Enables the single-step-vs-rollout
        autoregressive-instability check.
    - loss_history.json: list of per-epoch mean training losses. Enables the
        first-epoch divergence check.

The rollout *mechanics* (window size, time axis, stepping) live in the agent's
code — this layer owns only the metric computation and the doctor wiring.

Usage (run from the workspace, after training):
    python no_eval.py --workspace . --threshold <case_nrmse_threshold> \
        --spatial-axes 1            # which array axes are spatial (for the FFT)
    # exit 0 = advisory only; exit 2 = passthrough hard gate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def _load_no_doctor():
    """Import the FNO doctor (vendored beside this file, or repo-canonical)."""
    try:
        import no_doctor
        return no_doctor
    except Exception:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "skills" / "neural-operator" / "scripts"
        if (cand / "no_doctor.py").exists():
            sys.path.insert(0, str(cand))
            # no_doctor itself finds the shared metric_doctor core
            import no_doctor
            return no_doctor
    raise ImportError("no_doctor not found (skills/neural-operator/scripts)")


# ---------------------------------------------------------------------------
# Metric computations (numpy; formulation-agnostic)
# ---------------------------------------------------------------------------

def field_nrmse(y_true, y_pred):
    """nRMSE over the whole field (flattened): RMSE / std(y_true)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    std = float(np.std(yt))
    if std < 1e-12:
        return 0.0 if rmse < 1e-12 else float("inf")
    return rmse / std


def high_freq_error_frac(resid, spatial_axes):
    """Fraction of the residual's spectral energy in the upper half of spatial
    frequencies. The signature failure mode of an FNO is mode truncation smearing
    sharp features — the un-resolved content shows up as high-frequency residual.

    rfftn over the spatial axes; a spectral bin is "high" if its normalized
    frequency on ANY spatial axis exceeds 0.5 of Nyquist.
    """
    r = np.asarray(resid, dtype=float)
    axes = tuple(int(a) for a in spatial_axes)
    if not axes:
        return float("nan")
    power = np.abs(np.fft.rfftn(r, axes=axes)) ** 2
    last = axes[-1]
    high = np.zeros(power.shape, dtype=bool)
    for ax in axes:
        n = r.shape[ax]
        f = np.fft.rfftfreq(n) if ax == last else np.fft.fftfreq(n)
        fn = np.abs(f) / 0.5                       # 0..1 in units of Nyquist
        shape = [1] * power.ndim
        shape[ax] = fn.shape[0]
        high = high | (fn.reshape(shape) > 0.5)
    total = float(power.sum())
    return float(power[high].sum() / total) if total > 0 else float("nan")


def first_epoch_loss_ratio(loss_history):
    """Early-training divergence signal: max loss over the first ~20% of recorded
    losses, divided by the first loss. > 1 means the loss rose early (bad init /
    unnormalized inputs / too-large spectral init)."""
    h = [float(x) for x in loss_history
         if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if len(h) < 2 or h[0] <= 0:
        return float("nan")
    k = max(2, math.ceil(0.2 * len(h)))
    return max(h[:k]) / h[0]


def grad_norm(predict_fn, model, X_sample):
    """‖∇x predict‖ at one test input (passthrough/differentiability corroboration).
    Returns {'ok','norm'}; jax-optional."""
    try:
        import jax
        import jax.numpy as jnp
        x = jnp.asarray(np.asarray(X_sample, dtype=float))
        g = jax.grad(lambda x: jnp.sum(predict_fn(model, x[None, ...]) ** 2))(x)
        return {"ok": bool(np.all(np.isfinite(np.asarray(g)))),
                "norm": float(jnp.linalg.norm(g))}
    except Exception as e:  # noqa: BLE001
        return {"ok": None, "norm": None, "error": str(e)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def compute_metrics(workspace, model_mod, spatial_axes):
    """Compute the FNO metric panel from the workspace artifacts + model module."""
    ws = Path(workspace)
    X_test = np.load(ws / "X_test.npy")
    Y_test = np.load(ws / "Y_test.npy")

    model = model_mod.load_model()
    Y_pred = np.asarray(model_mod.predict(model, X_test))   # free-running rollout
    if Y_pred.shape != Y_test.shape:
        raise ValueError(f"predict() shape {Y_pred.shape} != Y_test {Y_test.shape}")

    metrics = {"nrmse": field_nrmse(Y_test, Y_pred), "n_test": int(X_test.shape[0])}

    resid = np.asarray(Y_pred, dtype=float) - np.asarray(Y_test, dtype=float)
    hf = high_freq_error_frac(resid, spatial_axes)
    if math.isfinite(hf):
        metrics["high_freq_error_frac"] = hf

    g = grad_norm(model_mod.predict, model, X_test[0])
    if g.get("ok") is not None:
        metrics["gradient_ok"] = g["ok"]
    if g.get("norm") is not None:
        metrics["gradient_norm"] = g["norm"]

    # optional: single-step (teacher-forced) vs rollout -> instability
    if hasattr(model_mod, "single_step_predict"):
        Y_tf = np.asarray(model_mod.single_step_predict(model, X_test, Y_test))
        if Y_tf.shape == Y_test.shape:
            metrics["single_step_nrmse"] = field_nrmse(Y_test, Y_tf)
            metrics["rollout_nrmse"] = metrics["nrmse"]   # the free-running rollout

    # optional: first-epoch loss divergence
    lh_path = ws / "loss_history.json"
    if lh_path.exists():
        try:
            ratio = first_epoch_loss_ratio(json.loads(lh_path.read_text()))
            if math.isfinite(ratio):
                metrics["first_epoch_loss_ratio"] = ratio
        except Exception:
            pass

    return metrics


def evaluate(workspace, *, threshold=None, spatial_axes=(1,), quiet=False):
    no_doctor = _load_no_doctor()
    ws = Path(workspace)
    sys.path.insert(0, str(ws.resolve()))
    import model as model_mod

    metrics = compute_metrics(ws, model_mod, spatial_axes)
    report = no_doctor.diagnose_no(metrics, threshold=threshold)

    if not quiet:
        print(no_doctor.render_text(report))
    (ws / "no_eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    (ws / "no_doctor_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="Neural-operator eval + FNO doctor.")
    ap.add_argument("--workspace", default=".",
                    help="Dir with model.py + X_test.npy/Y_test.npy (default cwd).")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Case pass nRMSE threshold (feeds the doctor).")
    ap.add_argument("--spatial-axes", default="1",
                    help="Comma-separated array axes that are spatial, for the FFT "
                         "(e.g. '1' for 1D fields, '1,2' for 2D). Default '1'.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    spatial_axes = tuple(int(a) for a in str(args.spatial_axes).split(",") if a != "")
    report = evaluate(args.workspace, threshold=args.threshold,
                      spatial_axes=spatial_axes, quiet=args.quiet)
    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
