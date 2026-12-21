"""Deploy-time smoke test — load model.py the way the harness will, from a scratch
CWD, and confirm load_model()+predict() actually run and return a sane array.

Motivation (the phase-3 lesson): every real end-to-end build broke not in *modeling*
but in *loading the model* in a realistic workspace. Two concrete bugs that 130+ green
unit tests missed, both caught only by a live build:

  * heat-field — the DR-generated `decode.py`'s `from pca import ...` was shadowed by the
    saved-model `pca/` DIRECTORY (a namespace package, cached in sys.modules) → broke
    decode for ANY reduced-field surrogate.
  * multifield — each field's `decode.py` collided in sys.modules under the same name.

Both are *import/deploy-time* faults, invisible until something loads `model.py` from a
CWD that is not the run dir, with the saved-model dirs present. The evaluator does exactly
that — but only at grading time, when it is too late to re-plan. This module lets the
AGENT run the same load sequence BEFORE declaring a build done.

What it does (mirrors `evaluation/evaluate.py` precisely):
  1. import model.py as an isolated module (`spec_from_file_location`, parent on sys.path),
  2. chdir into the workspace dir (load_model/predict resolve relative paths from there),
  3. call load_model(), then predict(model, X) on a tiny slice,
  4. assert the output is finite and has one row per input,
  5. (optional) confirm predict is differentiable w.r.t. X via jax.grad.

It is deliberately run from an ARBITRARY cwd (the point is to reproduce the shadowing /
collision a run-dir-relative import would hide). It does NOT check correctness — that is
the harness's job; a smoke test only proves the thing loads and produces a real array.

Doctrine matches the metric doctor / passthrough probe:
  * Reuse the shared finding schema + report envelope (make_finding / build_report).
  * HARD GATES are reserved for near-certain "the deliverable is broken" faults: import
    failure, a missing/raising contract function, a non-finite or wrong-shaped output.
  * Advisory for softer signals (non-differentiable predict, unless --require-grad).

Library:
    from deploy_smoke_test import smoke_test
    report = smoke_test("workspace/workspace/model.py", x_path="workspace/workspace/X_test.npy")
    if report["hard_gate_tripped"]: ...   # the deliverable will not load/run as-is

CLI:
    python deploy_smoke_test.py --model workspace/workspace/model.py --x X_test.npy
    python deploy_smoke_test.py --model .../model.py --in-dim 5 --check-grad
    # exit 0 = clean / advisory only; exit 2 = a hard gate tripped.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

# --- reuse the shared finding schema + envelope (mirror passthrough_probe) ------
try:  # package / in-place
    from .metric_doctor import make_finding, build_report, load_thresholds  # type: ignore
except Exception:  # vendored / standalone
    def _load_core():
        try:
            import metric_doctor as core  # type: ignore
            return core
        except Exception:
            pass
        here = Path(__file__).resolve()
        for cand in [here.parent] + [p / "skills" / "surrogate-shared" / "diagnostics"
                                     for p in here.parents]:
            if (cand / "metric_doctor.py").exists():
                sys.path.insert(0, str(cand))
                import metric_doctor as core  # type: ignore
                return core
        raise ImportError("shared metric_doctor core not found (skills/surrogate-shared/diagnostics)")

    _core = _load_core()
    make_finding = _core.make_finding
    build_report = _core.build_report
    load_thresholds = _core.load_thresholds


REQUIRED_FNS = ("load_model", "predict")


# ---------------------------------------------------------------------------
# Load the model module exactly as evaluation/evaluate.py does.
# ---------------------------------------------------------------------------

def _import_model_module(model_py: Path):
    """Import workspace/model.py as an isolated module, evaluator-style.

    Same sequence as evaluate._import_model_module: a unique spec name + the
    model's parent dir transiently on sys.path during exec only. Raises on import
    failure or a missing contract function so the caller can classify it.
    """
    spec = importlib.util.spec_from_file_location("smoke_agent_model", model_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create an import spec for {model_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(model_py.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    missing = [fn for fn in REQUIRED_FNS if not callable(getattr(mod, fn, None))]
    if missing:
        raise AttributeError(
            f"{model_py} is missing required callable(s) {missing}. "
            "Contract: load_model() -> M; predict(model, X) -> Y."
        )
    return mod


def _make_X(x_path, in_dim, n):
    """A tiny input batch to probe predict with.

    Prefer a real X (first `n` rows of X_test); else synthesize (n, in_dim) from a
    fixed seed. We only check predict RUNS and returns a finite, correctly-shaped
    array — not that it is correct — so any in-distribution-ish input will do.
    """
    import numpy as np
    if x_path is not None:
        X = np.load(x_path)
        if X.ndim == 1:
            X = X[:, None]
        return np.asarray(X[: max(1, n)], dtype=float)
    if in_dim is not None:
        rng = np.random.default_rng(0)
        return rng.standard_normal((max(1, n), int(in_dim)))
    raise ValueError("need either x_path or in_dim to build a probe input for predict()")


# ---------------------------------------------------------------------------
# The smoke test
# ---------------------------------------------------------------------------

def smoke_test(model_py, *, x_path=None, in_dim=None, n=4,
               check_grad=False, require_grad=False, thresholds=None):
    """Load + run model.py the way the harness will; return a doctor-shaped report.

    Parameters
    ----------
    model_py : path to the workspace model.py (the harness deliverable).
    x_path   : optional .npy of inputs; first `n` rows are used to call predict.
    in_dim   : input dimension to synthesize a probe batch when x_path is absent.
    n        : number of rows to probe with.
    check_grad   : also try jax.grad(sum(predict)) w.r.t. X.
    require_grad : make a failed/zero gradient a HARD gate (else advisory).

    Hard gate (ok=False) iff the deliverable cannot load or produce a sane array:
    import error, missing/raising contract fn, non-finite output, wrong leading dim
    (or a failed gradient when require_grad).
    """
    thresholds = thresholds or load_thresholds()
    model_py = Path(model_py).resolve()
    findings = []
    positives = []
    metrics = {"model_py": str(model_py)}

    if not model_py.exists():
        findings.append(make_finding(
            "smoke_missing_model", "critical",
            f"no model.py at {model_py} — there is no deliverable to load.",
            "Copy the canonical workspace_model.py to workspace/model.py (set FIELDS) before evaluating.",
            confidence=0.99, hard_gate=True,
            next_action="create workspace/model.py (the harness deliverable)",
        ))
        return build_report(findings, positives, metrics_seen=metrics)

    # --- 1. import (this is where the namespace-shadow / sys.modules bugs surface) ---
    # We do NOT chdir for the import: importing from an arbitrary CWD is the whole
    # point — it reproduces the `pca/`-dir shadow that a run-dir-relative import hides.
    try:
        mod = _import_model_module(model_py)
    except AttributeError as exc:  # contract violation (missing fn)
        findings.append(make_finding(
            "smoke_contract_missing", "critical", str(exc),
            "Expose load_model() and predict(model, X) at module top level.",
            confidence=0.97, hard_gate=True,
            next_action="add the missing load_model/predict function",
        ))
        return build_report(findings, positives, metrics_seen=metrics)
    except Exception as exc:  # noqa: BLE001 — any import-time failure
        findings.append(make_finding(
            "smoke_import_error", "critical",
            f"import of {model_py.name} failed: {type(exc).__name__}: {exc}. This is a "
            "DEPLOY-time failure the harness would hit at grading — the model never loads.",
            "Common causes: a saved-model subdir (e.g. `pca/`, `vae/`) shadowing a "
            "same-named module as a cached namespace package, or two helper modules "
            "loaded under the same sys.modules name. Load by file path with a UNIQUE "
            "spec name and drop the cached shadow (see workspace_model.py / "
            "the PCA_DECODE_TEMPLATE fix). Full traceback:\n" + traceback.format_exc(),
            confidence=0.95, hard_gate=True,
            next_action="fix the import so model.py loads from any CWD",
        ))
        return build_report(findings, positives, metrics_seen=metrics)
    positives.append({"rule_id": "smoke_import_ok",
                      "message": f"{model_py.name} imports cleanly from a scratch CWD."})

    # --- build a probe input -------------------------------------------------
    try:
        import numpy as np
        X = _make_X(x_path, in_dim, n)
        metrics["probe_input_shape"] = list(np.asarray(X).shape)
    except Exception as exc:  # noqa: BLE001
        findings.append(make_finding(
            "smoke_no_input", "high",
            f"could not build a probe input for predict(): {exc}",
            "Pass --x <X_test.npy> or --in-dim <d> so the smoke test can call predict().",
            confidence=0.8, hard_gate=False,
            next_action="provide X_test.npy or the input dimension",
        ))
        return build_report(findings, positives, metrics_seen=metrics)

    # --- 2/3. load_model() + predict(), chdir'd into the workspace (eval-style) ---
    prev = Path(os.getcwd())
    t0 = time.perf_counter()
    try:
        os.chdir(model_py.parent)
        try:
            model = mod.load_model()
        except Exception as exc:  # noqa: BLE001
            findings.append(make_finding(
                "smoke_load_failed", "critical",
                f"load_model() raised {type(exc).__name__}: {exc}. The saved model does "
                "not load from the workspace dir.",
                "Check the saved-model path resolves relative to model.py (not the CWD), "
                "and that all weight/metadata files were written. Full traceback:\n"
                + traceback.format_exc(),
                confidence=0.95, hard_gate=True,
                next_action="fix load_model() so it loads the saved weights",
            ))
            return build_report(findings, positives, metrics_seen=metrics)
        positives.append({"rule_id": "smoke_load_ok",
                          "message": "load_model() returned without error."})

        try:
            import jax.numpy as jnp
            Y = mod.predict(model, jnp.asarray(X))
            Y = np.asarray(Y)
        except Exception as exc:  # noqa: BLE001
            findings.append(make_finding(
                "smoke_predict_failed", "critical",
                f"predict(model, X) raised {type(exc).__name__}: {exc}.",
                "predict() must return Y for a batch X without error. Check the decode / "
                "forward path. Full traceback:\n" + traceback.format_exc(),
                confidence=0.95, hard_gate=True,
                next_action="fix predict() so it returns an array for a batch input",
            ))
            return build_report(findings, positives, metrics_seen=metrics)

        # --- 4. sanity-check the output ------------------------------------
        n_in = int(np.asarray(X).shape[0])
        metrics["predict_output_shape"] = list(Y.shape)
        metrics["predict_seconds"] = round(time.perf_counter() - t0, 4)

        if Y.shape[0] != n_in:
            findings.append(make_finding(
                "smoke_shape_mismatch", "high",
                f"predict() returned leading dim {Y.shape[0]} for {n_in} inputs — the "
                "harness requires one prediction row per input (Y.shape[0] == X.shape[0]).",
                "Return predictions batched over X: Y.shape == (X.shape[0], *field_shape). "
                "A transposed stack or a missing batch axis is the usual cause.",
                confidence=0.85, hard_gate=True,
                next_action="return one prediction row per input row",
            ))
        elif not np.all(np.isfinite(Y)):
            n_bad = int((~np.isfinite(Y)).sum())
            findings.append(make_finding(
                "smoke_nonfinite_output", "critical",
                f"predict() output has {n_bad} non-finite value(s) (nan/inf). The harness "
                "metric would be nan and the build fails even if it 'loads'.",
                "Trace the nan: an untrained/diverged weight, a log/sqrt of a non-positive, "
                "or a decode through an ill-conditioned basis. Fix before evaluating.",
                confidence=0.9, hard_gate=True,
                next_action="eliminate the non-finite values in predict()",
            ))
        else:
            positives.append({
                "rule_id": "smoke_predict_ok",
                "message": (f"predict() returned a finite array of shape {tuple(Y.shape)} "
                            f"for {n_in} inputs."),
            })

        # --- 5. optional differentiability check ---------------------------
        if check_grad:
            _grad_check(mod, X, findings, positives, metrics, require_grad)
    finally:
        os.chdir(prev)

    return build_report(findings, positives, metrics_seen=metrics)


def _grad_check(mod, X, findings, positives, metrics, require_grad):
    """Confirm predict is differentiable w.r.t. X (a contract several cases require)."""
    try:
        import jax
        import jax.numpy as jnp
        model = mod.load_model()

        def _scalar(x):
            return jnp.sum(mod.predict(model, x))

        x0 = jnp.asarray(X, dtype=float)
        g = jax.grad(_scalar)(x0)
        g = jnp.asarray(g)
        gnorm = float(jnp.linalg.norm(g))
        metrics["grad_norm"] = gnorm
        if not bool(jnp.all(jnp.isfinite(g))):
            findings.append(make_finding(
                "smoke_grad_nonfinite", "high" if require_grad else "medium",
                "jax.grad(sum(predict)) w.r.t. X is non-finite — predict() is not cleanly "
                "differentiable.",
                "Remove non-differentiable ops (host callbacks, .item(), data-dependent "
                "Python control flow) from the predict path.",
                confidence=0.7, hard_gate=bool(require_grad),
                next_action="make predict() differentiable w.r.t. X",
            ))
        elif gnorm == 0.0:
            findings.append(make_finding(
                "smoke_grad_zero", "medium",
                "gradient of predict() w.r.t. X is exactly zero — predict may not depend on "
                "X (a constant/degenerate output, or a stop_gradient on the input).",
                "Confirm predict() actually uses X. A zero gradient alongside a low nRMSE "
                "can also indicate a passthrough (see the passthrough probe).",
                confidence=0.6, hard_gate=False,
                next_action="confirm predict() depends on X",
            ))
        else:
            positives.append({
                "rule_id": "smoke_grad_ok",
                "message": f"predict() is differentiable w.r.t. X (‖∇‖={gnorm:.3g}).",
            })
    except Exception as exc:  # noqa: BLE001
        findings.append(make_finding(
            "smoke_grad_failed", "high" if require_grad else "low",
            f"jax.grad over predict() raised {type(exc).__name__}: {exc}.",
            "If the case requires a differentiable surrogate, fix the predict path; "
            "otherwise this is informational.",
            confidence=0.6, hard_gate=bool(require_grad),
            next_action="make predict() differentiable, or confirm the case does not need it",
        ))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_SEV_TAG = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM",
            "low": "LOW", "info": "INFO"}


def render_text(report):
    lines = []
    head = "DEPLOY SMOKE TEST"
    if report["hard_gate_tripped"]:
        head += "  ==> HARD GATE TRIPPED (deliverable will not load/run as-is)"
    elif report["summary"]["finding_count"] == 0:
        head += "  ==> clean"
    lines.append(head)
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

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Deploy-time smoke test: load+run a surrogate model.py the way the "
                    "harness will, before declaring a build done.")
    ap.add_argument("--model", required=True, help="Path to the workspace model.py.")
    ap.add_argument("--x", default=None,
                    help="Path to an .npy of inputs (first --n rows probe predict()).")
    ap.add_argument("--in-dim", type=int, default=None,
                    help="Input dimension to synthesize a probe batch if --x is absent.")
    ap.add_argument("--n", type=int, default=4, help="Rows to probe with (default 4).")
    ap.add_argument("--check-grad", action="store_true",
                    help="Also check predict() is differentiable w.r.t. X.")
    ap.add_argument("--require-grad", action="store_true",
                    help="Make a failed/non-finite gradient a HARD gate (implies --check-grad).")
    ap.add_argument("--thresholds", default=None, help="Override thresholds.yaml path.")
    ap.add_argument("--out", default=None, help="Where to write the JSON report.")
    ap.add_argument("--quiet", action="store_true", help="Suppress the text render.")
    args = ap.parse_args(argv)

    report = smoke_test(
        args.model, x_path=args.x, in_dim=args.in_dim, n=args.n,
        check_grad=args.check_grad or args.require_grad,
        require_grad=args.require_grad,
        thresholds=load_thresholds(args.thresholds))

    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))

    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
