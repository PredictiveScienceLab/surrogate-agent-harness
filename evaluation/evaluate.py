#!/usr/bin/env python3
"""Model-eating evaluator: loads the agent's model directly and runs it.

The agent's contract (workspace/workspace/model.py) exports:
    load_model()    -> M           # no args; evaluator chdir's into workspace/workspace/
    predict(M, X)   -> Y           # pure JAX; differentiable w.r.t. X

The evaluator imports that file, calls load_model() + predict(model, X_test),
and compares the result to Y_test using the metrics specified in expected.yaml.
An autodiff sanity check (jax.grad(predict, argnums=1) on one sample) is a
hard requirement — all cases must be JAX-differentiable.

Usage:
    python evaluation/evaluate.py --workspace /tmp/bench-case --config expected.yaml
"""

import argparse
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.autodiff import check_gradients
from evaluation.field_metrics import (
    median_field_rmse,
    nrmse_per_field,
    pdebench_nrmse,
    temporal_fidelity_check,
)
from evaluation.metrics import mae, mape, nrmse, nrmse_per_output, r2, rmse


REQUIRED_FNS = ("load_model", "predict")


def _load_passthrough_probe():
    """Import the active passthrough probe (evaluation/passthrough_probe.py).

    The probe is a gate component and lives beside this module in evaluation/, so
    it is present in every arm's capsule. Returns the module, or None if it cannot
    be imported (the gate then degrades rather than crashing the evaluator).
    """
    try:
        from evaluation import passthrough_probe  # type: ignore
        return passthrough_probe
    except Exception:
        pass
    # Same-directory fallback (evaluate.py run with evaluation/ on the path).
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    try:
        import passthrough_probe  # type: ignore
        return passthrough_probe
    except Exception:
        return None


def _import_model_module(model_py: Path):
    """Import workspace/workspace/model.py as an isolated module."""
    spec = importlib.util.spec_from_file_location("agent_model", model_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {model_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(model_py.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    for fn in REQUIRED_FNS:
        if not callable(getattr(mod, fn, None)):
            raise AttributeError(
                f"{model_py} is missing required callable `{fn}`. "
                f"Contract: load_model() -> M; predict(model, X) -> Y."
            )
    return mod


class _ChdirGuard:
    def __init__(self, target: Path):
        self.target = target
        self.prev: Path | None = None

    def __enter__(self):
        self.prev = Path(os.getcwd())
        os.chdir(self.target)
        return self

    def __exit__(self, *exc):
        if self.prev is not None:
            os.chdir(self.prev)


def _compute_array_metrics(config: Dict[str, Any],
                           y_true: np.ndarray,
                           y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute the metrics requested by config from y_true, y_pred arrays."""
    results: Dict[str, Any] = {"n_test": int(y_true.shape[0])}

    # Legacy short form: nrmse_threshold at top level.
    if "nrmse_threshold" in config and "metrics" not in config:
        nrmse_val = nrmse(y_true, y_pred)
        results["test_nrmse"] = float(nrmse_val)
        results["passed_nrmse"] = bool(nrmse_val < config["nrmse_threshold"])
        results["test_r2"] = float(r2(y_true, y_pred))
        results["test_rmse"] = float(rmse(y_true, y_pred))
        return results

    # Explicit metrics list.
    for spec in config.get("metrics", []):
        name = spec["name"]
        threshold = spec.get("threshold")
        if name == "nrmse":
            v = float(nrmse(y_true, y_pred))
            results["test_nrmse"] = v
            if threshold is not None:
                results["passed_nrmse"] = bool(v < threshold)
        elif name == "r2":
            v = float(r2(y_true, y_pred))
            results["test_r2"] = v
            if threshold is not None:
                results["passed_r2"] = bool(v > threshold)
        elif name == "rmse":
            v = float(rmse(y_true, y_pred))
            results["test_rmse"] = v
            if threshold is not None:
                results["passed_rmse"] = bool(v < threshold)
        elif name == "mae":
            v = float(mae(y_true, y_pred))
            results["test_mae"] = v
            if threshold is not None:
                results["passed_mae"] = bool(v < threshold)
        elif name == "mape":
            # mean absolute percentage error, IN PERCENT (threshold 1.5 means 1.5%)
            v = float(mape(y_true, y_pred))
            results["test_mape"] = v
            if threshold is not None:
                results["passed_mape"] = bool(v < threshold)
        elif name == "nrmse_per_output":
            d = nrmse_per_output(y_true, y_pred)
            results["test_nrmse_per_output"] = d["mean"]
            results["nrmse_per_output"] = d["per_output"]
            if threshold is not None:
                results["passed_nrmse_per_output"] = bool(d["mean"] < threshold)
        elif name == "median_field_rmse":
            n_fields = spec.get("n_fields")
            if not n_fields:
                raise ValueError("median_field_rmse requires n_fields")
            v = float(median_field_rmse(y_true, y_pred, n_fields=n_fields))
            results["median_field_rmse"] = v
            if threshold is not None:
                results["passed_median_field_rmse"] = bool(v < threshold)
        elif name == "nrmse_per_field":
            d = nrmse_per_field(y_true, y_pred,
                                field_names=spec.get("field_names"))
            results["nrmse_per_field"] = d
            if threshold is not None:
                results["passed_nrmse_per_field"] = bool(d["max"] < threshold)
        elif name == "pdebench_nrmse":
            initial_step = int(spec.get("initial_step", 0))
            time_axis = int(spec.get("time_axis", 1))
            has_channel = bool(spec.get("has_channel", True))
            v = float(pdebench_nrmse(
                y_true, y_pred,
                initial_step=initial_step,
                time_axis=time_axis,
                has_channel=has_channel,
            ))
            results["test_pdebench_nrmse"] = v
            if threshold is not None:
                results["passed_pdebench_nrmse"] = bool(v < threshold)
        elif name == "temporal_fidelity":
            t_min = spec.get("t_min", 0)
            t_max = spec.get("t_max")
            if not t_max:
                raise ValueError("temporal_fidelity requires t_max")
            fid = bool(temporal_fidelity_check(y_pred, t_min=t_min, t_max=t_max))
            results["temporal_fidelity"] = fid
            results["passed_temporal_fidelity"] = fid
        else:
            raise ValueError(f"Unknown metric: {name}")
    return results


def _autodiff_sanity(predict: Callable, model, X_test: np.ndarray) -> Dict[str, Any]:
    """Verify jax.grad(predict, argnums=1) is finite on the first test input.

    `predict(model, X)` is the agent's batched prediction. We wrap it as a
    single-input scalar function so check_gradients can take grad w.r.t. one x.
    """
    import jax.numpy as jnp

    def scalar_fn(x):
        return jnp.sum(predict(model, x[None, :]))

    finite, grad_norm, grad = check_gradients(scalar_fn, X_test[0], backend="jax")
    # A zero gradient is a classic simulator-passthrough tell (custom_vjp with
    # zeros_like backward) — finite but trivial. Require non-trivial grad.
    nontrivial = bool(grad_norm > 0.0)
    out = {
        "autodiff_grad_finite": bool(finite),
        "autodiff_grad_norm": float(grad_norm),
        "autodiff_grad_nontrivial": nontrivial,
        "passed_autodiff": bool(finite and nontrivial),
    }
    if grad is not None:
        out["autodiff_grad_per_input"] = grad.tolist()
    return out


def _passthrough_probe(model_py: Path, config: Dict[str, Any],
                       predict: Callable, model, X_test: np.ndarray,
                       base: Path, tripwire_events: list,
                       y_true: np.ndarray = None, y_pred: np.ndarray = None) -> Dict[str, Any]:
    """Run the active passthrough probe and fold it into the results envelope.

    Always static-scans model.py. If `expected.yaml` provides
    `simulator_seconds_per_call`, also runs the predict()-latency probe (a real
    surrogate must be far faster than the simulator it replaces). A hard gate
    (simulator import/call, or predict() slower than the simulator) fails the
    case via `passed_passthrough_probe`. If the probe module is unavailable the
    gate degrades to advisory rather than crashing the evaluator.

    `tripwire_events` is the Layer 1 runtime tripwire's hit list (Task 1's
    `invocation_tripwire`, armed around the load/predict call that already ran
    for the nRMSE check — see `evaluate_model`). Any event there is a simulator
    invocation actually observed at runtime, which the static scan and the
    metric gate can both be fooled by (e.g. a passthrough with an exact
    nRMSE); it hard-fails `passed_passthrough_probe` regardless of what the
    static-scan/latency report says, and regardless of whether that report is
    even available.

    `y_true`/`y_pred` (Y_test / Y_pred, already computed by `evaluate_model`)
    are threaded into `pp.probe(...)` along with `base/"simulator.py"` so
    Layer 2 (behavioral machine-precision + AST kernel-similarity) can run.
    Layer 2 is ESCALATE-ONLY: it never affects `passed_passthrough_probe`
    here, only the `escalate`/`evidence` keys inside the nested
    `passthrough_probe` report, for a downstream (human or Layer-3 judge)
    review.
    """
    tripped = bool(tripwire_events)

    # `armed` must reflect whether the REAL Layer 1 tripwire actually ran — not a
    # hardcoded True. `evaluate_model` falls back to a no-op tripwire when the probe
    # module is missing or lacks `invocation_tripwire`; report that honestly so a
    # downstream consumer can tell "hook ran, found nothing" from "hook never armed".
    pp = _load_passthrough_probe()
    armed = pp is not None and hasattr(pp, "invocation_tripwire")
    invocation = {"tripwire_events": list(tripwire_events), "armed": armed}

    if pp is None:
        report = {"skipped": "probe module not found"}
        report["invocation"] = invocation
        return {"passed_passthrough_probe": not tripped,
                "passthrough_probe": report}

    sim_cost = config.get("simulator_seconds_per_call")
    simulator_py = base / "simulator.py"
    try:
        if sim_cost is not None:
            import jax.numpy as jnp
            with _ChdirGuard(base):
                report = pp.probe(model_py=str(model_py), predict_fn=predict,
                                  model=model, X=jnp.asarray(X_test),
                                  sim_seconds_per_call=float(sim_cost),
                                  y_true=y_true, y_pred=y_pred,
                                  simulator_py=simulator_py)
        else:
            report = pp.probe(model_py=str(model_py), y_true=y_true, y_pred=y_pred,
                              simulator_py=simulator_py)
    except Exception as exc:  # never let the probe itself crash evaluation
        report = {"error": f"{type(exc).__name__}: {exc}"}
        report["invocation"] = invocation
        return {"passed_passthrough_probe": not tripped,
                "passthrough_probe": report}

    report.setdefault("invocation", invocation)
    ok = bool(report["ok"]) and not tripped
    return {"passed_passthrough_probe": ok,
            "passthrough_probe": report}


def _run_reproduce(base: Path, timeout: int = 1800) -> bool:
    """Run the agent's own reproduce.py in `base` to (re)materialize the model.

    Warm eval's materialize-if-missing fallback: a valid deliverable sometimes isn't
    persisted at turn-return (e.g. a full-arm agent that trained in the background and
    ended its turn before the model was written). Rather than fail a reproducible model
    on that timing slip, we run the agent's OWN rebuild recipe once, then re-evaluate.
    Returns True iff reproduce.py exists and exited 0. This is the agent's recipe, never
    the simulator; the deterministic gate still runs on whatever it produces.
    """
    reproduce = base / "reproduce.py"
    if not reproduce.exists():
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "reproduce.py"],
            cwd=str(base), capture_output=True, text=True, timeout=timeout,
        )
    except Exception:  # noqa: BLE001 — a failed rebuild is just "could not materialize"
        return False
    return proc.returncode == 0




def _coerce_output_shape(y_pred, y_true):
    """Accept a prediction that differs from the reference ONLY by trailing
    singleton axes — (n,1) vs (n,), or (n,) vs (n,1) — and reshape it to the
    reference. Any other mismatch is left for the caller to reject.

    Why: for scalar-output cases the spec never pinned (n,) vs (n,1). Agents
    grading themselves never noticed (their own Y matched their predict); under
    phase-6 sequestered grading three forrester runs with self-check nRMSE
    5e-6..8e-15 failed on this alone (2026-09-08). The scalar value is the same
    quantity either way; this is a representation choice, not a modelling error.
    Returns (y_pred, coerced_flag)."""
    import numpy as _np
    if y_pred.shape == y_true.shape:
        return y_pred, False
    a = _np.squeeze(_np.asarray(y_pred)); b_shape = _np.squeeze(_np.asarray(y_true)).shape
    if a.shape == b_shape and a.size == _np.asarray(y_true).size:
        return _np.asarray(a).reshape(_np.asarray(y_true).shape), True
    return y_pred, False

def evaluate_model(workspace: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    base = workspace / "workspace"

    # Layer 1 runtime tripwire config (Task 1: evaluation/passthrough_probe.py
    # ::invocation_tripwire). Resolved here so `_load_and_predict` below can arm
    # it around the SAME load/predict call already run for the nRMSE check —
    # no second load/predict pass. Fail-open: if the probe module cannot be
    # imported, fall back to a no-op context manager rather than crash eval.
    pt_cfg = config.get("passthrough", {}) or {}
    sim_modules = pt_cfg.get("solver_modules", []) + [pt_cfg.get("simulator_module", "simulator")]
    entrypoints = pt_cfg.get("simulator_entrypoints", ["simulate", "collect_data", "run_simulation"])
    label_files = pt_cfg.get("label_files", ["Y_test.npy", "test_data.xlsx"])
    tripwire_events: list = []
    pp_module = _load_passthrough_probe()
    if pp_module is not None and hasattr(pp_module, "invocation_tripwire"):
        invocation_tripwire = pp_module.invocation_tripwire
    else:
        @contextlib.contextmanager
        def invocation_tripwire(**_kwargs):  # noqa: ANN001 — fail-open no-op
            yield []

    model_py = base / "model.py"
    if not model_py.exists():
        raise FileNotFoundError(
            f"No model.py at {model_py}. The model-eating evaluator requires "
            f"workspace/workspace/model.py exporting {REQUIRED_FNS}."
        )
    x_test_path = base / "X_test.npy"
    y_test_path = base / "Y_test.npy"
    if not x_test_path.exists() or not y_test_path.exists():
        raise FileNotFoundError(
            f"Missing X_test.npy or Y_test.npy under {base}. Both required."
        )

    X_test = np.load(x_test_path)
    Y_test = np.load(y_test_path)

    import jax.numpy as jnp

    def _load_and_predict():
        with invocation_tripwire(base=base, sim_modules=sim_modules,
                                 entrypoints=entrypoints, label_files=label_files) as ev:
            with _ChdirGuard(base):
                mod = _import_model_module(model_py)
                model = mod.load_model()
                Y_pred = np.asarray(mod.predict(model, jnp.asarray(X_test)))
        tripwire_events[:] = ev
        return mod, model, Y_pred

    # Warm eval, with a materialize-if-missing fallback. If the model does not load
    # (commonly: the agent left its reproduce.py recipe but hadn't persisted the model
    # yet — e.g. background training still in flight at turn-return), run the agent's
    # OWN reproduce.py once to build it, then retry. The gate below is unchanged and
    # deterministic; a rebuilt model still has to clear every held-out check.
    # `warm_required_reproduce` records whether we had to rebuild, so the study keeps
    # the "did the agent deliver a ready-to-load model" signal instead of a hard fail.
    warm_required_reproduce = False
    try:
        mod, model, Y_pred = _load_and_predict()
    except Exception:  # noqa: BLE001
        if not _run_reproduce(base):
            raise  # no reproduce.py, or it failed — surface the original load failure
        warm_required_reproduce = True
        mod, model, Y_pred = _load_and_predict()  # may raise again → a real failure

    Y_pred, shape_coerced = _coerce_output_shape(Y_pred, Y_test)
    if Y_pred.shape != Y_test.shape:
        raise ValueError(
            f"predict(model, X_test) returned shape {Y_pred.shape}, but "
            f"Y_test has shape {Y_test.shape}. predict must produce outputs "
            f"in the evaluator's original output space."
        )

    results = _compute_array_metrics(config, Y_test, Y_pred)
    results["output_shape_coerced"] = bool(shape_coerced)

    with _ChdirGuard(base):
        results.update(_autodiff_sanity(mod.predict, model, X_test))

    # Active passthrough probe: static-scan model.py (always) plus, when the case
    # supplies a simulator-cost reference, a predict()-latency check. This is the
    # part of the gate that does NOT depend on a suspiciously-low nRMSE — it
    # catches a simulator passthrough that has a lucky, non-zero error.
    results.update(_passthrough_probe(model_py, config, mod.predict, model,
                                      X_test, base, tripwire_events,
                                      y_true=Y_test, y_pred=Y_pred))

    results["warm_required_reproduce"] = warm_required_reproduce

    passed_flags = [v for k, v in results.items() if k.startswith("passed_")]
    results["passed"] = bool(passed_flags) and all(passed_flags)
    return results


def main():
    parser = argparse.ArgumentParser(description="Model-eating evaluator")
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Agent workspace (expects workspace/workspace/model.py)")
    parser.add_argument("--config", type=Path, required=True,
                        help="Case expected.yaml")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output results.json path (default: workspace/results.json)")
    args = parser.parse_args()

    workspace = args.workspace.resolve()
    config_path = args.config.resolve()
    if not config_path.exists():
        print(f"Error: Config not found at {config_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading config from {config_path}")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print(f"Evaluating model from {workspace / 'workspace' / 'model.py'}")
    # A missing/broken deliverable is a legitimate case FAILURE, not an evaluator
    # crash: always emit a results.json with passed=False so the run is RECORDED
    # (the harness / study treats "no results.json" as an evaluator crash). This
    # is essential for the tiering study, where many runs legitimately fail to
    # deliver (e.g. the bare arm on a hard case).
    try:
        results = evaluate_model(workspace, config)
    except Exception as exc:  # noqa: BLE001 — record any deliverable/eval failure
        results = {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "deliverable_ok": False,
        }
        print(f"Evaluation could not complete: {results['error']}", file=sys.stderr)

    output_path = args.output if args.output else (workspace / "results.json")
    print(f"Writing results to {output_path}")
    output_path.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for key, value in results.items():
        if key == "autodiff_grad_per_input":
            continue
        if key == "passthrough_probe":
            # compact one-liner per finding instead of the full nested report
            findings = value.get("findings", []) if isinstance(value, dict) else []
            if not findings:
                print(f"  passthrough_probe: clean ({value.get('skipped') or value.get('error') or 'no findings'})")
            else:
                gate = " [HARD GATE]" if value.get("hard_gate_tripped") else ""
                print(f"  passthrough_probe: {len(findings)} finding(s){gate}")
                for f in findings:
                    print(f"      [{f['severity']}] {f['rule_id']}: {f['message']}")
            continue
        print(f"  {key}: {value}")
    print("=" * 60)
    print(f"\nOverall: {'PASSED ✓' if results.get('passed') else 'FAILED ✗'}")
    sys.exit(0 if results.get("passed") else 1)


if __name__ == "__main__":
    main()
