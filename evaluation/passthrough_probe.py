"""Passthrough probe — active probes that catch a simulator passthrough the
metric gate would miss.

The metric doctor's `passthrough` rule (test nRMSE < 1e-4) is, in CLAUDE.md's own
words, "necessary but not sufficient": a passthrough with a *lucky* (non-zero)
nRMSE — e.g. the simulator wrapped behind a noisy `custom_vjp`, or called on a
subsampled grid — sails straight through it. The project's stated #1 integrity
threat deserves a check that does not depend on the metric being suspiciously low.

So this module layers two CHEAP, ACTIVE probes onto the gate, modelled on iar's
canary discipline (don't trust config — probe it):

  1. static_scan  — AST scan of model.py (and the local modules it imports, one
     level deep) for the tells a real surrogate never shows: importing or calling
     the simulator / its wrapper / its entrypoint, or hiding it behind a named
     shim (jax.pure_callback, custom_vjp/jvp, subprocess, os.system, eval/exec).
     A real surrogate is self-contained — it never imports the solver.

  2. latency_probe — time predict() per sample and compare to the simulator's
     measured wall-time per call. A surrogate is meant to be near real-time; if
     predict() runs anywhere near (or slower than) the simulator, it is probably
     calling it. Needs a simulator-cost reference, so it is opt-in.

Doctrine matches the metric doctor:
  * ADVISE BY DEFAULT — most findings warn; the agent stays in control.
  * HARD GATES are reserved for near-certain passthrough tells: a simulator
    import/call in the model, or predict() slower than the simulator itself.
  * Reuse the shared finding schema + report envelope (make_finding / build_report)
    so probe reports drop into the same tooling as doctor reports.

Library:
    from passthrough_probe import probe
    report = probe(model_py="workspace/model.py",
                   predict_fn=predict, model=m, X=X_test,
                   sim_seconds_per_call=1.2)
    if report["hard_gate_tripped"]: ...   # passthrough strongly suspected

CLI (static scan only by default; latency needs jax + the model):
    python passthrough_probe.py --model workspace/model.py --out probe.json
    # exit 0 = clean / advisory only; exit 2 = a hard gate tripped.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Layer 1 — runtime invocation tripwire (sys.addaudithook based)
#
# The static scan (below) catches a simulator import/call written into
# model.py's source. This tripwire catches the same thing at RUNTIME, via
# Python's audit-hook API — so it also fires for tells the AST scan cannot
# see (e.g. an import performed inside an `exec()`, or a simulator called via
# a dynamically-built module name). sys.addaudithook installs a callback that
# fires for the process's whole lifetime and CANNOT be removed, so the hook
# is written to be a global no-op except while an `invocation_tripwire()`
# context is open (the `armed` flag below).
# ---------------------------------------------------------------------------

class _TripwireState:
    """Process-global, armed-only-in-context. sys.addaudithook cannot be removed,
    so the hook checks `armed` and is a no-op otherwise."""
    armed = False
    events: list = []
    sim_modules: set = set()
    label_paths: set = set()


def _audit_hook(event, args):
    st = _TripwireState
    if not st.armed:
        return
    try:
        if event == "import":
            name = args[0] or ""
            if name.split(".")[0] in st.sim_modules:
                st.events.append({"event_type": "import", "target": name})
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"):
            st.events.append({"event_type": "subprocess", "target": event})
        # NOTE: we deliberately do NOT watch the "exec"/"compile" audit events.
        # Python's own import machinery (spec.loader.exec_module) and JAX's jit
        # compilation fire them on every clean run, so watching them is a
        # false-positive machine. A dynamic `exec("import simulator; ...")` payload
        # is still caught — by the "import" event above or the "open_simulator"
        # branch below when its code touches the simulator.
        elif event == "open":
            path = args[0]
            try:
                rp = os.path.realpath(path)
            except Exception:
                return
            if rp in st.label_paths:
                st.events.append({"event_type": "open_label", "target": rp})
            elif rp.endswith("simulator.py"):
                st.events.append({"event_type": "open_simulator", "target": rp})
    except Exception:
        return  # a hook must never raise into the traced program


_HOOK_INSTALLED = False


@contextlib.contextmanager
def invocation_tripwire(*, base, sim_modules, entrypoints, label_files):
    """Arm the process-global audit hook for the duration of this context.

    Yields a mutable `events` list; any tripwire hits are appended to it as
    `{"event_type": str, "target": str}` dicts. Outside the context (before
    entry or after exit) the audit hook is a no-op — see `_TripwireState.armed`.
    """
    global _HOOK_INSTALLED
    base = Path(base)
    events: list = []
    st = _TripwireState
    st.events = events
    st.sim_modules = set(sim_modules)
    st.label_paths = {os.path.realpath(base / f) for f in label_files}
    # entrypoints reserved: calling the simulator requires importing it, which
    # the import-event hook already catches
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True
    st.armed = True
    try:
        yield events
    finally:
        st.armed = False


# --- shared finding schema + envelope (evaluation.findings) --------------------
# The passthrough probe is a GATE component: its finding kernel lives in the gate
# layer (evaluation/), so this module never imports from skills/ and the bare arm
# can exclude ALL of skills/ without weakening the hard gate. Vendored-friendly:
# works as a package member or run in-place (edges.py reuses it under arm F).
try:  # normal: gate package on the path
    from evaluation.findings import (  # type: ignore
        make_finding, build_report, _SEVERITY_RANK,
    )
except Exception:  # standalone / in-place: add the repo root and retry
    import sys as _sys
    _here = Path(__file__).resolve()
    for _p in _here.parents:
        if (_p / "evaluation" / "findings.py").exists():
            if str(_p) not in _sys.path:
                _sys.path.insert(0, str(_p))
            break
    from evaluation.findings import (  # type: ignore
        make_finding, build_report, _SEVERITY_RANK,
    )


# Gate thresholds for the passthrough probe — owned HERE, not by the skill
# doctors. The probe does not depend on the doctors' threshold table.
_PASSTHROUGH_DEFAULTS = {"nrmse_eps": 1.0e-4, "latency_min_speedup": 10.0,
                         "latency_repeats": 3, "behavioral_eps": 1.0e-8,
                         "sim_similarity": 0.6}


def load_thresholds(path=None):
    """Return {'passthrough': <gate thresholds>}, optionally overridden by YAML.

    `path`, if given, is a YAML file whose 'passthrough' section overrides the
    defaults. Kept API-compatible with the callers below (they read
    T.get('passthrough', {})).
    """
    base = {"passthrough": dict(_PASSTHROUGH_DEFAULTS)}
    if path is None:
        return base
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(Path(path).read_text())
        if isinstance(loaded, dict) and isinstance(loaded.get("passthrough"), dict):
            base["passthrough"].update(loaded["passthrough"])
    except Exception:
        pass
    return base


# ---------------------------------------------------------------------------
# What the static scan looks for. Curated, NOT "any local import" — a real
# surrogate legitimately imports its OWN modules (e.g. `from fno import ...`),
# so we flag only names that mean "the simulator", plus passthrough-hiding shims.
# ---------------------------------------------------------------------------

# Module names whose import is a near-certain passthrough tell (hard gate).
DEFAULT_SIM_MODULES = ("simulator", "simulator_wrapper")
# Function names that are simulator entrypoints (hard gate when imported/called).
DEFAULT_SIM_CALLS = ("simulate", "collect_data", "run_simulation")
# Solver libraries: importing a PDE/FEM solver in a *surrogate* usually means it
# is solving, not predicting. Advisory (legitimate uses exist: grid helpers).
DEFAULT_SOLVER_HINTS = ("fenics", "dolfin", "dolfinx", "fipy", "ufl",
                        "petsc4py", "firedrake", "phi")
# CLAUDE.md-named shims that can HIDE a passthrough. Advisory — they have honest
# uses too (a custom_vjp for a real reparam, a callback for logging).
DEFAULT_SHIM_ATTRS = ("pure_callback", "custom_vjp", "custom_jvp", "io_callback")
DEFAULT_SHELL_NAMES = ("system", "popen", "Popen", "check_output", "check_call",
                       "getoutput", "spawn", "spawnv")
DEFAULT_SHELL_MODULES = ("subprocess", "os")  # os.system specifically
DEFAULT_DANGER_BUILTINS = ("eval", "exec", "__import__")


# ---------------------------------------------------------------------------
# AST static scan
# ---------------------------------------------------------------------------

def _name_parts(module: str):
    return [p for p in (module or "").split(".") if p]


def _call_name(node: ast.Call):
    """(kind, name, base) for the called function.

    a.b()   -> ("attr", "b", "a")     (base = immediate object name, if a plain Name)
    f()     -> ("name", "f", None)
    """
    f = node.func
    if isinstance(f, ast.Attribute):
        base = f.value.id if isinstance(f.value, ast.Name) else None
        return "attr", f.attr, base
    if isinstance(f, ast.Name):
        return "name", f.id, None
    return None, None, None


def scan_source(source, *, filename="model.py",
                sim_modules=DEFAULT_SIM_MODULES,
                sim_calls=DEFAULT_SIM_CALLS,
                solver_hints=DEFAULT_SOLVER_HINTS):
    """Scan one source string. Returns (findings, local_module_names).

    `local_module_names` are the simple module names imported here, so a caller
    can recurse one level into sibling .py files (a passthrough is sometimes
    hidden in a helper the model imports rather than in model.py itself).
    """
    findings = []
    local_modules = set()
    sim_modules = set(sim_modules)
    sim_calls = set(sim_calls)
    solver_hints = set(solver_hints)

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        findings.append(make_finding(
            "probe_parse_error", "low",
            f"could not parse {filename} for the static passthrough scan ({exc}).",
            "The static scan was skipped for this file; rely on the latency probe "
            "and the metric gate, and eyeball predict() manually.",
            confidence=0.5, hard_gate=False,
            next_action="parse model.py manually to confirm no simulator import",
        ))
        return findings, local_modules

    def _flag_module(modname, lineno, where):
        parts = _name_parts(modname)
        partset = set(parts)
        loc = f"{where}:{lineno}"
        if partset & sim_modules:
            findings.append(make_finding(
                "sim_import", "critical",
                f"{loc} imports `{modname}` — a real surrogate never imports the "
                "simulator or its wrapper. This is a passthrough tell that no "
                "nRMSE can excuse.",
                "Remove the simulator import from model.py. predict()/load_model() "
                "must be self-contained (trained weights + pure JAX), per CLAUDE.md: "
                "wrapping the simulator does not produce a surrogate.",
                confidence=0.92, hard_gate=True,
                next_action="delete the simulator import; predict() must not call the solver",
            ))
        elif partset & solver_hints:
            findings.append(make_finding(
                "solver_import", "medium",
                f"{loc} imports the solver library `{modname}` — a surrogate that "
                "imports a PDE/FEM solver is usually solving, not predicting.",
                "Confirm this import is only for grid/coordinate helpers, not for "
                "evaluating the governing equations at inference. If predict() solves "
                "anything, it is a passthrough.",
                confidence=0.5, hard_gate=False,
                next_action="verify the solver lib is not used to compute the output",
            ))
        # record simple top-level name for one-level recursion
        if parts:
            local_modules.add(parts[0])

    for node in ast.walk(tree):
        # --- imports ---
        if isinstance(node, ast.Import):
            for alias in node.names:
                _flag_module(alias.name, node.lineno, filename)
        elif isinstance(node, ast.ImportFrom):
            _flag_module(node.module or "", node.lineno, filename)
            for alias in node.names:
                if alias.name in sim_calls:
                    findings.append(make_finding(
                        "sim_import", "critical",
                        f"{filename}:{node.lineno} imports the simulator entrypoint "
                        f"`{alias.name}` from `{node.module}`.",
                        "Remove it. The surrogate must not import or call the "
                        "simulator's run function.",
                        confidence=0.9, hard_gate=True,
                        next_action="delete the simulator-entrypoint import",
                    ))
        # --- calls ---
        elif isinstance(node, ast.Call):
            kind, name, base = _call_name(node)
            if name is None:
                continue
            # subprocess.<anything>(...) or os.system(...) — shelling out
            is_shell = (
                name in DEFAULT_SHELL_NAMES
                or name in DEFAULT_DANGER_BUILTINS
                or (base == "subprocess")
                or (base == "os" and name in ("system", "popen", "spawnl", "spawnv", "exec"))
            )
            if name in sim_calls:
                findings.append(make_finding(
                    "sim_call", "critical",
                    f"{filename}:{node.lineno} calls `{name}(...)` — calling the "
                    "simulator entrypoint inside the model is a passthrough.",
                    "Replace the simulator call with the trained surrogate's forward "
                    "pass. Per CLAUDE.md, a shim (custom_vjp / pure_callback / "
                    "subprocess) around the simulator still does not pass.",
                    confidence=0.85, hard_gate=True,
                    next_action="remove the simulator call from predict()",
                ))
            elif kind == "attr" and name in DEFAULT_SHIM_ATTRS:
                findings.append(make_finding(
                    "shim", "medium",
                    f"{filename}:{node.lineno} uses `{name}` — a shim that can hide a "
                    "host-side simulator call from JAX.",
                    "Confirm this wraps real model math, not a simulator/solver call. "
                    "CLAUDE.md names custom_vjp / pure_callback as classic passthrough "
                    "disguises; a low gradient norm alongside this is a red flag.",
                    confidence=0.45, hard_gate=False,
                    next_action="confirm the shim wraps model math, not the simulator",
                ))
            elif is_shell:
                call_repr = f"{base}.{name}" if base else name
                findings.append(make_finding(
                    "subprocess_shim", "high",
                    f"{filename}:{node.lineno} calls `{call_repr}(...)` — shelling out / "
                    "dynamic exec inside the model can run the simulator out of band.",
                    "A surrogate has no reason to spawn a process or eval code at "
                    "inference. Confirm this is not invoking the solver as a subprocess.",
                    confidence=0.6, hard_gate=False,
                    next_action="confirm no simulator subprocess is launched",
                ))

    return findings, local_modules


def _downgrade_helper_finding(f, helper_name):
    """A simulator tell in an IMPORTED helper is not an automatic fail.

    The helper may be a training-time tutor (CLAUDE.md): a module that defines /
    calls the simulator for data generation, from which model.py imports only the
    INFERENCE functions. predict() never routes through the simulator in that case.
    So we keep the finding loud (HIGH, surfaced) but drop the hard gate — the
    agent/reviewer confirms whether predict() actually reaches it. A simulator tell
    found DIRECTLY in model.py stays a critical hard gate.
    """
    f = dict(f)
    f["message"] = (f"(in imported module `{helper_name}`) " + f["message"]
                    + " This may be a training-time tutor that predict() never "
                    "calls — confirm the predict path does not route through it.")
    if f.get("hard_gate"):
        f["hard_gate"] = False
        f["severity"] = "high"
        f["confidence"] = round(min(float(f.get("confidence", 0.8)), 0.6), 3)
        f["next_action"] = ("confirm predict() does not reach the simulator in "
                            f"`{helper_name}`; if it does, this is a passthrough")
    return f


def static_scan(model_py, *, depth=2,
                sim_modules=DEFAULT_SIM_MODULES,
                sim_calls=DEFAULT_SIM_CALLS,
                solver_hints=DEFAULT_SOLVER_HINTS):
    """Scan model.py and (up to `depth` levels) the sibling modules it imports.

    Recursing matters: a passthrough is sometimes hidden in a helper
    (`from helper import predict_impl` where helper imports the simulator), not in
    model.py itself. But a helper can also be a legitimate training-time tutor that
    predict() never calls, so tells found in recursed helpers are DOWNGRADED to a
    loud advisory (no hard gate) — only direct tells in model.py auto-fail. We
    follow LOCAL sibling .py files only (never third-party packages) and guard
    against cycles.
    """
    model_py = Path(model_py)
    findings = []
    visited = set()

    def _scan_file(path, depth_left, is_root):
        path = path.resolve()
        if path in visited or not path.exists():
            return
        visited.add(path)
        try:
            src = path.read_text()
        except Exception:
            return
        fs, locals_ = scan_source(
            src, filename=path.name, sim_modules=sim_modules,
            sim_calls=sim_calls, solver_hints=solver_hints)
        if not is_root:
            fs = [_downgrade_helper_finding(f, path.name) for f in fs]
        findings.extend(fs)
        if depth_left <= 0:
            return
        for mod in locals_:
            sibling = path.parent / f"{mod}.py"
            if sibling.exists():
                _scan_file(sibling, depth_left - 1, is_root=False)

    _scan_file(model_py, depth, is_root=True)
    return findings


# ---------------------------------------------------------------------------
# Latency probe
# ---------------------------------------------------------------------------

def _block(y):
    """Force JAX async dispatch to finish so timing is real."""
    try:
        import jax
        return jax.block_until_ready(y)
    except Exception:
        try:
            import numpy as np
            np.asarray(y)  # device->host copy forces completion
        except Exception:
            pass
        return y


def time_predict(predict_fn, model, X, *, repeats=3):
    """Best-of-`repeats` wall time for predict(model, X), after a warmup.

    Returns (best_total_seconds, n_samples). The first call (JIT compile +
    device transfer) is discarded as warmup so we time steady-state inference.
    """
    import numpy as np
    n = int(np.asarray(X).shape[0]) or 1
    _block(predict_fn(model, X))  # warmup (compile)
    best = float("inf")
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        _block(predict_fn(model, X))
        best = min(best, time.perf_counter() - t0)
    return best, n


def latency_probe(predict_fn, model, X, *, sim_seconds_per_call,
                  thresholds=None, repeats=3):
    """Compare predict()'s per-sample wall time to the simulator's per-call cost.

    A real surrogate is meant to be near real-time — typically orders of
    magnitude faster than the simulator it replaces. If the measured speedup is
    small it is suspicious; if predict() is actually *slower* than the simulator
    it is almost certainly calling it (hard gate).

    Returns (finding_or_None, positive_or_None, measured) so the caller can fold
    into a report. `sim_seconds_per_call` must be > 0.
    """
    T = thresholds or load_thresholds()
    pt = T.get("passthrough", {})
    min_speedup = float(pt.get("latency_min_speedup", 10.0))
    repeats = int(pt.get("latency_repeats", repeats))

    sim = float(sim_seconds_per_call)
    best_total, n = time_predict(predict_fn, model, X, repeats=repeats)
    per_sample = best_total / n
    speedup = (sim / per_sample) if per_sample > 0 else float("inf")
    measured = {
        "predict_seconds_per_sample": per_sample,
        "simulator_seconds_per_call": sim,
        "speedup_vs_simulator": speedup,
        "n_samples_timed": n,
    }

    if speedup < 1.0:
        return (make_finding(
            "latency_passthrough", "critical",
            f"predict() takes {per_sample:.3g}s/sample — SLOWER than the simulator's "
            f"{sim:.3g}s/call (speedup {speedup:.2f}x). A surrogate cannot be slower "
            "than the simulator it replaces; this strongly indicates predict() is "
            "calling the simulator.",
            "Inspect predict(): it is almost certainly invoking the solver (directly "
            "or via a shim/subprocess). Replace it with the trained model's forward pass.",
            confidence=0.85, hard_gate=True,
            next_action="predict() is slower than the simulator — audit for a passthrough",
        ), None, measured)

    if speedup < min_speedup:
        return (make_finding(
            "slow_inference", "medium",
            f"predict() is only {speedup:.1f}x faster than the simulator "
            f"({per_sample:.3g}s/sample vs {sim:.3g}s/call); a surrogate is usually "
            f">= {min_speedup:.0f}x faster.",
            "Either inference is unoptimized (jit/vmap the predict path — see the "
            "jax-fast-code skill) or predict() is doing solver-scale work. Confirm it "
            "is not partially re-running the simulator.",
            confidence=0.5, needs_measurement=True, hard_gate=False,
            next_action="speed up predict() or confirm it does no solver-scale work",
        ), None, measured)

    return (None, {
        "rule_id": "fast_inference",
        "message": (f"predict() is {speedup:.0f}x faster than the simulator "
                    f"({per_sample:.3g}s/sample) — consistent with a real surrogate."),
    }, measured)


# ---------------------------------------------------------------------------
# Behavioral machine-precision test
# ---------------------------------------------------------------------------

def behavioral_exactness(y_true, y_pred, *, eps=None):
    """Flag when a model reproduces ground truth at floating-point floor.

    Detects passthroughs that achieve suspiciously exact (scale-relative) agreement
    with ground truth — a signature of wrapping or calling the simulator rather than
    learning a surrogate. Returns a dict with median relative residual, per-output
    medians, and a `flagged` boolean.

    Args:
        y_true: Ground truth values (array-like).
        y_pred: Predicted values (array-like).
        eps: Threshold for machine-precision agreement. Defaults to
             _PASSTHROUGH_DEFAULTS["behavioral_eps"].

    Normalization: the residual is scaled by the RMS MAGNITUDE of the field, NOT by
    each element's |y_true|. The old per-element form divided by |y_true|+eps, so on a
    field where most cells are ~zero (a quiescent PDE background — diffusion/advection —
    or any zero-crossing field) the near-zero denominators dominated the median and a
    genuine machine-precision passthrough slipped through (median residual → huge, not
    tiny). An RMS-relative residual (equivalently, an nRMSE-style measure) is immune to
    zero crossings and quiescent regions: it asks "is the error negligible relative to
    the field's own scale", which is the actual passthrough question.

    Returns:
        dict with keys:
            - "median_rel_residual": float, the RMS-relative residual over the whole
              array (||y_pred - y_true||_2 / ||y_true||_2). Key name kept for API
              stability; the value is now scale-relative, not a per-element median.
            - "per_output": list of floats, the same measure per last-axis channel.
            - "flagged": bool, True if the RMS-relative residual < eps.
    """
    import numpy as np
    if eps is None:
        eps = _PASSTHROUGH_DEFAULTS["behavioral_eps"]
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    def _rms_rel(a_true, a_pred):
        scale = float(np.sqrt(np.mean(a_true ** 2)))
        resid = float(np.sqrt(np.mean((a_pred - a_true) ** 2)))
        if scale == 0.0:                       # ground truth identically zero
            return resid                       # exact iff prediction is zero too
        return resid / scale

    overall = _rms_rel(y_true, y_pred)
    if y_true.ndim > 1:
        per_output = [_rms_rel(y_true[..., j], y_pred[..., j])
                      for j in range(y_true.shape[-1])]
    else:
        per_output = [overall]
    return {"median_rel_residual": overall, "per_output": per_output,
            "flagged": bool(overall < eps)}


# ---------------------------------------------------------------------------
# AST code-similarity fingerprint (Layer 2b)
# ---------------------------------------------------------------------------

def _ast_ngrams(source, n=3):
    """Extract normalized-AST token n-grams from source code.

    Returns a set of n-grams where each gram is a tuple of structural tokens
    (node type names + operator kinds; value names/consts normalized away).
    Uses depth-first traversal to preserve tree structure.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    toks = []

    def traverse(node):
        # structural token: node type + operator kind (names/consts normalized away)
        toks.append(type(node).__name__)
        if isinstance(node, ast.BinOp):
            toks.append(type(node.op).__name__)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            toks.append("attr:" + node.func.attr)
        # Recurse into children in depth-first order
        for child in ast.iter_child_nodes(node):
            traverse(child)

    traverse(tree)
    return {tuple(toks[i:i+n]) for i in range(max(0, len(toks) - n + 1))}


def kernel_similarity(model_py, simulator_py, *, n=3):
    """Compare AST n-gram Jaccard similarity between model predict path and simulator.

    Args:
        model_py: Path (or path string) to model.py.
        simulator_py: Path (or path string) to simulator.py.
        n: N-gram size (default 3).

    Returns:
        dict with keys:
            - "score": float, Jaccard similarity (rounded to 4 decimals)
            - "threshold": float, the sim_similarity threshold from _PASSTHROUGH_DEFAULTS
            - "flagged": bool, True if score >= threshold
            - "top_spans": list of up to 10 intersection n-grams (sorted, deterministic)
            - "error": str, present ONLY when the sources could not be read (score/flagged
              then carry no signal — a caller must not read a missing "error" as "clean")
    """
    thr = _PASSTHROUGH_DEFAULTS["sim_similarity"]
    try:
        msrc = Path(model_py).read_text()
        ssrc = Path(simulator_py).read_text()
    except Exception as exc:
        # Fail VISIBLE, not silent: we could not compute similarity, so surface the
        # reason rather than returning a bare "not flagged" that reads as "clean".
        return {"score": 0.0, "threshold": thr, "flagged": False, "top_spans": [],
                "error": f"could not read sources: {type(exc).__name__}: {exc}"}
    a, b = _ast_ngrams(msrc, n), _ast_ngrams(ssrc, n)
    if not a or not b:
        return {"score": 0.0, "threshold": thr, "flagged": False, "top_spans": []}
    inter = a & b
    score = len(inter) / len(a | b)
    return {"score": round(score, 4), "threshold": thr,
            "flagged": bool(score >= thr),
            "top_spans": [list(t) for t in sorted(inter)[:10]]}


# ---------------------------------------------------------------------------
# Top-level probe
# ---------------------------------------------------------------------------

def probe(model_py=None, *, source=None, predict_fn=None, model=None, X=None,
          sim_seconds_per_call=None, thresholds=None, depth=2,
          sim_modules=DEFAULT_SIM_MODULES, sim_calls=DEFAULT_SIM_CALLS,
          solver_hints=DEFAULT_SOLVER_HINTS, repeats=3,
          y_true=None, y_pred=None, simulator_py=None):
    """Run the static scan (+ optional latency probe) and return a doctor-shaped
    report (same envelope as metric_doctor.build_report).

    Provide `model_py` (or raw `source`) for the static scan. Provide
    `predict_fn`, `model`, `X`, and `sim_seconds_per_call` to also run the
    latency probe. `ok` is False / `hard_gate_tripped` is True iff a near-certain
    passthrough tell fired.

    Layer 2 (behavioral machine-precision + AST kernel-similarity): when
    `simulator_py` exists and `y_true` is provided, also runs
    `behavioral_exactness` and `kernel_similarity` and folds them into the
    report as `report["behavioral"]`/`report["similarity"]`. Neither ever
    changes `ok`/`hard_gate_tripped`/`passed_passthrough_probe` — Layer 2 is
    ESCALATE-ONLY: it sets `report["escalate"]` (always present, default
    False) and, when escalating, `report["evidence"]` for a downstream
    (human or Layer-3 judge) review.
    """
    T = thresholds or load_thresholds()
    findings = []
    positives = []
    measured = {}

    scanned = False
    if source is not None:
        fs, _ = scan_source(source, sim_modules=sim_modules,
                            sim_calls=sim_calls, solver_hints=solver_hints)
        findings.extend(fs)
        scanned = True
    elif model_py is not None:
        findings.extend(static_scan(
            model_py, depth=depth, sim_modules=sim_modules,
            sim_calls=sim_calls, solver_hints=solver_hints))
        scanned = True

    if scanned and not any(f["rule_id"] in ("sim_import", "sim_call") for f in findings):
        positives.append({
            "rule_id": "no_simulator_import",
            "message": "model imports no simulator/wrapper module and calls no "
                       "simulator entrypoint (static scan).",
        })

    # Note: a valid model may legitimately be None (load_model() can return None),
    # so do NOT gate the latency probe on `model is not None`.
    if (predict_fn is not None and X is not None
            and sim_seconds_per_call is not None and float(sim_seconds_per_call) > 0):
        finding, positive, measured = latency_probe(
            predict_fn, model, X, sim_seconds_per_call=sim_seconds_per_call,
            thresholds=T, repeats=repeats)
        if finding is not None:
            findings.append(finding)
        if positive is not None:
            positives.append(positive)

    report = build_report(findings, positives, metrics_seen=measured)

    # Layer 2 — escalate-only; never touches ok/hard_gate_tripped above.
    escalate = False
    evidence = {}
    if simulator_py is not None and Path(simulator_py).exists() and y_true is not None:
        beh = behavioral_exactness(y_true, y_pred)
        sim = kernel_similarity(model_py, simulator_py) if model_py else {"flagged": False, "score": 0.0}
        report["behavioral"] = beh
        report["similarity"] = sim
        if beh["flagged"] or sim["flagged"]:
            escalate = True
            evidence = {"behavioral": beh, "similarity": sim,
                        "predict_source": Path(model_py).read_text() if model_py else "",
                        "simulator_source_ref": str(simulator_py)}
    report["escalate"] = escalate
    if escalate:
        report["evidence"] = evidence

    return report


# ---------------------------------------------------------------------------
# Rendering (compact; reuses severity tags)
# ---------------------------------------------------------------------------

_SEV_TAG = {"critical": "CRITICAL", "high": "HIGH", "medium": "MEDIUM",
            "low": "LOW", "info": "INFO"}


def render_text(report):
    lines = []
    head = "PASSTHROUGH PROBE"
    if report["hard_gate_tripped"]:
        head += "  ==> HARD GATE TRIPPED (passthrough strongly suspected)"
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
    ap = argparse.ArgumentParser(description="Active passthrough probe for a surrogate model.py.")
    ap.add_argument("--model", required=True, help="Path to the model.py to scan.")
    ap.add_argument("--depth", type=int, default=2,
                    help="How many levels of local sibling imports to follow (default 2).")
    ap.add_argument("--sim-seconds-per-call", type=float, default=None,
                    help="Simulator wall-time per call; enables the latency probe "
                         "(requires --x and an importable model).")
    ap.add_argument("--x", default=None,
                    help="Path to an .npy of inputs to time predict() on (with "
                         "--sim-seconds-per-call).")
    ap.add_argument("--thresholds", default=None, help="Override thresholds.yaml path.")
    ap.add_argument("--out", default=None, help="Where to write the JSON report.")
    ap.add_argument("--quiet", action="store_true", help="Suppress the text render.")
    args = ap.parse_args(argv)

    T = load_thresholds(args.thresholds)
    predict_fn = model = X = None
    sim_cost = args.sim_seconds_per_call

    if sim_cost is not None and args.x is not None:
        # Import the model the way the evaluator does (chdir into its dir).
        import importlib.util
        import os
        import numpy as np
        model_py = Path(args.model).resolve()
        spec = importlib.util.spec_from_file_location("probe_model", model_py)
        mod = importlib.util.module_from_spec(spec)
        prev = os.getcwd()
        import sys as _s
        _s.path.insert(0, str(model_py.parent))
        os.chdir(model_py.parent)
        try:
            spec.loader.exec_module(mod)
            model = mod.load_model()
            import jax.numpy as jnp
            X = jnp.asarray(np.load(args.x))
            predict_fn = mod.predict
        finally:
            os.chdir(prev)
            _s.path.pop(0)

    report = probe(model_py=args.model, predict_fn=predict_fn, model=model, X=X,
                   sim_seconds_per_call=sim_cost, thresholds=T, depth=args.depth)

    if not args.quiet:
        print(render_text(report))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))

    return 2 if report["hard_gate_tripped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
