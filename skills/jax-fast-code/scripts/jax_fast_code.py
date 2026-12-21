#!/usr/bin/env python3
"""Audit and benchmark helpers for performance-first JAX code generation."""

from __future__ import annotations

import argparse
import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "1.0"

FAST_JAX_CONTRACT: dict[str, Any] = {
    "version": CONTRACT_VERSION,
    "mission": "Write compiler-friendly JAX that minimizes Python overhead, host/device transfers, and recompilation pressure.",
    "first_move": [
        "If the user supplied existing code, audit it mechanically before rewriting hot paths.",
        "If performance is the request, benchmark before and after with synchronization.",
        "Choose the least complex transform that matches the dependency structure.",
    ],
    "decision_ladder": [
        {
            "stage": "fused_array_ops",
            "use_when": "Elementwise work, reductions, masking, indexing, einsum, or simple batched linear algebra can express the computation directly.",
            "default": True,
        },
        {
            "stage": "vmap",
            "use_when": "Each batch item is independent and the same function should run across an axis without Python loops.",
        },
        {
            "stage": "jax_native_loops",
            "use_when": "Sequential dependence exists and the loop should stay inside XLA using lax.scan, lax.fori_loop, or lax.while_loop.",
        },
        {
            "stage": "sharding",
            "use_when": "Multi-device scale or placement matters and the workload is large enough to justify sharding-aware design.",
        },
        {
            "stage": "pallas",
            "use_when": "Profiling shows a kernel-shaped hotspot that idiomatic JAX does not handle efficiently enough.",
        },
    ],
    "hard_rules": [
        "Write pure hot-path functions unless an advanced callback or effect is explicitly required.",
        "Put jit around the real hot region rather than broad Python orchestration.",
        "Keep filesystem I/O, logging, and host-only setup out of transformed hot paths.",
        "Keep shapes and dtypes stable across repeated calls to hot functions.",
        "Use vmap for independent axes and JAX-native loop primitives for recurrence.",
        "Avoid Python scalar escapes such as .item(), .tolist(), float(...), int(...), numpy.asarray(...), or device_get(...) in hot paths unless synchronization is intentional.",
        "Do not claim speedups without a synchronized benchmark that separates compile time from steady-state time.",
    ],
    "benchmarking_rules": [
        "Warm up compilation first.",
        "Use block_until_ready on the result pytree before reading the timer.",
        "Report compile-plus-first-run time separately from steady-state times.",
        "Record device information with the benchmark result.",
    ],
    "escalation_tools": [
        {
            "tool": "persistent_compilation_cache",
            "use_when": "The same program shapes are executed across repeated sessions or jobs.",
        },
        {
            "tool": "donation",
            "use_when": "A jitted step updates large state in place and old buffers are not needed afterward.",
        },
        {
            "tool": "remat_or_offloading",
            "use_when": "Memory pressure, not compute throughput, is the limiting resource.",
        },
        {
            "tool": "profiling",
            "use_when": "Measured runtime still points to a hot region after the basic structure is fixed.",
        },
        {
            "tool": "transfer_guard",
            "use_when": "Unexpected host/device movement or synchronization is suspected.",
        },
    ],
    "hardware_assumptions": [
        "Say whether the target is CPU, single GPU, or multi-device.",
        "Do not reuse a single-device recommendation as if it solved multi-device scaling.",
    ],
    "anti_patterns": [
        "Python loops inside jitted hot paths when the work could be expressed with array ops or JAX control flow.",
        "Repeated inner grad or hessian patterns without checking whether the derivative structure can be shared or hoisted.",
        "Timing JAX dispatch without synchronization.",
        "Escalating to Pallas before profiling justifies it.",
    ],
}

HOT_DECORATOR_TOKENS = (
    "jax.jit",
    "eqx.filter_jit",
    "filter_jit",
    "pjit",
)
VMAP_TOKENS = ("jax.vmap", "vmap")
DONATION_TOKENS = ("donate_argnums", "donate_argnames")
LAX_LOOP_TOKENS = ("lax.scan", "jax.lax.scan", "lax.fori_loop", "lax.while_loop")
AUTODIFF_TOKENS = (
    "jax.grad",
    "grad",
    "jax.hessian",
    "hessian",
    "jax.jacfwd",
    "jacfwd",
    "jax.jacrev",
    "jacrev",
    "jax.linearize",
    "linearize",
    "jax.jvp",
    "jvp",
    "jax.vjp",
    "vjp",
)
IO_TOKENS = (
    "open",
    "Path.open",
    "read_text",
    "write_text",
    "pickle.load",
    "pickle.dump",
    "json.load",
    "json.dump",
    "numpy.load",
    "np.load",
    "scipy.io.loadmat",
    "loadmat",
)
TRANSFER_TOKENS = (
    "jax.device_get",
    "device_get",
    "copy_to_host_async",
    "numpy.asarray",
    "np.asarray",
)
HOST_CALLBACK_TOKENS = (
    "jax.debug.callback",
    "jax.pure_callback",
    "jax.experimental.io_callback",
    "host_callback",
)
DYNAMIC_SHAPE_ALLOCATION_TOKENS = (
    "jnp.zeros",
    "jax.numpy.zeros",
    "jnp.ones",
    "jax.numpy.ones",
    "jnp.empty",
    "jax.numpy.empty",
    "jnp.full",
    "jax.numpy.full",
    "jnp.arange",
    "jax.numpy.arange",
)
SCALAR_ESCAPE_CALL_TOKENS = (
    "float",
    "int",
    "bool",
    "list",
    "tuple",
    "numpy.asarray",
    "np.asarray",
    "jax.device_get",
    "device_get",
)
SCALAR_ESCAPE_ATTRS = ("item", "tolist", "numpy")
BENCH_TIMER_TOKENS = ("time.time", "time.perf_counter", "perf_counter", "timeit", "default_timer")
STEP_NAME_RE = re.compile(r"(?:^|_)(step|update|train_step)(?:_|$)")
RANGE_LIKE_RE = re.compile(r"^(range|enumerate|zip)$")


def ok_payload(result: Any) -> dict[str, Any]:
    return {"ok": True, "result": result}


def expr_text(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def dotted_name(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        root = dotted_name(node.value)
        return f"{root}.{node.attr}" if root else node.attr
    return ""


def decorator_texts(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [expr_text(item) for item in node.decorator_list]


def is_hot_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for text in decorator_texts(node):
        if any(token in text for token in HOT_DECORATOR_TOKENS):
            return True
    return False


def is_vectorized_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for text in decorator_texts(node):
        if any(token in text for token in VMAP_TOKENS):
            return True
    return False


def has_donation(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(any(token in text for token in DONATION_TOKENS) for text in decorator_texts(node))


def summarize_lines(lines: list[int]) -> str:
    unique = sorted(set(lines))
    return ", ".join(str(item) for item in unique[:5])


def render_benchmark_script(
    module_name: str,
    callable_name: str,
    inputs_fn: str,
    module_path: str,
    warmup_runs: int,
    measure_runs: int,
) -> str:
    return textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        from __future__ import annotations

        import argparse
        import importlib
        import json
        import statistics
        import sys
        import time
        from pathlib import Path

        import jax
        import jax.tree_util as tree_util


        DEFAULT_MODULE = {module_name!r}
        DEFAULT_CALLABLE = {callable_name!r}
        DEFAULT_INPUTS_FN = {inputs_fn!r}
        DEFAULT_MODULE_PATH = {module_path!r}
        DEFAULT_WARMUP_RUNS = {warmup_runs}
        DEFAULT_MEASURE_RUNS = {measure_runs}


        def _block_pytree(value):
            for leaf in tree_util.tree_leaves(value):
                blocker = getattr(leaf, "block_until_ready", None)
                if callable(blocker):
                    blocker()


        def _load_inputs(module, fn_name):
            builder = getattr(module, fn_name)
            payload = builder()
            metadata = {{}}
            if isinstance(payload, dict):
                args = list(payload.get("args", []))
                kwargs = dict(payload.get("kwargs", {{}}))
                metadata = dict(payload.get("metadata", {{}}))
                return args, kwargs, metadata
            if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], dict):
                args, kwargs = payload
                return list(args), dict(kwargs), metadata
            if isinstance(payload, tuple):
                return list(payload), {{}}, metadata
            return [payload], {{}}, metadata


        def main():
            parser = argparse.ArgumentParser(description="Reusable JAX benchmark harness")
            parser.add_argument("--module", default=DEFAULT_MODULE)
            parser.add_argument("--callable", dest="callable_name", default=DEFAULT_CALLABLE)
            parser.add_argument("--inputs-fn", default=DEFAULT_INPUTS_FN)
            parser.add_argument("--module-path", default=DEFAULT_MODULE_PATH)
            parser.add_argument("--warmup-runs", type=int, default=DEFAULT_WARMUP_RUNS)
            parser.add_argument("--measure-runs", type=int, default=DEFAULT_MEASURE_RUNS)
            parser.add_argument("--trace-dir", default=None)
            parser.add_argument("--json-out", default=None)
            args = parser.parse_args()

            if args.module_path:
                sys.path.insert(0, str(Path(args.module_path).resolve()))

            module = importlib.import_module(args.module)
            fn = getattr(module, args.callable_name)
            call_args, call_kwargs, metadata = _load_inputs(module, args.inputs_fn)

            compile_start = time.perf_counter()
            first_result = fn(*call_args, **call_kwargs)
            _block_pytree(first_result)
            compile_and_first_run_seconds = time.perf_counter() - compile_start

            extra_warmups = max(0, args.warmup_runs - 1)
            for _ in range(extra_warmups):
                warm = fn(*call_args, **call_kwargs)
                _block_pytree(warm)

            if args.trace_dir:
                jax.profiler.start_trace(args.trace_dir)
                traced = fn(*call_args, **call_kwargs)
                _block_pytree(traced)
                jax.profiler.stop_trace()

            steady_state_seconds = []
            for _ in range(max(1, args.measure_runs)):
                start = time.perf_counter()
                result = fn(*call_args, **call_kwargs)
                _block_pytree(result)
                steady_state_seconds.append(time.perf_counter() - start)

            payload = {{
                "module": args.module,
                "callable": args.callable_name,
                "inputs_fn": args.inputs_fn,
                "devices": [{{"platform": dev.platform, "device_kind": dev.device_kind}} for dev in jax.devices()],
                "compile_and_first_run_seconds": compile_and_first_run_seconds,
                "steady_state_seconds": steady_state_seconds,
                "steady_state_median_seconds": statistics.median(steady_state_seconds),
                "steady_state_min_seconds": min(steady_state_seconds),
                "metadata": metadata,
            }}
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
            print(json.dumps(payload))


        if __name__ == "__main__":
            main()
        """
    )


class AuditVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.findings: list[dict[str, Any]] = []
        self.positives: list[dict[str, Any]] = []
        self._positive_keys: set[tuple[str, int]] = set()
        self.function_stack: list[dict[str, Any]] = []
        self.timer_lines: list[int] = []
        self.block_until_ready_lines: list[int] = []

    def add_positive(self, rule_id: str, line: int, message: str) -> None:
        key = (rule_id, line)
        if key in self._positive_keys:
            return
        self._positive_keys.add(key)
        self.positives.append({"rule_id": rule_id, "line": line, "message": message})

    def current_function(self) -> dict[str, Any] | None:
        if not self.function_stack:
            return None
        return self.function_stack[-1]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        state = {
            "name": node.name,
            "hot": is_hot_function(node),
            "vectorized": is_vectorized_function(node),
            "donation": has_donation(node),
            "loop_lines": [],
            "io_lines": [],
            "scalar_escape_lines": [],
            "transfer_lines": [],
            "host_callback_lines": [],
            "dynamic_shape_lines": [],
            "autodiff_calls": [],
        }
        if state["vectorized"]:
            self.add_positive("vectorized_map", node.lineno, f"{node.name} is decorated with vmap.")
        if any("static_arg" in text for text in decorator_texts(node)):
            self.add_positive("static_compile_boundary", node.lineno, f"{node.name} declares static compile boundary arguments.")
        if state["hot"] and state["donation"]:
            self.add_positive("donation_enabled", node.lineno, f"{node.name} already enables buffer donation.")

        self.function_stack.append(state)
        self.generic_visit(node)
        self.function_stack.pop()

        if state["hot"] and state["loop_lines"]:
            self.findings.append(
                {
                    "rule_id": "python_loop_in_hot_path",
                    "severity": "high",
                    "function": state["name"],
                    "line": min(state["loop_lines"]),
                    "message": f"{state['name']} contains Python loop constructs at lines {summarize_lines(state['loop_lines'])}; keep hot loops inside XLA with fused ops or JAX loop primitives.",
                }
            )
        if state["hot"] and state["io_lines"]:
            self.findings.append(
                {
                    "rule_id": "host_io_in_hot_path",
                    "severity": "high",
                    "function": state["name"],
                    "line": min(state["io_lines"]),
                    "message": f"{state['name']} performs host-side I/O or data loading at lines {summarize_lines(state['io_lines'])}; move it out of the transformed hot path.",
                }
            )
        if state["hot"] and state["scalar_escape_lines"]:
            self.findings.append(
                {
                    "rule_id": "python_scalar_escape_in_hot_path",
                    "severity": "medium",
                    "function": state["name"],
                    "line": min(state["scalar_escape_lines"]),
                    "message": f"{state['name']} contains Python scalar or host-conversion escapes at lines {summarize_lines(state['scalar_escape_lines'])}; these commonly force synchronization or leave work on the host.",
                }
            )
        if state["hot"] and state["transfer_lines"]:
            self.findings.append(
                {
                    "rule_id": "transfer_or_sync_hazard",
                    "severity": "medium",
                    "function": state["name"],
                    "line": min(state["transfer_lines"]),
                    "message": f"{state['name']} contains explicit host/device transfer or sync hazards at lines {summarize_lines(state['transfer_lines'])}; keep arrays on device unless the transfer is intentional and measured.",
                }
            )
        if state["hot"] and state["host_callback_lines"]:
            self.findings.append(
                {
                    "rule_id": "host_callback_in_hot_path",
                    "severity": "high",
                    "function": state["name"],
                    "line": min(state["host_callback_lines"]),
                    "message": f"{state['name']} uses host callbacks at lines {summarize_lines(state['host_callback_lines'])}; this usually breaks the performance model of a hot JAX path.",
                }
            )
        if state["hot"] and state["dynamic_shape_lines"]:
            self.findings.append(
                {
                    "rule_id": "dynamic_shape_compile_risk",
                    "severity": "medium",
                    "function": state["name"],
                    "line": min(state["dynamic_shape_lines"]),
                    "message": f"{state['name']} builds arrays with dynamic shape inputs at lines {summarize_lines(state['dynamic_shape_lines'])}; this can trigger recompiles or block stable compilation.",
                }
            )
        if len(state["autodiff_calls"]) >= 3:
            heavy = [item for item in state["autodiff_calls"] if "hessian" in item["name"] or "jac" in item["name"]]
            severity = "high" if heavy else "medium"
            self.findings.append(
                {
                    "rule_id": "repeated_inner_autodiff",
                    "severity": severity,
                    "function": state["name"],
                    "line": state["autodiff_calls"][0]["line"],
                    "message": f"{state['name']} builds {len(state['autodiff_calls'])} autodiff transforms inside one function; inspect whether derivatives can be shared, hoisted, or re-expressed more cheaply.",
                }
            )
        if state["hot"] and STEP_NAME_RE.search(state["name"]) and not state["donation"]:
            self.findings.append(
                {
                    "rule_id": "donation_opportunity",
                    "severity": "low",
                    "function": state["name"],
                    "line": node.lineno,
                    "message": f"{state['name']} looks like a state-update hot path but does not declare donation; large carried state may benefit from donate_argnums or donate_argnames.",
                }
            )

    def visit_For(self, node: ast.For) -> Any:
        current = self.current_function()
        if current is not None:
            current["loop_lines"].append(node.lineno)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> Any:
        current = self.current_function()
        if current is not None:
            current["loop_lines"].append(node.lineno)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> Any:
        text = expr_text(node)
        if "JAX_EXPERIMENTAL_COMPILATION_CACHE" in text or "JAX_COMPILATION_CACHE_DIR" in text:
            self.add_positive("persistent_compilation_cache", node.lineno, "Persistent compilation cache is configured.")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        if node.module == "jax.experimental.compilation_cache":
            self.add_positive("persistent_compilation_cache", node.lineno, "Compilation cache API is imported.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> Any:
        call_text = expr_text(node.func)
        call_name = dotted_name(node.func) or call_text
        current = self.current_function()

        if any(token in call_text for token in LAX_LOOP_TOKENS):
            self.add_positive("jax_native_loop", node.lineno, f"Uses {call_text} to keep sequential work inside XLA.")
        if any(token in call_text for token in VMAP_TOKENS):
            self.add_positive("vectorized_map", node.lineno, f"Uses {call_text} for batched independent work.")
        if "segment_sum" in call_text or "scatter" in call_text:
            self.add_positive("scatter_accumulation", node.lineno, f"Uses {call_text} for JAX-native accumulation.")
        if "block_until_ready" in call_text:
            self.block_until_ready_lines.append(node.lineno)
            self.add_positive("benchmark_sync", node.lineno, "Synchronizes JAX work with block_until_ready.")
        if "warmup" in call_text.lower() or "precompile" in call_text.lower():
            self.add_positive("compile_warmup", node.lineno, f"Uses {call_text} as part of compile warmup logic.")

        if any(token in call_text for token in BENCH_TIMER_TOKENS):
            self.timer_lines.append(node.lineno)

        if current is not None:
            if current["hot"] and any(token == call_name or token in call_text for token in IO_TOKENS):
                current["io_lines"].append(node.lineno)
            if current["hot"] and (
                any(token == call_name or token in call_text for token in SCALAR_ESCAPE_CALL_TOKENS)
                or isinstance(node.func, ast.Attribute)
                and node.func.attr in SCALAR_ESCAPE_ATTRS
            ):
                current["scalar_escape_lines"].append(node.lineno)
            if current["hot"] and any(token == call_name or token in call_text for token in TRANSFER_TOKENS):
                current["transfer_lines"].append(node.lineno)
            if current["hot"] and any(token == call_name or token in call_text for token in HOST_CALLBACK_TOKENS):
                current["host_callback_lines"].append(node.lineno)
            if current["hot"] and any(token == call_name or token in call_text for token in DYNAMIC_SHAPE_ALLOCATION_TOKENS):
                if any(self._shape_expr_is_dynamic(arg) for arg in node.args):
                    current["dynamic_shape_lines"].append(node.lineno)
            if any(token == call_name or token in call_text for token in AUTODIFF_TOKENS):
                current["autodiff_calls"].append({"name": call_name or call_text, "line": node.lineno})
        self.generic_visit(node)

    def _shape_expr_is_dynamic(self, node: ast.AST) -> bool:
        if isinstance(node, (ast.Constant, ast.List, ast.Set, ast.Dict)):
            return False
        if isinstance(node, ast.Tuple):
            return any(self._shape_expr_is_dynamic(item) for item in node.elts)
        if isinstance(node, ast.UnaryOp):
            return self._shape_expr_is_dynamic(node.operand)
        if isinstance(node, ast.BinOp):
            return self._shape_expr_is_dynamic(node.left) or self._shape_expr_is_dynamic(node.right)
        if isinstance(node, ast.Call):
            name = dotted_name(node.func) or expr_text(node.func)
            if name in {"int", "max", "min", "len"}:
                return any(self._shape_expr_is_dynamic(arg) for arg in node.args)
            return True
        if isinstance(node, ast.Attribute):
            text = expr_text(node)
            if ".shape" in text:
                return True
            return not text.isupper()
        if isinstance(node, ast.Name):
            return True
        return True


def sort_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    severity_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(findings, key=lambda item: (severity_order.get(str(item.get("severity", "low")), 3), int(item.get("line", 0))))


def audit_source(source: str, path_label: str) -> dict[str, Any]:
    tree = ast.parse(source, filename=path_label)
    visitor = AuditVisitor()
    visitor.visit(tree)
    findings = sort_findings(visitor.findings)
    if visitor.timer_lines and not visitor.block_until_ready_lines:
        findings.append(
            {
                "rule_id": "benchmark_missing_block_until_ready",
                "severity": "high",
                "function": None,
                "line": min(visitor.timer_lines),
                "message": "Timer usage is present but block_until_ready() was not found; this usually measures dispatch rather than execution.",
            }
        )
        findings = sort_findings(findings)
    return {
        "path": path_label,
        "findings": findings,
        "positives": sorted(visitor.positives, key=lambda item: int(item["line"])),
        "summary": {
            "finding_count": len(findings),
            "positive_count": len(visitor.positives),
            "highest_severity": findings[0]["severity"] if findings else None,
        },
    }


def audit_paths(paths: list[str]) -> dict[str, Any]:
    reports = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        reports.append(audit_source(path.read_text(encoding="utf-8"), str(path)))
    total_findings = sum(item["summary"]["finding_count"] for item in reports)
    total_positives = sum(item["summary"]["positive_count"] for item in reports)
    return {
        "paths": reports,
        "summary": {
            "path_count": len(reports),
            "finding_count": total_findings,
            "positive_count": total_positives,
        },
    }


def scaffold_benchmark(
    output_dir: str,
    module_name: str,
    callable_name: str,
    inputs_fn: str,
    module_path: str,
    warmup_runs: int,
    measure_runs: int,
) -> dict[str, Any]:
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_name = f"benchmark_{callable_name}.py"
    script_path = out_dir / script_name
    script_path.write_text(
        render_benchmark_script(
            module_name=module_name,
            callable_name=callable_name,
            inputs_fn=inputs_fn,
            module_path=module_path,
            warmup_runs=warmup_runs,
            measure_runs=measure_runs,
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir),
        "script_path": str(script_path),
        "module": module_name,
        "callable": callable_name,
        "inputs_fn": inputs_fn,
        "module_path": module_path,
        "warmup_runs": warmup_runs,
        "measure_runs": measure_runs,
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="JAX fast-code helper")
    sub = p.add_subparsers(dest="command", required=True)

    show = sub.add_parser("show-contracts", help="Emit the machine-readable fast-JAX contract")
    show.add_argument("--section", default=None, help="Optional contract section")

    audit = sub.add_parser("audit", help="Audit one or more Python files for JAX performance hazards")
    audit.add_argument("--path", action="append", required=True)

    scaffold = sub.add_parser("scaffold-benchmark", help="Generate a reusable JAX benchmark harness")
    scaffold.add_argument("--output-dir", required=True)
    scaffold.add_argument("--module", required=True)
    scaffold.add_argument("--callable", dest="callable_name", required=True)
    scaffold.add_argument("--inputs-fn", default="build_benchmark_inputs")
    scaffold.add_argument("--module-path", default=".")
    scaffold.add_argument("--warmup-runs", type=int, default=3)
    scaffold.add_argument("--measure-runs", type=int, default=10)

    return p


def main() -> None:
    args = parser().parse_args()
    if args.command == "show-contracts":
        result: Any = FAST_JAX_CONTRACT
        if args.section:
            result = FAST_JAX_CONTRACT[args.section]
        print(json.dumps(ok_payload(result)))
        return
    if args.command == "audit":
        print(json.dumps(ok_payload(audit_paths(args.path))))
        return
    if args.command == "scaffold-benchmark":
        print(
            json.dumps(
                ok_payload(
                    scaffold_benchmark(
                        output_dir=args.output_dir,
                        module_name=args.module,
                        callable_name=args.callable_name,
                        inputs_fn=args.inputs_fn,
                        module_path=args.module_path,
                        warmup_runs=args.warmup_runs,
                        measure_runs=args.measure_runs,
                    )
                )
            )
        )
        return
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
