from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "jax_fast_code.py"
SPEC = importlib.util.spec_from_file_location("jax_fast_code", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class JaxFastCodeUnitTests(unittest.TestCase):
    def test_contract_contains_expected_sections(self):
        contract = MODULE.FAST_JAX_CONTRACT
        self.assertEqual(contract["version"], MODULE.CONTRACT_VERSION)
        self.assertIn("decision_ladder", contract)
        ladder = [item["stage"] for item in contract["decision_ladder"]]
        self.assertIn("vmap", ladder)
        self.assertIn("jax_native_loops", ladder)
        self.assertIn("pallas", ladder)
        self.assertTrue(any("block_until_ready" in item for item in contract["benchmarking_rules"]))
        self.assertTrue(any(item["tool"] == "transfer_guard" for item in contract["escalation_tools"]))

    def test_audit_flags_python_loop_in_hot_path(self):
        source = textwrap.dedent(
            """
            import jax

            @jax.jit
            def step(x):
                total = x
                for _ in range(3):
                    total = total + 1
                return total
            """
        )
        report = MODULE.audit_source(source, "loop_example.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("python_loop_in_hot_path", ids)

    def test_audit_flags_host_io_in_hot_path(self):
        source = textwrap.dedent(
            """
            import jax
            import scipy.io

            @jax.jit
            def load_coeffs():
                return scipy.io.loadmat("coeffs.mat")
            """
        )
        report = MODULE.audit_source(source, "io_example.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("host_io_in_hot_path", ids)

    def test_audit_flags_scalar_escape_in_hot_path(self):
        source = textwrap.dedent(
            """
            import jax

            @jax.jit
            def compute(x):
                return float(x.sum())
            """
        )
        report = MODULE.audit_source(source, "scalar_escape.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("python_scalar_escape_in_hot_path", ids)

    def test_audit_flags_repeated_autodiff(self):
        source = textwrap.dedent(
            """
            import jax

            def residual(x):
                def f(z):
                    return z[0] ** 2
                g1 = jax.grad(f)(x)
                g2 = jax.grad(f)(x)
                h1 = jax.hessian(f)(x)
                return g1[0] + g2[0] + h1[0, 0]
            """
        )
        report = MODULE.audit_source(source, "autodiff.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("repeated_inner_autodiff", ids)

    def test_audit_flags_missing_benchmark_sync(self):
        source = textwrap.dedent(
            """
            import time

            def bench(step, x):
                t0 = time.perf_counter()
                step(x)
                return time.perf_counter() - t0
            """
        )
        report = MODULE.audit_source(source, "benchmark.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("benchmark_missing_block_until_ready", ids)

    def test_audit_flags_donation_opportunity(self):
        source = textwrap.dedent(
            """
            import jax

            @jax.jit
            def train_step(params, batch):
                return params + batch
            """
        )
        report = MODULE.audit_source(source, "train_step.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("donation_opportunity", ids)

    def test_audit_flags_transfer_and_host_callback_hazards(self):
        source = textwrap.dedent(
            """
            import jax
            import numpy as np

            @jax.jit
            def step(x):
                host = jax.device_get(x)
                jax.debug.callback(lambda y: print(y), host)
                return np.asarray(host)
            """
        )
        report = MODULE.audit_source(source, "transfer_callback.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("transfer_or_sync_hazard", ids)
        self.assertIn("host_callback_in_hot_path", ids)

    def test_audit_flags_dynamic_shape_compile_risk(self):
        source = textwrap.dedent(
            """
            import jax
            import jax.numpy as jnp

            @jax.jit
            def allocate(x, n):
                return jnp.zeros((n, x.shape[0]), dtype=x.dtype)
            """
        )
        report = MODULE.audit_source(source, "dynamic_shape.py")
        ids = {item["rule_id"] for item in report["findings"]}
        self.assertIn("dynamic_shape_compile_risk", ids)

    def test_audit_detects_scan_and_vmap_as_positive_patterns(self):
        source = textwrap.dedent(
            """
            from functools import partial
            import jax
            from jax import lax

            @partial(jax.vmap, in_axes=(0,))
            def f(x):
                return x + 1

            def run_scan(xs):
                def body(carry, x):
                    return carry + x, carry + x
                return lax.scan(body, 0, xs)
            """
        )
        report = MODULE.audit_source(source, "positive.py")
        positive_ids = {item["rule_id"] for item in report["positives"]}
        self.assertIn("vectorized_map", positive_ids)
        self.assertIn("jax_native_loop", positive_ids)
        finding_ids = {item["rule_id"] for item in report["findings"]}
        self.assertNotIn("python_loop_in_hot_path", finding_ids)

    def test_audit_reference_code_1_surfaces_expected_patterns(self):
        path = pathlib.Path("/Users/your-username/Desktop/jax_references/reference_code_1.py")
        report = MODULE.audit_source(path.read_text(encoding="utf-8"), str(path))
        finding_ids = {item["rule_id"] for item in report["findings"]}
        positive_ids = {item["rule_id"] for item in report["positives"]}
        self.assertIn("repeated_inner_autodiff", finding_ids)
        self.assertIn("persistent_compilation_cache", positive_ids)
        self.assertIn("jax_native_loop", positive_ids)

    def test_audit_reference_code_2_surfaces_expected_patterns(self):
        path = pathlib.Path("/Users/your-username/Desktop/jax_references/reference_code_2.py")
        report = MODULE.audit_source(path.read_text(encoding="utf-8"), str(path))
        finding_ids = {item["rule_id"] for item in report["findings"]}
        positive_ids = {item["rule_id"] for item in report["positives"]}
        self.assertIn("host_io_in_hot_path", finding_ids)
        self.assertIn("scatter_accumulation", positive_ids)

    def test_scaffold_benchmark_generates_runnable_harness(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            module_path = root / "sample_target.py"
            module_path.write_text(
                textwrap.dedent(
                    """
                    import jax
                    import jax.numpy as jnp

                    @jax.jit
                    def fused_step(x, y):
                        return jnp.tanh(x @ y + 0.1)

                    def build_benchmark_inputs():
                        key = jax.random.PRNGKey(0)
                        x = jax.random.normal(key, (64, 64), dtype=jnp.float32)
                        y = jax.random.normal(key, (64, 64), dtype=jnp.float32)
                        return {
                            "args": [x, y],
                            "kwargs": {},
                            "metadata": {"shape": [64, 64]},
                        }
                    """
                ),
                encoding="utf-8",
            )
            result = MODULE.scaffold_benchmark(
                output_dir=str(root / "bench"),
                module_name="sample_target",
                callable_name="fused_step",
                inputs_fn="build_benchmark_inputs",
                module_path=str(root),
                warmup_runs=2,
                measure_runs=3,
            )
            script_path = pathlib.Path(result["script_path"])
            script_text = script_path.read_text(encoding="utf-8")
            self.assertIn("block_until_ready", script_text)
            proc = subprocess.run(
                [sys.executable, str(script_path), "--json-out", str(root / "out.json")],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["callable"], "fused_step")
            self.assertGreater(payload["compile_and_first_run_seconds"], 0.0)
            self.assertEqual(len(payload["steady_state_seconds"]), 3)
            self.assertTrue((root / "out.json").exists())


if __name__ == "__main__":
    unittest.main()
