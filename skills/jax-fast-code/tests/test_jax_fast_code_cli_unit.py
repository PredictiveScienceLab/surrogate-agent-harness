import json
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "jax_fast_code.py"


class JaxFastCodeCliUnitTests(unittest.TestCase):
    def test_cli_show_contracts(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "show-contracts"],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertIn("decision_ladder", payload["result"])

    def test_cli_audit(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "sample.py"
            path.write_text(
                textwrap.dedent(
                    """
                    import jax

                    @jax.jit
                    def step(x):
                        for _ in range(2):
                            x = x + 1
                        return x
                    """
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "audit", "--path", str(path)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            findings = payload["result"]["paths"][0]["findings"]
            ids = {item["rule_id"] for item in findings}
            self.assertIn("python_loop_in_hot_path", ids)

    def test_cli_scaffold_benchmark(self):
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "scaffold-benchmark",
                    "--output-dir",
                    td,
                    "--module",
                    "sample_target",
                    "--callable",
                    "fused_step",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["ok"])
            script_path = pathlib.Path(payload["result"]["script_path"])
            self.assertTrue(script_path.exists())
            self.assertEqual(script_path.name, "benchmark_fused_step.py")


if __name__ == "__main__":
    unittest.main()
