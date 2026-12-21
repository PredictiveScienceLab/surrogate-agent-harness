import importlib.util
import json
import pathlib
import tempfile
import unittest
import copy
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "cluster_slurm.py"
SPEC = importlib.util.spec_from_file_location("cluster_slurm", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class ClusterSlurmV2UnitTests(unittest.TestCase):
    def _cfg(self):
        cfg = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG)
        cfg["profiles"]["gautschi-cpu"]["ssh_target"] = "your-username@gautschi.rcac.purdue.edu"
        cfg["profiles"]["gautschi-gpu"]["ssh_target"] = "your-username@gautschi.rcac.purdue.edu"
        cfg["profiles"]["gautschi-cpu"]["slurm_defaults"]["account"] = "account-cpu"
        cfg["profiles"]["gautschi-gpu"]["slurm_defaults"]["account"] = "account-c"
        cfg["profiles"]["gilbreth-cpu"]["ssh_target"] = "your-username@gilbreth.rcac.purdue.edu"
        cfg["profiles"]["gilbreth-gpu"]["ssh_target"] = "your-username@gilbreth.rcac.purdue.edu"
        cfg["profiles"]["gilbreth-cpu"]["slurm_defaults"]["account"] = "account-b"
        cfg["profiles"]["gilbreth-gpu"]["slurm_defaults"]["account"] = "account-b"
        cfg["profiles"]["bell-cpu"]["ssh_target"] = "your-username@bell.rcac.purdue.edu"
        cfg["profiles"]["bell-gpu"]["ssh_target"] = "your-username@bell.rcac.purdue.edu"
        cfg["profiles"]["bell-cpu"]["slurm_defaults"]["account"] = "account-b"
        cfg["profiles"]["bell-gpu"]["slurm_defaults"]["account"] = "account-b"
        return cfg

    def test_migrate_config_adds_version_and_transport_defaults(self):
        payload = {
            "default_profile": "gautschi-cpu",
            "profiles": {},
            "execution": {},
        }
        out = MODULE.migrate_config(payload)
        self.assertEqual(out["config_version"], 2)
        self.assertIn("transport", out["execution"])
        self.assertIn("discovery_cache", out["execution"])

    def test_validate_config_rejects_non_object_profiles(self):
        with self.assertRaises(MODULE.ClusterError):
            MODULE.validate_config({"config_version": 2, "profiles": []})

    def test_validate_run_id_accepts_expected_chars(self):
        self.assertEqual(MODULE.validate_run_id("abc-123_ok.run"), "abc-123_ok.run")

    def test_validate_run_id_rejects_spaces(self):
        with self.assertRaises(MODULE.ClusterError):
            MODULE.validate_run_id("bad run id")

    def test_validate_script_name_rejects_parent_traversal(self):
        with self.assertRaises(MODULE.ClusterError):
            MODULE.validate_script_name("../job.slurm")

    def test_transport_policy_uses_defaults(self):
        policy = MODULE.transport_policy({})
        self.assertTrue(policy["retry_enabled"])
        self.assertGreaterEqual(policy["max_retries"], 1)

    def test_is_transient_transport_failure_on_timeout_strings(self):
        self.assertTrue(MODULE.is_transient_transport_failure(255, "", "connection timed out"))

    def test_shell_retries_transient_failures(self):
        calls = [
            SimpleNamespace(returncode=255, stdout="", stderr="connection timed out"),
            SimpleNamespace(returncode=0, stdout="ok", stderr=""),
        ]
        with patch.object(MODULE.subprocess, "run", side_effect=calls) as run_mock:
            out = MODULE.shell(
                ["echo", "ok"],
                check=True,
                max_retries=2,
                retry_on=MODULE.is_transient_transport_failure,
            )
        self.assertEqual(out.returncode, 0)
        self.assertEqual(run_mock.call_count, 2)

    def test_cache_put_and_get_discovery(self):
        cfg = self._cfg()
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "config.json"
            MODULE.cache_put_discovery(cfg, path, "k", {"cpu_account": "a"})
            out = MODULE.cache_get_discovery(cfg, path, "k")
        self.assertIsNotNone(out)
        self.assertEqual(out["cpu_account"], "a")

    def test_cache_get_respects_ttl(self):
        cfg = self._cfg()
        cfg["execution"]["discovery_cache"]["ttl_seconds"] = 60
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "config.json"
            cache_path = MODULE.resolve_cache_path(path)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            stale = {
                "k": {
                    "created_at": "2000-01-01T00:00:00Z",
                    "value": {"cpu_account": "x"},
                }
            }
            cache_path.write_text(json.dumps(stale), encoding="utf-8")
            out = MODULE.cache_get_discovery(cfg, path, "k")
        self.assertIsNone(out)

    def test_selection_confidence(self):
        self.assertEqual(MODULE.selection_confidence("explicit"), 1.0)
        self.assertGreater(MODULE.selection_confidence("routing.gpu_indicators:cuda"), 0.9)
        self.assertLess(MODULE.selection_confidence("unknown"), 0.6)

    def test_normalize_cluster_name_accepts_bell_aliases(self):
        self.assertEqual(MODULE.normalize_cluster_name("bell"), "bell")
        self.assertEqual(MODULE.normalize_cluster_name("b"), "bell")

    def test_apply_cluster_header_requirements_bell_gpu_enforces_gres_and_cpu_ratio(self):
        header = {"partition": "gpu", "account": "account-b", "gpus_per_node": 1, "cpus_per_task": 4}
        out = MODULE.apply_cluster_header_requirements("bell-gpu", header)
        self.assertEqual(out["cpus_per_task"], 64)

    def test_apply_cluster_header_requirements_gautschi_ai_enforces_cpu_ratio(self):
        header = {"partition": "ai", "account": "account-c", "gpus_per_node": 1, "cpus_per_task": 2}
        out = MODULE.apply_cluster_header_requirements("gautschi-gpu", header)
        self.assertEqual(out["cpus_per_task"], 14)

    def test_sbatch_probe_submit_args_bell_gpu_includes_gres_and_cpu_ratio(self):
        args = MODULE.sbatch_probe_submit_args("gpu", cluster_hint="bell")
        self.assertIn("--gres=gpu:1", args)
        self.assertIn("--cpus-per-task=64", args)

    def test_sbatch_probe_submit_args_gautschi_ai_includes_gres_and_cpu_ratio(self):
        args = MODULE.sbatch_probe_submit_args("ai", cluster_hint="gautschi")
        self.assertIn("--gres=gpu:1", args)
        self.assertIn("--cpus-per-task=14", args)

    def test_sbatch_probe_submit_args_gilbreth_gpu_includes_mem(self):
        args = MODULE.sbatch_probe_submit_args("a100-40gb", cluster_hint="gilbreth")
        self.assertIn("--gres=gpu:1", args)
        self.assertIn("--mem=50G", args)

    def test_partition_requires_gpu_request_includes_gautschi_ai(self):
        self.assertTrue(MODULE.partition_requires_gpu_request("ai"))

    def test_parse_scaled_cpu_requirement(self):
        output = "sbatch: error: Scaling CPUs to 5 to satisfy 8192MB memory"
        self.assertEqual(MODULE.parse_scaled_cpu_requirement(output), 5)

    def test_discover_account_partitions_probe_uses_bell_gpu_requirements(self):
        profile = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG["profiles"]["bell-cpu"])
        with patch.object(
            MODULE,
            "ssh_exec",
            return_value=SimpleNamespace(returncode=0, stdout="gpu\n", stderr=""),
        ) as ssh_mock:
            out = MODULE.discover_account_partitions_by_sbatch_test(
                profile,
                "your-username@bell.rcac.purdue.edu",
                "account-b",
                ["gpu"],
                cluster_hint="bell",
            )
        self.assertEqual(out, ["gpu"])
        command = ssh_mock.call_args.args[1]
        self.assertIn("--gres=gpu:1", command)
        self.assertIn("--cpus-per-task=64", command)

    def test_discover_account_partitions_probe_uses_gilbreth_mem_requirements(self):
        profile = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG["profiles"]["gilbreth-cpu"])
        with patch.object(
            MODULE,
            "ssh_exec",
            return_value=SimpleNamespace(returncode=0, stdout="a100-40gb\n", stderr=""),
        ) as ssh_mock:
            out = MODULE.discover_account_partitions_by_sbatch_test(
                profile,
                "your-username@gilbreth.rcac.purdue.edu",
                "account-b",
                ["a100-40gb"],
                cluster_hint="gilbreth",
            )
        self.assertEqual(out, ["a100-40gb"])
        command = ssh_mock.call_args.args[1]
        self.assertIn("--gres=gpu:1", command)
        self.assertIn("--mem=50G", command)

    def test_parse_slist_account_rows_bell_ignores_standby_column_as_gpu_signal(self):
        rows = MODULE.parse_slist_account_rows(
            """
                          Current Bell Accounts
==============================================================================
               |              CPU Partition              |     Standby QOS
Accounts       |   Total     Queue      Run      Free    |   Queue      Run
============== | ========= ========= ========= ========= | ========= =========
account-e        |       192         3        64       128 |         0         0
account-b     |       448         0        66       382 |         0         0
"""
        )
        self.assertEqual(rows["account-e"]["cpu_total"], 192.0)
        self.assertIsNone(rows["account-e"]["gpu_balance"])
        self.assertEqual(rows["account-b"]["cpu_total"], 448.0)
        self.assertIsNone(rows["account-b"]["gpu_balance"])

    def test_discover_slurm_accounts_shared_mode_prefers_single_validated_account(self):
        profile = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG["profiles"]["bell-cpu"])
        slist_stdout = (
            "                          Current Bell Accounts\n"
            "==============================================================================\n"
            "               |              CPU Partition              |     Standby QOS\n"
            "Accounts       |   Total     Queue      Run      Free    |   Queue      Run\n"
            "============== | ========= ========= ========= ========= | ========= =========\n"
            "account-e        |       192         3        64       128 |         0         0\n"
            "account-b     |       448         0        66       382 |         0         0\n"
        )
        with patch.object(
            MODULE,
            "ssh_exec",
            side_effect=[
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout=slist_stdout, stderr=""),
                SimpleNamespace(returncode=0, stdout="account-e\nlilly-comp\n", stderr=""),
                SimpleNamespace(returncode=0, stdout="account-e\n", stderr=""),
            ],
        ):
            out = MODULE.discover_slurm_accounts(
                profile,
                "your-username@bell.rcac.purdue.edu",
                "cpu",
                "gpu",
                cluster_hint="bell",
                gpu_partition_preference=[],
                allow_shared_accounts=True,
            )
        self.assertEqual(out["cpu_account"], "account-e")
        self.assertEqual(out["gpu_account"], "account-e")
        self.assertFalse(out["ambiguous"])
        self.assertEqual(out["cpu_selected_by"], "validated_shared")
        self.assertEqual(out["gpu_selected_by"], "validated_shared")

    def test_discover_slurm_accounts_requires_manual_when_validation_missing_multi_account(self):
        profile = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG["profiles"]["gautschi-cpu"])
        with patch.object(
            MODULE,
            "ssh_exec",
            side_effect=[
                SimpleNamespace(returncode=0, stdout="account-cpu|\nlilly-account-f|\n", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
            ],
        ):
            out = MODULE.discover_slurm_accounts(
                profile,
                "your-username@gautschi.rcac.purdue.edu",
                "cpu",
                "ai",
                cluster_hint="gautschi",
                allow_shared_accounts=False,
            )
        self.assertTrue(out["ambiguous"])
        self.assertIsNone(out["cpu_account"])
        self.assertIsNone(out["gpu_account"])
        self.assertIn("cpu_validation_missing=true", out["decision_reasons"])
        self.assertIn("gpu_validation_missing=true", out["decision_reasons"])

    def test_discover_slurm_accounts_single_account_without_validation_is_safe(self):
        profile = MODULE.copy.deepcopy(MODULE.DEFAULT_CONFIG["profiles"]["gautschi-cpu"])
        with patch.object(
            MODULE,
            "ssh_exec",
            side_effect=[
                SimpleNamespace(returncode=0, stdout="account-d|\n", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
                SimpleNamespace(returncode=0, stdout="", stderr=""),
            ],
        ):
            out = MODULE.discover_slurm_accounts(
                profile,
                "your-username@gautschi.rcac.purdue.edu",
                "cpu",
                "ai",
                cluster_hint="gautschi",
            )
        self.assertEqual(out["cpu_account"], "account-d")
        self.assertEqual(out["gpu_account"], "account-d")
        self.assertFalse(out["ambiguous"])

    def test_plan_workload_includes_repair_candidates(self):
        cfg = self._cfg()
        args = MODULE.argparse.Namespace(
            profile=None,
            workload="gpu test",
            command=["python3 -c \"import torch; import jax\""],
            header=[],
            script_name="job.slurm",
            submit_arg=[],
        )
        out = MODULE.cmd_plan_workload(cfg, pathlib.Path.cwd(), args)
        self.assertIn("repair_candidates", out)
        self.assertIn("torch", out["repair_candidates"]["modules"])

    def test_dispatch_dry_run_workload_uses_plan(self):
        cfg = self._cfg()
        args = MODULE.argparse.Namespace(
            subcommand="run-workload",
            dry_run=True,
            profile=None,
            run_id=None,
            prefix="x",
            workload="gpu",
            command=["python3 -c \"import torch\""],
            header=[],
            script_name="job.slurm",
            submit_arg=[],
            wait=False,
            timeout_seconds=0,
            poll_interval_seconds=1,
            fetch_logs=False,
            tail=50,
        )
        out = MODULE.dispatch(cfg, pathlib.Path.cwd(), args, None)
        self.assertTrue(out["dry_run"])
        self.assertIn("plan", out)

    def test_cmd_submit_job_rejects_invalid_submit_arg(self):
        cfg = self._cfg()
        run = {
            "run_id": "r1",
            "profile_id": "gautschi-cpu",
            "remote_run_dir": "/scratch/gautschi/your-username/codex-runs/r1",
            "script_name": "job.slurm",
            "commands": ["echo hi"],
            "header": {"partition": "cpu", "account": "account-cpu"},
            "history": [],
        }
        with patch.object(MODULE, "load_run", return_value=run):
            with self.assertRaises(MODULE.ClusterError):
                MODULE.cmd_submit_job(
                    cfg,
                    pathlib.Path.cwd(),
                    MODULE.argparse.Namespace(run_id="r1", script_name="job.slurm", submit_arg=["--foo\nbar"]),
                )

    def test_cmd_submit_job_auto_fixes_missing_gpu_request(self):
        cfg = self._cfg()
        cfg["profiles"]["gautschi-gpu"]["slurm_defaults"]["partition"] = "a100-40gb"
        run = {
            "run_id": "r2",
            "profile_id": "gilbreth-gpu",
            "remote_run_dir": "/scratch/gilbreth/your-username/codex-runs/r2",
            "script_name": "job.slurm",
            "commands": ["python3 -c \"import torch\""],
            "header": {"partition": "a100-40gb", "account": "account-b"},
            "history": [],
        }
        test_fail = SimpleNamespace(returncode=1, stdout="", stderr="sbatch: error: Job rejected: No GPUs requested")
        test_ok = SimpleNamespace(returncode=0, stdout="ok", stderr="")
        submit_ok = SimpleNamespace(returncode=0, stdout="Submitted batch job 123", stderr="")
        with patch.object(MODULE, "load_run", side_effect=[run, {**run, "header": {**run["header"], "gres": "gpu:1"}}]):
            with patch.object(MODULE, "cmd_render_job", return_value={"script_name": "job.slurm"}) as render_mock:
                with patch.object(MODULE, "ssh_exec", side_effect=[test_fail, test_ok, submit_ok]):
                    with patch.object(MODULE, "save_run"):
                        out = MODULE.cmd_submit_job(
                            cfg,
                            pathlib.Path.cwd(),
                            MODULE.argparse.Namespace(run_id="r2", script_name="job.slurm", submit_arg=[]),
                        )
        self.assertEqual(out["job_id"], "123")
        self.assertIn("added_header_gres_gpu_1", out["applied_fixes"])
        render_mock.assert_called_once()

    def test_cmd_submit_job_auto_fixes_bell_cpu_ratio(self):
        cfg = self._cfg()
        run = {
            "run_id": "r2b",
            "profile_id": "bell-gpu",
            "remote_run_dir": "/scratch/bell/your-username/codex-runs/r2b",
            "script_name": "job.slurm",
            "commands": ["python3 -c \"import torch\""],
            "header": {"partition": "gpu", "account": "account-b", "gpus_per_node": 1, "cpus_per_task": 4},
            "history": [],
        }
        repaired_run = {
            **run,
            "header": {"partition": "gpu", "account": "account-b", "gpus_per_node": 1, "cpus_per_task": 64, "gres": "gpu:1"},
        }
        test_fail = SimpleNamespace(returncode=1, stdout="", stderr="sbatch: error: Job rejected: Job size specification needs to be provided")
        test_ok = SimpleNamespace(returncode=0, stdout="ok", stderr="")
        submit_ok = SimpleNamespace(returncode=0, stdout="Submitted batch job 456", stderr="")
        with patch.object(MODULE, "load_run", side_effect=[run, repaired_run]):
            with patch.object(MODULE, "cmd_render_job", return_value={"script_name": "job.slurm"}) as render_mock:
                with patch.object(MODULE, "ssh_exec", side_effect=[test_fail, test_ok, submit_ok]):
                    with patch.object(MODULE, "save_run"):
                        out = MODULE.cmd_submit_job(
                            cfg,
                            pathlib.Path.cwd(),
                            MODULE.argparse.Namespace(run_id="r2b", script_name="job.slurm", submit_arg=[]),
                        )
        self.assertEqual(out["job_id"], "456")
        self.assertIn("raised_cpus_per_task_to_64", out["applied_fixes"])
        render_mock.assert_called_once()

    def test_cmd_submit_job_auto_fixes_scaled_cpu_requirement(self):
        cfg = self._cfg()
        run = {
            "run_id": "r2c",
            "profile_id": "bell-cpu",
            "remote_run_dir": "/scratch/bell/your-username/codex-runs/r2c",
            "script_name": "job.slurm",
            "commands": ["python3 -c \"print('hi')\""],
            "header": {"partition": "cpu", "account": "account-e", "cpus_per_task": 4, "mem": "8G", "modules": []},
            "history": [],
        }
        repaired_run = {
            **run,
            "header": {"partition": "cpu", "account": "account-e", "cpus_per_task": 5, "mem": "8G", "modules": []},
        }
        test_fail = SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="sbatch: error: Scaling CPUs to 5 to satisfy 8192MB memory",
        )
        test_ok = SimpleNamespace(returncode=0, stdout="ok", stderr="")
        submit_ok = SimpleNamespace(returncode=0, stdout="Submitted batch job 789", stderr="")
        with patch.object(MODULE, "load_run", side_effect=[run, repaired_run]):
            with patch.object(MODULE, "cmd_render_job", return_value={"script_name": "job.slurm"}) as render_mock:
                with patch.object(MODULE, "ssh_exec", side_effect=[test_fail, test_ok, submit_ok]):
                    with patch.object(MODULE, "save_run"):
                        out = MODULE.cmd_submit_job(
                            cfg,
                            pathlib.Path.cwd(),
                            MODULE.argparse.Namespace(run_id="r2c", script_name="job.slurm", submit_arg=[]),
                        )
        self.assertEqual(out["job_id"], "789")
        self.assertIn("raised_cpus_per_task_to_5", out["applied_fixes"])
        render_mock.assert_called_once()
        repaired_args = render_mock.call_args.args[2]
        self.assertFalse(any(str(entry).startswith("modules=") for entry in repaired_args.header))

    def test_cmd_triage_failure_missing_modules(self):
        cfg = self._cfg()
        run = {
            "run_id": "r3",
            "profile_id": "gautschi-gpu",
            "remote_run_dir": "/scratch/gautschi/your-username/codex-runs/r3",
            "job_id": "300",
            "header": {"output": "slurm-%j.out", "error": "slurm-%j.err"},
        }
        with patch.object(MODULE, "load_run", return_value=run):
            with patch.object(MODULE, "status_for_job", return_value={"state": "FAILED"}):
                with patch.object(
                    MODULE,
                    "fetch_logs",
                    return_value={
                        "stdout": "",
                        "stderr": "ModuleNotFoundError: No module named 'torch'",
                        "stdout_path": "x",
                        "stderr_path": "y",
                    },
                ):
                    out = MODULE.cmd_triage_failure(
                        cfg,
                        pathlib.Path.cwd(),
                        MODULE.argparse.Namespace(run_id="r3", job_id=None, tail=100),
                    )
        self.assertEqual(out["root_cause"], "missing_python_packages")
        self.assertIn("torch", out["missing_modules"])

    def test_cmd_run_workload_exports_preflight_target_for_scratch_linked(self):
        cfg = self._cfg()
        cfg["execution"]["auto_package_repair"]["enabled"] = True
        cfg["execution"]["auto_package_repair"]["max_repairs_per_run"] = 1

        first = {
            "attempt": 1,
            "run_id": "r4",
            "profile_id": "gautschi-gpu",
            "remote_run_dir": "/scratch/gautschi/your-username/codex-runs/r4",
            "status": {"state": "FAILED"},
            "decision_trace": [],
        }
        second = {
            "attempt": 2,
            "run_id": "r4",
            "profile_id": "gautschi-gpu",
            "remote_run_dir": "/scratch/gautschi/your-username/codex-runs/r4",
            "status": {"state": "COMPLETED"},
            "decision_trace": [],
        }
        call_cfgs = []

        def fake_run(current_cfg, cwd, args, profile_override, attempt, reuse_run=False):
            call_cfgs.append(copy.deepcopy(current_cfg))
            return first if len(call_cfgs) == 1 else second

        args = MODULE.argparse.Namespace(
            profile="gautschi-gpu",
            run_id=None,
            prefix="repair",
            workload="repair linked target",
            command=["python3 main.py"],
            header=[],
            script_name="job.slurm",
            submit_arg=[],
            wait=True,
            timeout_seconds=600,
            poll_interval_seconds=20,
            fetch_logs=False,
            tail=200,
        )

        with patch.object(MODULE, "_run_workload_once", side_effect=fake_run):
            with patch.object(
                MODULE,
                "ensure_result_logs",
                return_value={"stdout": "", "stderr": "ModuleNotFoundError: No module named 'jax'"},
            ):
                with patch.object(MODULE, "extract_python_script_paths", return_value=["main.py"]):
                    with patch.object(MODULE, "extract_local_script_import_modules", return_value=["jax", "torch"]):
                        with patch.object(MODULE, "collect_repair_candidates", return_value=["jax", "torch"]):
                            with patch.object(MODULE, "extract_missing_modules", return_value=["jax"]):
                                with patch.object(
                                    MODULE,
                                    "resolve_packages_for_modules",
                                    return_value=["jax[cuda12]", "torch"],
                                ):
                                    with patch.object(
                                        MODULE,
                                        "preflight_package_repair",
                                        return_value={
                                            "success": True,
                                            "target": "/scratch/gautschi/your-username/.codex-pip-targets/gautschi-gpu",
                                            "target_source": "scratch-linked",
                                            "installed_packages": ["jax[cuda12]", "torch"],
                                            "missing_modules": [],
                                        },
                                    ):
                                        out = MODULE.cmd_run_workload(cfg, pathlib.Path.cwd(), args)

        self.assertEqual(len(call_cfgs), 2)
        export_cmd = (
            "export PYTHONPATH="
            "/scratch/gautschi/your-username/.codex-pip-targets/gautschi-gpu"
            "${PYTHONPATH:+:$PYTHONPATH}"
        )
        rerun_setup = call_cfgs[1]["profiles"]["gautschi-gpu"]["setup_commands"]
        self.assertIn(export_cmd, rerun_setup)
        self.assertIn(export_cmd, out["package_repair"]["rerun_setup_commands"])
        self.assertEqual(out["run"]["status"]["state"], "FAILED")
        self.assertEqual(out["package_repair"]["rerun"]["status"]["state"], "COMPLETED")

    def test_cmd_run_workload_timeout_on_running_job_returns_monitor_guidance(self):
        cfg = self._cfg()
        cfg["execution"]["auto_package_repair"]["enabled"] = True
        cfg["execution"]["auto_package_repair"]["max_repairs_per_run"] = 1

        first = {
            "attempt": 1,
            "run_id": "r5",
            "profile_id": "gilbreth-gpu",
            "remote_run_dir": "/scratch/gilbreth/your-username/codex-runs/r5",
            "status": {"state": "FAILED"},
            "timed_out": False,
            "decision_trace": [],
        }
        second = {
            "attempt": 2,
            "run_id": "r5",
            "profile_id": "gilbreth-gpu",
            "remote_run_dir": "/scratch/gilbreth/your-username/codex-runs/r5",
            "status": {"state": "RUNNING"},
            "timed_out": True,
            "decision_trace": [],
        }

        calls = []

        def fake_run(current_cfg, cwd, args, profile_override, attempt, reuse_run=False):
            calls.append(copy.deepcopy(current_cfg))
            return first if len(calls) == 1 else second

        args = MODULE.argparse.Namespace(
            profile="gilbreth-gpu",
            run_id=None,
            prefix="repair-timeout",
            workload="repair timeout guidance",
            command=["python3 main.py"],
            header=[],
            script_name="job.slurm",
            submit_arg=[],
            wait=True,
            timeout_seconds=120,
            poll_interval_seconds=20,
            fetch_logs=False,
            tail=200,
        )

        with patch.object(MODULE, "_run_workload_once", side_effect=fake_run):
            with patch.object(
                MODULE,
                "ensure_result_logs",
                return_value={"stdout": "", "stderr": "ModuleNotFoundError: No module named 'jax'"},
            ):
                with patch.object(MODULE, "extract_python_script_paths", return_value=["main.py"]):
                    with patch.object(MODULE, "extract_local_script_import_modules", return_value=["jax"]):
                        with patch.object(MODULE, "collect_repair_candidates", return_value=["jax"]):
                            with patch.object(MODULE, "extract_missing_modules", return_value=["jax"]):
                                with patch.object(MODULE, "resolve_packages_for_modules", return_value=["jax[cuda12]"]):
                                    with patch.object(
                                        MODULE,
                                        "preflight_package_repair",
                                        return_value={
                                            "success": True,
                                            "target": "/scratch/gilbreth/your-username/.codex-pip-targets/gilbreth-gpu-x",
                                            "target_source": "scratch-linked",
                                            "installed_packages": ["jax[cuda12]"],
                                            "missing_modules": [],
                                        },
                                    ):
                                        out = MODULE.cmd_run_workload(cfg, pathlib.Path.cwd(), args)

        self.assertEqual(out["package_repair"]["rerun"]["status"]["state"], "RUNNING")
        self.assertTrue(out["package_repair"]["rerun"]["timed_out"])
        self.assertIn("Job is still active after timeout", out["next_actions"][0])

    def test_resolve_package_matrix_gpu_prefers_pip_defaults(self):
        cfg = self._cfg()
        matrix = MODULE.resolve_package_matrix_for_modules(cfg, ["jax", "torch", "yaml"], "gautschi-gpu")
        self.assertEqual(matrix["jax"]["pip"], "jax[cuda12]")
        self.assertEqual(matrix["jax"]["conda"], "")
        self.assertEqual(matrix["torch"]["pip"], "torch")
        self.assertEqual(matrix["torch"]["conda"], "")
        self.assertEqual(matrix["yaml"]["conda"], "pyyaml")

    def test_resolve_package_matrix_supports_installer_specific_mapping(self):
        cfg = self._cfg()
        cfg["execution"]["auto_package_repair"]["profile_overrides"]["gautschi-cpu"] = {
            "module_to_package": {
                "mypkg": {
                    "conda": "mypkg-conda",
                    "pip": "mypkg-pip",
                }
            },
            "prefer_pip_modules_by_accelerator": {
                "cpu": [],
                "gpu": [],
            },
        }
        matrix = MODULE.resolve_package_matrix_for_modules(cfg, ["mypkg"], "gautschi-cpu")
        self.assertEqual(matrix["mypkg"]["conda"], "mypkg-conda")
        self.assertEqual(matrix["mypkg"]["pip"], "mypkg-pip")
        chosen = MODULE.resolve_packages_for_modules(cfg, ["mypkg"], "gautschi-cpu")
        self.assertEqual(chosen, ["mypkg-conda"])

    def test_preflight_package_repair_includes_conda_strategy_history(self):
        cfg = self._cfg()
        profile = cfg["profiles"]["gautschi-cpu"]
        matrix = {"rich": {"conda": "rich", "pip": "rich"}}
        conda_payload = {
            "installer": "conda",
            "packages": ["rich"],
            "success": True,
            "skipped": False,
            "returncode": 0,
        }
        pip_payload = {
            "success": True,
            "target": "/scratch/gautschi/your-username/.codex-pip-targets/gautschi-cpu-test",
            "target_source": "scratch-fallback",
            "installed_packages": ["rich"],
            "missing_modules": [],
            "history": [],
            "accelerator_mode": "cpu",
            "accelerator_checks": [],
        }
        ssh_results = [
            SimpleNamespace(
                returncode=0,
                stdout="CLUSTER_SLURM_CONDA_REPAIR_JSON:" + json.dumps(conda_payload),
                stderr="",
            ),
            SimpleNamespace(
                returncode=0,
                stdout=MODULE.REPAIR_RESULT_PREFIX + json.dumps(pip_payload),
                stderr="",
            ),
        ]
        with patch.object(MODULE, "ssh_exec", side_effect=ssh_results) as ssh_mock:
            out = MODULE.preflight_package_repair(
                cfg,
                "gautschi-cpu",
                profile,
                ["rich"],
                ["rich"],
                "/scratch/gautschi/your-username/codex-runs/r6",
                ["main.py"],
                package_matrix=matrix,
            )
        self.assertEqual(ssh_mock.call_count, 2)
        self.assertEqual(out["installer_order"], ["conda", "pip"])
        self.assertEqual(out["strategy_history"][0]["installer"], "conda")
        self.assertTrue(out["success"])

    def test_preflight_conda_guard_handles_non_conda_prefix(self):
        cfg = self._cfg()
        profile = cfg["profiles"]["gilbreth-gpu"]
        matrix = {"rich": {"conda": "rich", "pip": "rich"}}
        conda_payload = {
            "installer": "conda",
            "packages": ["rich"],
            "success": False,
            "skipped": True,
            "reason": "conda_prefix_not_environment",
        }
        pip_payload = {
            "success": True,
            "target": "/scratch/gilbreth/your-username/.codex-pip-targets/gilbreth-gpu-test",
            "target_source": "scratch-fallback",
            "installed_packages": ["rich"],
            "missing_modules": [],
            "history": [],
            "accelerator_mode": "gpu",
            "accelerator_checks": [],
        }
        captured_commands = []

        def fake_ssh_exec(*args, **kwargs):
            command = args[1]
            captured_commands.append(command)
            if len(captured_commands) == 1:
                return SimpleNamespace(
                    returncode=0,
                    stdout="CLUSTER_SLURM_CONDA_REPAIR_JSON:" + json.dumps(conda_payload),
                    stderr="",
                )
            return SimpleNamespace(
                returncode=0,
                stdout=MODULE.REPAIR_RESULT_PREFIX + json.dumps(pip_payload),
                stderr="",
            )

        with patch.object(MODULE, "ssh_exec", side_effect=fake_ssh_exec):
            out = MODULE.preflight_package_repair(
                cfg,
                "gilbreth-gpu",
                profile,
                ["rich"],
                ["rich"],
                "/scratch/gilbreth/your-username/codex-runs/r7",
                ["main.py"],
                package_matrix=matrix,
            )

        self.assertIn("no_conda_prefix", captured_commands[0])
        self.assertIn("conda_prefix_not_environment", captured_commands[0])
        self.assertEqual(out["strategy_history"][0]["reason"], "conda_prefix_not_environment")
        self.assertTrue(out["success"])


if __name__ == "__main__":
    unittest.main()


class Phase5TransportAndAccountingTests(unittest.TestCase):
    """Phase-5 additions: sandbox-safe known_hosts + queue-time accounting."""

    def test_transport_ssh_options_injects_env_home_known_hosts(self):
        with patch.dict(MODULE.os.environ, {"HOME": "/capsule/home"}):
            opts = MODULE.transport_ssh_options({"ssh_options": []})
        self.assertEqual(opts, ["-o", "UserKnownHostsFile=/capsule/home/.ssh/known_hosts"])

    def test_transport_ssh_options_profile_override_wins(self):
        profile = {"ssh_options": ["-o", "UserKnownHostsFile=/custom/kh", "-o", "BatchMode=yes"]}
        self.assertEqual(MODULE.transport_ssh_options(profile), profile["ssh_options"])

    def test_ssh_exec_composes_with_injected_option(self):
        captured = {}

        def fake_shell(cmd, **kwargs):
            captured["cmd"] = cmd
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(MODULE, "shell", side_effect=fake_shell), \
                patch.dict(MODULE.os.environ, {"HOME": "/capsule/home"}):
            MODULE.ssh_exec({"ssh_target": "u@h", "ssh_options": []}, "true", check=False)
        self.assertIn("UserKnownHostsFile=/capsule/home/.ssh/known_hosts", " ".join(captured["cmd"]))

    def test_job_accounting_parses_sacct_and_computes_pending(self):
        line = "2026-08-21T12:14:17|2026-08-21T12:14:46|2026-08-21T12:32:33|COMPLETED|00:17:47"
        fake = SimpleNamespace(returncode=0, stdout=line + "\n", stderr="")
        with patch.object(MODULE, "ssh_exec", return_value=fake):
            acct = MODULE.job_accounting({"ssh_target": "u@h"}, "15415580")
        self.assertEqual(acct["state"], "COMPLETED")
        self.assertEqual(acct["pending_sec"], 29.0)
        self.assertEqual(acct["elapsed"], "00:17:47")

    def test_job_accounting_unstarted_job_has_no_pending(self):
        line = "2026-08-21T12:00:16|None|2026-08-21T12:02:40|CANCELLED by 123|00:00:00"
        fake = SimpleNamespace(returncode=0, stdout=line + "\n", stderr="")
        with patch.object(MODULE, "ssh_exec", return_value=fake):
            acct = MODULE.job_accounting({"ssh_target": "u@h"}, "15415463")
        self.assertEqual(acct["state"], "CANCELLED")
        self.assertIsNone(acct["pending_sec"])

    def test_ensure_job_accounting_memoizes_and_persists(self):
        calls = []

        def fake_acct(profile, job_id):
            calls.append(job_id)
            return {"job_id": job_id, "pending_sec": 10.0, "state": "COMPLETED"}

        saved = []
        run = {"run_id": "r1"}
        with patch.object(MODULE, "job_accounting", side_effect=fake_acct), \
                patch.object(MODULE, "save_run", side_effect=lambda c, w, r: saved.append(True)):
            first = MODULE.ensure_job_accounting({}, pathlib.Path("."), run, {}, "42")
            second = MODULE.ensure_job_accounting({}, pathlib.Path("."), run, {}, "42")
        self.assertEqual(first, second)
        self.assertEqual(calls, ["42"])          # one sacct round-trip only
        self.assertEqual(len(saved), 1)          # persisted on first capture
        self.assertIn("42", run["accounting"])

    def test_ensure_job_accounting_never_raises(self):
        with patch.object(MODULE, "job_accounting", side_effect=RuntimeError("boom")):
            out = MODULE.ensure_job_accounting({}, pathlib.Path("."), {"run_id": "r"}, {}, "7")
        self.assertIsNone(out)
