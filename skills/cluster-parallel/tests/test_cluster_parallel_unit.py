"""Unit tests for cluster-parallel skill."""

import importlib.util
import json
import pathlib
import tempfile
import textwrap
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "cluster_parallel.py"
SPEC = importlib.util.spec_from_file_location("cluster_parallel", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
# Register in sys.modules before exec so dataclass resolution works on Python 3.14+
import sys as _sys
_sys.modules["cluster_parallel"] = MODULE
SPEC.loader.exec_module(MODULE)


class TestWalltimeParsing(unittest.TestCase):
    def test_hms(self):
        self.assertEqual(MODULE.parse_walltime_seconds("01:00:00"), 3600)

    def test_dhms(self):
        self.assertEqual(MODULE.parse_walltime_seconds("1-00:00:00"), 86400)

    def test_14_days(self):
        self.assertEqual(MODULE.parse_walltime_seconds("14-00:00:00"), 14 * 86400)

    def test_ms(self):
        self.assertEqual(MODULE.parse_walltime_seconds("30:00"), 1800)

    def test_invalid(self):
        with self.assertRaises(MODULE.ParallelError):
            MODULE.parse_walltime_seconds("garbage")


class TestMemParsing(unittest.TestCase):
    def test_gb(self):
        self.assertEqual(MODULE.parse_mem_gb("8G"), 8.0)

    def test_gb_suffix(self):
        self.assertEqual(MODULE.parse_mem_gb("384GB"), 384.0)

    def test_mb(self):
        self.assertAlmostEqual(MODULE.parse_mem_gb("512M"), 0.5)

    def test_tb(self):
        self.assertEqual(MODULE.parse_mem_gb("1.5TB"), 1536.0)

    def test_bare_number_treated_as_mb(self):
        """SLURM treats bare numbers as MB. 4000 (no suffix) = 4000 MB ~ 3.906 GB."""
        self.assertAlmostEqual(MODULE.parse_mem_gb("4000"), 4000.0 / 1024.0, places=3)

    def test_bare_1024_is_1gb(self):
        """1024 MB = 1 GB."""
        self.assertAlmostEqual(MODULE.parse_mem_gb("1024"), 1.0)

    def test_bare_mem_per_cpu_slurm_default(self):
        """mem_per_cpu='1024' should be 1024 MB = 1 GB."""
        self.assertAlmostEqual(MODULE.parse_mem_gb("1024"), 1.0)

    def test_invalid(self):
        with self.assertRaises(MODULE.ParallelError):
            MODULE.parse_mem_gb("lots")


class TestMemBoundaryValidation(unittest.TestCase):
    """Regression tests for memory validation against partition limits."""

    def test_bare_4000_fits_cpu_partition(self):
        """4000 (MB) = ~3.9 GB, well within 384 GB cpu partition."""
        res = MODULE.ResourceSpec(
            partition="cpu", mem="4000", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertEqual(errors, [])

    def test_bare_500000_exceeds_cpu_partition(self):
        """500000 (MB) = ~488 GB, exceeds 384 GB cpu partition."""
        res = MODULE.ResourceSpec(
            partition="cpu", mem="500000", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("384" in e or "mem" in e.lower() for e in errors))

    def test_suffixed_8g_fits(self):
        """8G explicit suffix, fits cpu partition."""
        res = MODULE.ResourceSpec(
            partition="cpu", mem="8G", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertEqual(errors, [])

    def test_suffixed_500g_exceeds(self):
        """500G exceeds 384 GB cpu partition."""
        res = MODULE.ResourceSpec(
            partition="cpu", mem="500G", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(len(errors) > 0)


class TestArrayParsing(unittest.TestCase):
    def test_simple_range(self):
        self.assertEqual(MODULE._count_array_elements("0-99"), 100)

    def test_range_with_throttle(self):
        self.assertEqual(MODULE._count_array_elements("0-99%20"), 100)

    def test_range_with_step(self):
        self.assertEqual(MODULE._count_array_elements("0-100:10"), 11)

    def test_comma_list(self):
        self.assertEqual(MODULE._count_array_elements("1,3,5,7"), 4)

    def test_throttle_extraction(self):
        self.assertEqual(MODULE._parse_array_throttle("0-99%20"), 20)

    def test_no_throttle(self):
        self.assertEqual(MODULE._parse_array_throttle("0-99"), 0)


class TestPartitionSpecs(unittest.TestCase):
    def test_known_partition(self):
        spec = MODULE.get_partition_spec("gautschi", "cpu")
        self.assertEqual(spec["cores_per_node"], 192)
        self.assertEqual(spec["mem_per_node_gb"], 384)

    def test_ai_partition(self):
        spec = MODULE.get_partition_spec("gautschi", "ai")
        self.assertEqual(spec["gpus_per_node"], 8)
        self.assertEqual(spec["gpu_type"], "h100")

    def test_unknown_cluster(self):
        with self.assertRaises(MODULE.ParallelError):
            MODULE.get_partition_spec("nonexistent", "cpu")

    def test_unknown_partition(self):
        with self.assertRaises(MODULE.ParallelError):
            MODULE.get_partition_spec("gautschi", "nonexistent")


class TestResourceValidation(unittest.TestCase):
    def test_valid_cpu_job(self):
        res = MODULE.ResourceSpec(
            partition="cpu", nodes=1, ntasks=1, cpus_per_task=4,
            mem="8G", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertEqual(errors, [])

    def test_walltime_exceeded(self):
        res = MODULE.ResourceSpec(
            partition="smallgpu", time_limit="2-00:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("exceeds" in e.lower() for e in errors))

    def test_gpu_on_cpu_partition(self):
        res = MODULE.ResourceSpec(
            partition="cpu", gpus_per_node=1,
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("gpu" in e.lower() for e in errors))

    def test_too_many_gpus(self):
        res = MODULE.ResourceSpec(
            partition="smallgpu", gpus_per_node=4,
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("gpu" in e.lower() for e in errors))

    def test_cores_exceed_node(self):
        res = MODULE.ResourceSpec(
            partition="cpu", nodes=1, ntasks=200, cpus_per_task=1,
            mem="8G", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("cores" in e.lower() for e in errors))

    def test_memory_exceeded(self):
        res = MODULE.ResourceSpec(
            partition="cpu", mem="500G", time_limit="01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("mem" in e.lower() or "384" in e for e in errors))

    def test_gpu_type_mismatch(self):
        res = MODULE.ResourceSpec(
            partition="ai", gpus_per_node=1, gpu_type="l40s",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("gpu type" in e.lower() for e in errors))


class TestRecommendPattern(unittest.TestCase):
    def test_small_tasks_fit_one_node(self):
        rec = MODULE.recommend_pattern(
            task_count=16, per_task_cores=4, per_task_mem_gb=2.0,
            per_task_time_seconds=1800, partition="cpu",
        )
        self.assertEqual(rec["pattern"], "job-steps")

    def test_many_tasks_use_array(self):
        rec = MODULE.recommend_pattern(
            task_count=100, per_task_cores=4, per_task_mem_gb=2.0,
            per_task_time_seconds=1800, partition="cpu",
        )
        self.assertEqual(rec["pattern"], "array")

    def test_many_tasks_with_reducer(self):
        rec = MODULE.recommend_pattern(
            task_count=100, per_task_cores=4, per_task_mem_gb=2.0,
            per_task_time_seconds=1800, partition="cpu", has_reducer=True,
        )
        self.assertEqual(rec["pattern"], "pipeline")

    def test_mpi_workload(self):
        rec = MODULE.recommend_pattern(
            task_count=4, per_task_cores=12, per_task_mem_gb=8.0,
            per_task_time_seconds=3600, needs_mpi=True,
        )
        self.assertEqual(rec["pattern"], "mpi")

    def test_mpi_hybrid_recommendation(self):
        rec = MODULE.recommend_pattern(
            task_count=4, per_task_cores=12, per_task_mem_gb=8.0,
            per_task_time_seconds=3600, needs_mpi=True,
        )
        self.assertEqual(rec["parameters"]["mode"], "hybrid")

    def test_gpu_single(self):
        rec = MODULE.recommend_pattern(
            task_count=1, per_task_cores=14, per_task_mem_gb=16.0,
            per_task_time_seconds=3600, partition="ai", needs_gpu=True,
        )
        self.assertEqual(rec["pattern"], "gpu-single")

    def test_gpu_multi(self):
        rec = MODULE.recommend_pattern(
            task_count=4, per_task_cores=14, per_task_mem_gb=16.0,
            per_task_time_seconds=3600, partition="ai", needs_gpu=True,
        )
        self.assertEqual(rec["pattern"], "gpu-multi")

    def test_heterogeneous(self):
        rec = MODULE.recommend_pattern(
            task_count=5, per_task_cores=4, per_task_mem_gb=8.0,
            per_task_time_seconds=1800, heterogeneous=True,
        )
        self.assertEqual(rec["pattern"], "job-farm")


class TestScriptRendering(unittest.TestCase):
    def test_render_job_steps_has_srun(self):
        tasks = ["echo task1", "echo task2", "echo task3"]
        res = MODULE.ResourceSpec(
            partition="cpu", nodes=1, ntasks=192, cpus_per_task=1,
            mem="384G", time_limit="01:00:00",
        )
        script = MODULE.render_job_steps(tasks, res, cores_per_task=4)
        self.assertIn("srun --exclusive", script)
        self.assertIn("--cpu-bind=cores", script)
        self.assertIn("#SBATCH", script)

    def test_render_gnu_parallel(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        script = MODULE.render_gnu_parallel("tasks.txt", res, jobs=48)
        self.assertIn("parallel --jobs 48", script)
        self.assertIn("#SBATCH", script)

    def test_render_array_job(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        script = MODULE.render_array_job("0-99", "echo $SLURM_ARRAY_TASK_ID", res, max_concurrent=20)
        self.assertIn("#SBATCH --array=0-99%20", script)
        self.assertIn("SLURM_ARRAY_TASK_ID", script)

    def test_render_pipeline_three_scripts(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        fan_out, reducer, launcher = MODULE.render_pipeline(
            "0-9", "echo task $SLURM_ARRAY_TASK_ID", "echo reduce", res,
        )
        self.assertIn("--array=", fan_out)
        self.assertIn("Reducer", reducer)
        self.assertIn("--dependency=afterok", launcher)

    def test_render_gpu_single_sets_partition(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="02:00:00")
        script = MODULE.render_gpu_single("python train.py", res, gpu_type="h100")
        self.assertIn("#SBATCH --partition=ai", script)
        self.assertIn("--gpus-per-node=1", script)

    def test_render_gpu_multi_sets_nodes(self):
        res = MODULE.ResourceSpec(partition="ai", time_limit="04:00:00")
        script = MODULE.render_gpu_multi("python train.py", num_gpus=4, resources=res)
        self.assertIn("--gpus-per-node=4", script)
        self.assertIn("NCCL", script)

    def test_render_gpu_multi_node(self):
        res = MODULE.ResourceSpec(partition="ai", time_limit="04:00:00")
        script = MODULE.render_gpu_multi("python train.py", num_gpus=16, resources=res)
        self.assertIn("--nodes=2", script)
        self.assertIn("MASTER_ADDR", script)

    def test_render_mpi_pure(self):
        res = MODULE.ResourceSpec(partition="cpu", mem="384G", time_limit="02:00:00")
        script = MODULE.render_mpi_job("python solve.py", 2, 192, res, threads_per_rank=1)
        self.assertIn("srun --mpi=pmix", script)
        self.assertIn("--ntasks=384", script)
        self.assertIn("Pure MPI", script)

    def test_render_mpi_hybrid(self):
        res = MODULE.ResourceSpec(partition="cpu", mem="384G", time_limit="02:00:00")
        script = MODULE.render_mpi_job("python solve.py", 2, 16, res, threads_per_rank=12)
        self.assertIn("OMP_NUM_THREADS=12", script)
        self.assertIn("Hybrid MPI", script)

    def test_render_job_farm_dispatcher(self):
        manifest = [{"name": "job1", "command": "echo 1"}]
        script = MODULE.render_job_farm(manifest, max_running=5)
        self.assertIn("MAX_RUNNING = 5", script)
        self.assertIn("squeue", script)
        self.assertIn("sacct", script)


class TestPlanValidation(unittest.TestCase):
    def test_valid_plan(self):
        plan = MODULE.ParallelPlan(
            workload="test",
            pattern="array",
            cluster="gautschi",
            jobs=[
                MODULE.JobSpec(
                    name="sweep",
                    pattern="array",
                    resources={
                        "partition": "cpu",
                        "nodes": 1, "ntasks": 1, "cpus_per_task": 4,
                        "mem": "8G", "time_limit": "01:00:00",
                        "gpus": 0, "gpus_per_node": 0, "gpu_type": "",
                        "mem_per_cpu": "", "account": "", "qos": "normal",
                        "constraint": "",
                    },
                    array_spec="0-99%20",
                ),
            ],
        )
        plan = MODULE.validate_plan(plan)
        self.assertEqual(plan.validation_errors, [])
        self.assertGreater(plan.cost_estimate["total_core_hours"], 0)

    def test_invalid_plan_gpu_on_cpu(self):
        plan = MODULE.ParallelPlan(
            workload="bad",
            cluster="gautschi",
            jobs=[
                MODULE.JobSpec(
                    name="bad-gpu",
                    resources={
                        "partition": "cpu",
                        "nodes": 1, "ntasks": 1, "cpus_per_task": 4,
                        "mem": "8G", "time_limit": "01:00:00",
                        "gpus": 0, "gpus_per_node": 1, "gpu_type": "",
                        "mem_per_cpu": "", "account": "", "qos": "normal",
                        "constraint": "",
                    },
                ),
            ],
        )
        plan = MODULE.validate_plan(plan)
        self.assertTrue(len(plan.validation_errors) > 0)

    def test_empty_plan(self):
        plan = MODULE.ParallelPlan()
        plan = MODULE.validate_plan(plan)
        self.assertIn("Plan has no jobs", plan.validation_errors)


class TestCostEstimation(unittest.TestCase):
    def test_simple_cost(self):
        plan = MODULE.ParallelPlan(
            jobs=[
                MODULE.JobSpec(
                    name="test",
                    resources={
                        "partition": "cpu", "nodes": 1, "ntasks": 1,
                        "cpus_per_task": 4, "mem": "8G",
                        "time_limit": "01:00:00", "gpus": 0,
                        "gpus_per_node": 0, "gpu_type": "",
                    },
                    array_spec="0-9",
                ),
            ],
        )
        cost = MODULE.estimate_cost(plan)
        # 10 array elements * 4 cores * 1 hour = 40 core-hours
        self.assertEqual(cost["total_core_hours"], 40.0)
        self.assertEqual(cost["total_jobs"], 10)

    def test_gpu_cost(self):
        plan = MODULE.ParallelPlan(
            jobs=[
                MODULE.JobSpec(
                    name="gpu-test",
                    resources={
                        "partition": "ai", "nodes": 1, "ntasks": 1,
                        "cpus_per_task": 14, "mem": "128G",
                        "time_limit": "02:00:00", "gpus": 0,
                        "gpus_per_node": 4, "gpu_type": "h100",
                    },
                ),
            ],
        )
        cost = MODULE.estimate_cost(plan)
        self.assertEqual(cost["total_gpu_hours"], 8.0)  # 4 GPUs * 2 hours


class TestSbatchHeader(unittest.TestCase):
    def test_basic_header(self):
        res = MODULE.ResourceSpec(
            partition="cpu", nodes=1, ntasks=1, cpus_per_task=4,
            mem="8G", time_limit="01:00:00",
        )
        header = MODULE._sbatch_header(res, job_name="test")
        self.assertIn("#!/bin/bash", header)
        self.assertIn("#SBATCH --partition=cpu", header)
        self.assertIn("#SBATCH --nodes=1", header)
        self.assertIn("#SBATCH --cpus-per-task=4", header)
        self.assertIn("#SBATCH --mem=8G", header)
        self.assertIn("#SBATCH --time=01:00:00", header)

    def test_gpu_header(self):
        res = MODULE.ResourceSpec(
            partition="ai", gpus_per_node=4, cpus_per_task=14,
            time_limit="02:00:00",
        )
        header = MODULE._sbatch_header(res)
        self.assertIn("--gpus-per-node=4", header)

    def test_array_header(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        header = MODULE._sbatch_header(res, array_spec="0-99%20")
        self.assertIn("#SBATCH --array=0-99%20", header)

    def test_exclusive_flag(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        header = MODULE._sbatch_header(res, exclusive=True)
        self.assertIn("#SBATCH --exclusive", header)

    def test_no_exclusive_by_default(self):
        res = MODULE.ResourceSpec(partition="cpu", time_limit="01:00:00")
        header = MODULE._sbatch_header(res)
        self.assertNotIn("--exclusive", header)


class TestExclusiveInRenderers(unittest.TestCase):
    """Verify --exclusive is set for node-filling patterns."""

    def test_job_steps_uses_exclusive(self):
        tasks = ["echo task1", "echo task2"]
        res = MODULE.ResourceSpec(
            partition="cpu", nodes=1, ntasks=192, cpus_per_task=1,
            mem="384G", time_limit="01:00:00",
        )
        script = MODULE.render_job_steps(tasks, res, cores_per_task=4)
        self.assertIn("#SBATCH --exclusive", script)

    def test_gpu_multi_full_node_uses_exclusive(self):
        res = MODULE.ResourceSpec(partition="ai", time_limit="04:00:00")
        script = MODULE.render_gpu_multi("python train.py", num_gpus=8, resources=res)
        self.assertIn("#SBATCH --exclusive", script)

    def test_gpu_multi_partial_node_no_exclusive(self):
        res = MODULE.ResourceSpec(partition="ai", time_limit="04:00:00")
        script = MODULE.render_gpu_multi("python train.py", num_gpus=4, resources=res)
        self.assertNotIn("--exclusive", script)


class TestSmallgpuWalltime(unittest.TestCase):
    """Verify smallgpu partition max walltime is 24 hours."""

    def test_smallgpu_24h_allowed(self):
        res = MODULE.ResourceSpec(
            partition="smallgpu", gpus_per_node=1, time_limit="23:59:59",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        walltime_errors = [e for e in errors if "exceeds" in e.lower() and "walltime" in e.lower()]
        self.assertEqual(walltime_errors, [])

    def test_smallgpu_25h_rejected(self):
        res = MODULE.ResourceSpec(
            partition="smallgpu", gpus_per_node=1, time_limit="1-01:00:00",
        )
        errors = MODULE.validate_resources(res, "gautschi")
        self.assertTrue(any("exceeds" in e.lower() for e in errors))


if __name__ == "__main__":
    unittest.main()
