#!/usr/bin/env python3
"""Cluster-parallel skill: parallel workload planning and script generation.

Generates job plans and SLURM scripts for parallel workloads.
Actual submission is delegated to cluster-slurm.

Patterns supported:
  - job-steps:    Intra-node task packing via srun --exclusive
  - gnu-parallel: Intra-node task packing via GNU parallel (CPU fallback)
  - array:        SLURM array jobs for embarrassingly parallel work
  - pipeline:     Fan-out array + fan-in reducer with --dependency
  - gpu-single:   Single-GPU job
  - gpu-multi:    Multi-GPU job (single or multi-node)
  - mpi:          MPI job with optional hybrid MPI+OpenMP
  - job-farm:     Multi-submission dispatcher for heterogeneous tasks
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import shlex
import sys
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Gautschi cluster specs
# ---------------------------------------------------------------------------

CLUSTER_SPECS: dict[str, dict[str, Any]] = {
    "gautschi": {
        "partitions": {
            "cpu": {
                "nodes": 336,
                "cores_per_node": 192,
                "mem_per_node_gb": 384,
                "mem_per_core_gb": 2,
                "gpus_per_node": 0,
                "gpu_type": None,
                "max_walltime": "14-00:00:00",
                "max_walltime_seconds": 14 * 24 * 3600,
                "qos_options": ["normal", "standby"],
            },
            "ai": {
                "nodes": 20,
                "cores_per_node": 112,
                "mem_per_node_gb": 1024,
                "mem_per_core_gb": 9,
                "gpus_per_node": 8,
                "gpu_type": "h100",
                "max_walltime": "14-00:00:00",
                "max_walltime_seconds": 14 * 24 * 3600,
                "qos_options": ["normal", "preemptible"],
            },
            "smallgpu": {
                "nodes": 6,
                "cores_per_node": 128,
                "mem_per_node_gb": 384,
                "mem_per_core_gb": 3,
                "gpus_per_node": 2,
                "gpu_type": "l40s",
                "max_walltime": "1-00:00:00",
                "max_walltime_seconds": 24 * 3600,
                "qos_options": ["normal"],
            },
            "highmem": {
                "nodes": 6,
                "cores_per_node": 192,
                "mem_per_node_gb": 1536,
                "mem_per_core_gb": 8,
                "gpus_per_node": 0,
                "gpu_type": None,
                "max_walltime": "1-00:00:00",
                "max_walltime_seconds": 24 * 3600,
                "qos_options": ["normal"],
            },
            "profiling": {
                "nodes": 2,
                "cores_per_node": 192,
                "mem_per_node_gb": 384,
                "mem_per_core_gb": 2,
                "gpus_per_node": 0,
                "gpu_type": None,
                "max_walltime": "1-00:00:00",
                "max_walltime_seconds": 24 * 3600,
                "qos_options": ["normal"],
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ResourceSpec:
    """Per-job resource specification."""
    partition: str = "cpu"
    nodes: int = 1
    ntasks: int = 1
    cpus_per_task: int = 4
    mem: str = "8G"
    mem_per_cpu: str = ""
    gpus: int = 0
    gpus_per_node: int = 0
    gpu_type: str = ""
    time_limit: str = "01:00:00"
    account: str = ""
    qos: str = "normal"
    constraint: str = ""


@dataclass
class AggregateEnvelope:
    """Aggregate resource limits for the entire parallel workload."""
    max_running_jobs: int = 10
    max_pending_jobs: int = 20
    max_array_concurrency: int = 20
    max_total_nodes: int = 4
    max_total_cores: int = 384
    max_total_gpus: int = 4
    max_core_hours: float = 1000.0
    max_gpu_hours: float = 100.0
    max_submit_rate_per_min: int = 30


@dataclass
class FailurePolicy:
    """How to handle failures in parallel workloads."""
    max_retries: int = 2
    failure_budget: float = 0.1
    fail_fast: bool = False


@dataclass
class JobSpec:
    """Single job in a parallel plan."""
    name: str = ""
    pattern: str = ""
    script_body: str = ""
    resources: dict[str, Any] = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    array_spec: str = ""
    is_reducer: bool = False


@dataclass
class ParallelPlan:
    """Complete parallel workload plan."""
    workload: str = ""
    pattern: str = ""
    cluster: str = "gautschi"
    jobs: list[JobSpec] = field(default_factory=list)
    envelope: AggregateEnvelope = field(default_factory=AggregateEnvelope)
    failure_policy: FailurePolicy = field(default_factory=FailurePolicy)
    validation_errors: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    cost_estimate: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ParallelError(Exception):
    """Raised for planning/validation errors."""


# ---------------------------------------------------------------------------
# Time parsing
# ---------------------------------------------------------------------------

def parse_walltime_seconds(walltime: str) -> int:
    """Parse SLURM walltime string to seconds.

    Supports formats: HH:MM:SS, D-HH:MM:SS, MM:SS
    """
    m = re.match(r"^(\d+)-(\d+):(\d+):(\d+)$", walltime)
    if m:
        days, hours, mins, secs = int(m[1]), int(m[2]), int(m[3]), int(m[4])
        return days * 86400 + hours * 3600 + mins * 60 + secs
    m = re.match(r"^(\d+):(\d+):(\d+)$", walltime)
    if m:
        hours, mins, secs = int(m[1]), int(m[2]), int(m[3])
        return hours * 3600 + mins * 60 + secs
    m = re.match(r"^(\d+):(\d+)$", walltime)
    if m:
        mins, secs = int(m[1]), int(m[2])
        return mins * 60 + secs
    raise ParallelError(f"Cannot parse walltime: {walltime!r}")


def parse_mem_gb(mem_str: str) -> float:
    """Parse memory string like '8G', '384GB', '512M' to GB.

    Bare numbers without a suffix are treated as MB, consistent with SLURM
    defaults for --mem and --mem-per-cpu.
    """
    mem_str = mem_str.strip().upper()
    m = re.match(r"^([\d.]+)\s*(G|GB|M|MB|T|TB)?$", mem_str)
    if not m:
        raise ParallelError(f"Cannot parse memory: {mem_str!r}")
    val = float(m[1])
    unit = m[2]
    if unit is None:
        # SLURM default: bare numbers are MB
        return val / 1024.0
    if unit in ("M", "MB"):
        return val / 1024.0
    if unit in ("T", "TB"):
        return val * 1024.0
    return val


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def get_partition_spec(cluster: str, partition: str) -> dict[str, Any]:
    """Get partition specs for a cluster."""
    specs = CLUSTER_SPECS.get(cluster)
    if not specs:
        raise ParallelError(f"Unknown cluster: {cluster!r}. Known: {list(CLUSTER_SPECS)}")
    pspec = specs["partitions"].get(partition)
    if not pspec:
        raise ParallelError(
            f"Unknown partition {partition!r} on {cluster}. "
            f"Known: {list(specs['partitions'])}"
        )
    return pspec


def validate_resources(
    resources: ResourceSpec,
    cluster: str,
) -> list[str]:
    """Validate a ResourceSpec against cluster partition limits.

    Returns list of error strings (empty = valid).
    """
    errors: list[str] = []
    pspec = get_partition_spec(cluster, resources.partition)

    # Walltime
    wt_secs = parse_walltime_seconds(resources.time_limit)
    if wt_secs > pspec["max_walltime_seconds"]:
        errors.append(
            f"Walltime {resources.time_limit} exceeds partition "
            f"{resources.partition} max {pspec['max_walltime']}"
        )

    # Cores per node
    total_cores_per_node = resources.ntasks * resources.cpus_per_task
    if resources.nodes == 1 and total_cores_per_node > pspec["cores_per_node"]:
        errors.append(
            f"Requesting {total_cores_per_node} cores/node but "
            f"{resources.partition} has {pspec['cores_per_node']} cores/node"
        )

    # Memory per node
    if resources.mem:
        mem_gb = parse_mem_gb(resources.mem)
        if mem_gb > pspec["mem_per_node_gb"]:
            errors.append(
                f"Requesting {resources.mem} but {resources.partition} "
                f"has {pspec['mem_per_node_gb']} GB/node"
            )

    # GPUs
    gpu_req = max(resources.gpus, resources.gpus_per_node)
    if gpu_req > 0 and pspec["gpus_per_node"] == 0:
        errors.append(
            f"Requesting GPUs on non-GPU partition {resources.partition}"
        )
    if gpu_req > pspec["gpus_per_node"]:
        errors.append(
            f"Requesting {gpu_req} GPUs/node but {resources.partition} "
            f"has {pspec['gpus_per_node']} GPUs/node"
        )

    # GPU type mismatch
    if resources.gpu_type and pspec["gpu_type"]:
        if resources.gpu_type.lower() != pspec["gpu_type"].lower():
            errors.append(
                f"Requested GPU type {resources.gpu_type} but "
                f"{resources.partition} has {pspec['gpu_type']}"
            )

    return errors


def validate_plan(plan: ParallelPlan) -> ParallelPlan:
    """Validate a complete parallel plan. Populates validation_errors/warnings."""
    plan.validation_errors = []
    plan.validation_warnings = []

    if not plan.jobs:
        plan.validation_errors.append("Plan has no jobs")
        return plan

    total_nodes = 0
    total_cores = 0
    total_gpus = 0
    total_core_hours = 0.0
    total_gpu_hours = 0.0

    for job in plan.jobs:
        res = ResourceSpec(**job.resources) if isinstance(job.resources, dict) else job.resources
        errs = validate_resources(res, plan.cluster)
        for e in errs:
            plan.validation_errors.append(f"[{job.name}] {e}")

        wt_hours = parse_walltime_seconds(res.time_limit) / 3600.0
        job_cores = res.nodes * res.ntasks * res.cpus_per_task
        job_gpus = res.nodes * max(res.gpus, res.gpus_per_node)

        # Array jobs multiply resources
        array_count = 1
        if job.array_spec:
            array_count = _count_array_elements(job.array_spec)

        total_nodes += res.nodes * array_count
        total_cores += job_cores * array_count
        total_gpus += job_gpus * array_count
        total_core_hours += job_cores * wt_hours * array_count
        total_gpu_hours += job_gpus * wt_hours * array_count

    env = plan.envelope

    # Check aggregate envelope (peak concurrent, not total)
    # For arrays with throttling, use the throttle value
    peak_concurrent_jobs = 0
    for job in plan.jobs:
        if job.array_spec:
            throttle = _parse_array_throttle(job.array_spec)
            peak_concurrent_jobs += throttle if throttle else _count_array_elements(job.array_spec)
        else:
            peak_concurrent_jobs += 1

    if peak_concurrent_jobs > env.max_running_jobs:
        plan.validation_warnings.append(
            f"Peak concurrent jobs ({peak_concurrent_jobs}) may exceed "
            f"max_running_jobs ({env.max_running_jobs})"
        )

    if total_core_hours > env.max_core_hours:
        plan.validation_warnings.append(
            f"Estimated core-hours ({total_core_hours:.1f}) exceeds "
            f"max_core_hours ({env.max_core_hours})"
        )

    if total_gpu_hours > env.max_gpu_hours:
        plan.validation_warnings.append(
            f"Estimated GPU-hours ({total_gpu_hours:.1f}) exceeds "
            f"max_gpu_hours ({env.max_gpu_hours})"
        )

    # Cost estimate
    plan.cost_estimate = {
        "total_core_hours": round(total_core_hours, 2),
        "total_gpu_hours": round(total_gpu_hours, 2),
        "peak_concurrent_jobs": peak_concurrent_jobs,
        "total_jobs": sum(
            _count_array_elements(j.array_spec) if j.array_spec else 1
            for j in plan.jobs
        ),
    }

    return plan


def _count_array_elements(array_spec: str) -> int:
    """Count elements in a SLURM array spec like '0-99%20' or '1,3,5,7'."""
    # Strip throttle
    spec = array_spec.split("%")[0]
    total = 0
    for part in spec.split(","):
        part = part.strip()
        m = re.match(r"^(\d+)-(\d+)(?::(\d+))?$", part)
        if m:
            lo, hi = int(m[1]), int(m[2])
            step = int(m[3]) if m[3] else 1
            total += len(range(lo, hi + 1, step))
        elif part.isdigit():
            total += 1
        else:
            total += 1  # unknown, assume 1
    return max(total, 1)


def _parse_array_throttle(array_spec: str) -> int:
    """Extract throttle from array spec like '0-99%20'. Returns 0 if none."""
    if "%" in array_spec:
        try:
            return int(array_spec.split("%")[1])
        except (ValueError, IndexError):
            return 0
    return 0


# ---------------------------------------------------------------------------
# Script rendering
# ---------------------------------------------------------------------------

def _sbatch_header(resources: ResourceSpec, job_name: str = "parallel",
                   output_pattern: str = "slurm-%j.out",
                   error_pattern: str = "slurm-%j.err",
                   array_spec: str = "",
                   exclusive: bool = False) -> str:
    """Render #SBATCH header lines from a ResourceSpec."""
    lines = ["#!/bin/bash"]
    lines.append(f"#SBATCH --job-name={shlex.quote(job_name)}")
    lines.append(f"#SBATCH --partition={resources.partition}")
    if resources.account:
        lines.append(f"#SBATCH --account={resources.account}")
    if resources.qos and resources.qos != "normal":
        lines.append(f"#SBATCH --qos={resources.qos}")
    lines.append(f"#SBATCH --nodes={resources.nodes}")
    lines.append(f"#SBATCH --ntasks={resources.ntasks}")
    lines.append(f"#SBATCH --cpus-per-task={resources.cpus_per_task}")
    if resources.mem:
        lines.append(f"#SBATCH --mem={resources.mem}")
    elif resources.mem_per_cpu:
        lines.append(f"#SBATCH --mem-per-cpu={resources.mem_per_cpu}")
    lines.append(f"#SBATCH --time={resources.time_limit}")
    if resources.gpus_per_node > 0:
        lines.append(f"#SBATCH --gpus-per-node={resources.gpus_per_node}")
    elif resources.gpus > 0:
        lines.append(f"#SBATCH --gpus={resources.gpus}")
    if exclusive:
        lines.append("#SBATCH --exclusive")
    if resources.constraint:
        lines.append(f"#SBATCH --constraint={resources.constraint}")
    lines.append(f"#SBATCH --output={output_pattern}")
    lines.append(f"#SBATCH --error={error_pattern}")
    if array_spec:
        lines.append(f"#SBATCH --array={array_spec}")
    return "\n".join(lines)


def render_job_steps(
    tasks: list[str],
    resources: ResourceSpec,
    cores_per_task: int = 4,
    job_name: str = "task-pack",
) -> str:
    """Render intra-node task packing using srun --exclusive job steps.

    Each task gets its own srun step with exclusive CPU allocation.
    """
    pspec = get_partition_spec("gautschi", resources.partition)
    max_concurrent = pspec["cores_per_node"] // cores_per_task

    # Request exclusive node access for task packing (avoids interference)
    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%j.out",
        error_pattern="slurm-%j.err",
        exclusive=True,
    )

    body_lines = [
        "",
        f"# Intra-node task packing: {len(tasks)} tasks, {cores_per_task} cores each",
        f"# Max concurrent on this node: {max_concurrent}",
        "",
        "set -euo pipefail",
        "",
        "TASK_LOG_DIR=\"${SLURM_SUBMIT_DIR}/task-logs-${SLURM_JOB_ID}\"",
        "mkdir -p \"$TASK_LOG_DIR\"",
        "",
        "# Launch tasks as background srun job steps",
        "PIDS=()",
        "TASK_ID=0",
    ]

    for i, task in enumerate(tasks):
        safe_cmd = task.replace('"', '\\"')
        body_lines.extend([
            f"",
            f"# Task {i}",
            f"srun --exclusive --ntasks=1 --cpus-per-task={cores_per_task} \\",
            f"  --cpu-bind=cores \\",
            f"  bash -c {shlex.quote(safe_cmd)} \\",
            f"  > \"$TASK_LOG_DIR/task-{i}.out\" 2> \"$TASK_LOG_DIR/task-{i}.err\" &",
            f"PIDS+=($!)",
        ])

        # Throttle: wait if we hit max concurrent
        if (i + 1) % max_concurrent == 0 and i + 1 < len(tasks):
            body_lines.extend([
                "",
                "# Wait for current batch before launching next",
                "for pid in \"${PIDS[@]}\"; do wait \"$pid\"; done",
                "PIDS=()",
            ])

    body_lines.extend([
        "",
        "# Wait for all remaining tasks",
        "FAILURES=0",
        "for pid in \"${PIDS[@]}\"; do",
        "  wait \"$pid\" || FAILURES=$((FAILURES + 1))",
        "done",
        "",
        "echo \"All tasks complete. Failures: $FAILURES\"",
        "",
        "# Write summary",
        "python3 -c \"",
        "import json, glob, os",
        "results = []",
        "for f in sorted(glob.glob(os.path.join('$TASK_LOG_DIR', 'task-*.out'))):",
        "    tid = os.path.basename(f).replace('task-','').replace('.out','')",
        "    results.append({'task_id': int(tid), 'stdout_file': f})",
        "json.dump({'tasks': results, 'total': len(results)}, open('parallel_results.json','w'), indent=2)",
        "\"",
        "",
        "exit $FAILURES",
    ])

    return header + "\n" + "\n".join(body_lines) + "\n"


def render_gnu_parallel(
    task_file: str,
    resources: ResourceSpec,
    jobs: int = 0,
    job_name: str = "gnu-parallel",
) -> str:
    """Render GNU parallel job script (CPU-only fallback)."""
    if jobs <= 0:
        jobs = resources.ntasks * resources.cpus_per_task

    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%j.out",
        error_pattern="slurm-%j.err",
    )

    body = f"""
# GNU Parallel task packing: {jobs} concurrent jobs
# Task file: {task_file} (one command per line)

set -euo pipefail

module load parallel 2>/dev/null || true

TASK_LOG_DIR="${{SLURM_SUBMIT_DIR}}/task-logs-${{SLURM_JOB_ID}}"
mkdir -p "$TASK_LOG_DIR"

parallel --jobs {jobs} \\
  --results "$TASK_LOG_DIR" \\
  --joblog "$TASK_LOG_DIR/joblog.txt" \\
  --bar \\
  < {shlex.quote(task_file)}

echo "GNU Parallel complete. See $TASK_LOG_DIR/joblog.txt for summary."
"""
    return header + "\n" + body


def render_array_job(
    array_range: str,
    command_template: str,
    resources: ResourceSpec,
    max_concurrent: int = 20,
    job_name: str = "array-job",
) -> str:
    """Render SLURM array job script."""
    array_spec = f"{array_range}%{max_concurrent}" if max_concurrent > 0 else array_range

    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%A_%a.out",
        error_pattern="slurm-%A_%a.err",
        array_spec=array_spec,
    )

    body = f"""
# SLURM Array Job
# Array range: {array_range}, max concurrent: {max_concurrent}
# Each element gets its own allocation

set -euo pipefail

echo "Array job $SLURM_ARRAY_JOB_ID, task $SLURM_ARRAY_TASK_ID on $(hostname)"
echo "Start: $(date --iso-8601=seconds)"

{command_template}

EXIT_CODE=$?
echo "End: $(date --iso-8601=seconds), exit code: $EXIT_CODE"
exit $EXIT_CODE
"""
    return header + "\n" + body


def render_pipeline(
    fan_out_array: str,
    fan_out_command: str,
    reduce_command: str,
    resources: ResourceSpec,
    max_concurrent: int = 20,
    job_name_prefix: str = "pipeline",
    reduce_resources: ResourceSpec | None = None,
) -> tuple[str, str, str]:
    """Render fan-out/fan-in pipeline.

    Returns (fan_out_script, reduce_script, launcher_script).
    The launcher submits fan-out, captures its job ID, then submits
    the reducer with --dependency=afterok:<jobid>.
    """
    if reduce_resources is None:
        reduce_resources = copy.deepcopy(resources)
        reduce_resources.ntasks = 1
        reduce_resources.cpus_per_task = min(16, resources.cpus_per_task * 4)

    fan_out_script = render_array_job(
        array_range=fan_out_array,
        command_template=fan_out_command,
        resources=resources,
        max_concurrent=max_concurrent,
        job_name=f"{job_name_prefix}-fanout",
    )

    reduce_header = _sbatch_header(
        reduce_resources,
        job_name=f"{job_name_prefix}-reduce",
        output_pattern="slurm-%j-reduce.out",
        error_pattern="slurm-%j-reduce.err",
    )

    reduce_script = reduce_header + f"""

# Reducer / aggregation step
# Runs after all fan-out tasks complete

set -euo pipefail

echo "Reducer starting on $(hostname) at $(date --iso-8601=seconds)"

{reduce_command}

echo "Reducer complete at $(date --iso-8601=seconds)"
"""

    launcher = f"""#!/bin/bash
# Pipeline launcher: fan-out then reduce
# Submit this script to launch the full pipeline

set -euo pipefail

FANOUT_JOBID=$(sbatch --parsable {job_name_prefix}-fanout.slurm)
echo "Fan-out submitted: job $FANOUT_JOBID"

REDUCE_JOBID=$(sbatch --parsable --dependency=afterok:$FANOUT_JOBID {job_name_prefix}-reduce.slurm)
echo "Reducer submitted: job $REDUCE_JOBID (depends on $FANOUT_JOBID)"

echo '{{"pipeline": "{job_name_prefix}", "fanout_job": "'$FANOUT_JOBID'", "reduce_job": "'$REDUCE_JOBID'"}}' > pipeline_plan.json
echo "Pipeline plan written to pipeline_plan.json"
"""
    return fan_out_script, reduce_script, launcher


def render_gpu_single(
    command: str,
    resources: ResourceSpec,
    gpu_type: str = "h100",
    job_name: str = "gpu-single",
) -> str:
    """Render single-GPU job script."""
    if gpu_type.lower() == "h100":
        if resources.partition == "cpu":
            resources.partition = "ai"
        if resources.gpus_per_node == 0:
            resources.gpus_per_node = 1
        if resources.cpus_per_task < 14:
            resources.cpus_per_task = 14
    elif gpu_type.lower() == "l40s":
        if resources.partition == "cpu":
            resources.partition = "smallgpu"
        if resources.gpus_per_node == 0:
            resources.gpus_per_node = 1

    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%j.out",
        error_pattern="slurm-%j.err",
    )

    body = f"""
# Single-GPU job on {gpu_type.upper()}

set -euo pipefail

echo "GPU job on $(hostname)"
echo "CUDA devices:"
nvidia-smi -L

# JAX GPU configuration
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${{CUDA_HOME:-/usr/local/cuda}}"
export JAX_PLATFORMS="gpu"

# Verify GPU visibility
python3 -c "
try:
    import jax
    print(f'JAX devices: {{jax.devices()}}')
    print(f'GPU count: {{jax.device_count()}}')
except ImportError:
    pass
try:
    import torch
    print(f'PyTorch CUDA: {{torch.cuda.is_available()}}')
    if torch.cuda.is_available():
        print(f'GPU: {{torch.cuda.get_device_name(0)}}')
except ImportError:
    pass
" 2>/dev/null || true

echo "Starting workload at $(date --iso-8601=seconds)"
{command}
echo "Workload complete at $(date --iso-8601=seconds)"
"""
    return header + "\n" + body


def render_gpu_multi(
    command: str,
    num_gpus: int,
    resources: ResourceSpec,
    gpu_type: str = "h100",
    job_name: str = "gpu-multi",
) -> str:
    """Render multi-GPU job script (single or multi-node)."""
    pspec = get_partition_spec("gautschi", resources.partition if resources.partition != "cpu" else "ai")
    gpus_per_node = pspec["gpus_per_node"]
    num_nodes = math.ceil(num_gpus / gpus_per_node)
    gpus_this_node = min(num_gpus, gpus_per_node)

    if resources.partition == "cpu":
        resources.partition = "ai"
    resources.nodes = num_nodes
    resources.gpus_per_node = gpus_this_node
    resources.ntasks = num_gpus  # one task per GPU
    resources.cpus_per_task = max(resources.cpus_per_task, 14)

    # Request exclusive node access when filling all GPUs on a node
    use_exclusive = gpus_this_node == gpus_per_node
    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%j.out",
        error_pattern="slurm-%j.err",
        exclusive=use_exclusive,
    )

    multi_node_section = ""
    if num_nodes > 1:
        multi_node_section = """
# Multi-node distributed setup
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
"""

    body = f"""
# Multi-GPU job: {num_gpus} x {gpu_type.upper()} across {num_nodes} node(s)

set -euo pipefail

echo "Multi-GPU job on $(hostname)"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "Tasks: $SLURM_NTASKS"
nvidia-smi -L
{multi_node_section}
# JAX multi-GPU configuration
export XLA_FLAGS="--xla_gpu_cuda_data_dir=${{CUDA_HOME:-/usr/local/cuda}}"
export JAX_PLATFORMS="gpu"

# NCCL tuning for InfiniBand
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_DEBUG=WARN

echo "Starting multi-GPU workload at $(date --iso-8601=seconds)"

# Launch with srun for proper GPU binding
srun --ntasks={num_gpus} --gpus-per-task=1 --cpu-bind=cores \\
  bash -c '{command}'

echo "Multi-GPU workload complete at $(date --iso-8601=seconds)"
"""
    return header + "\n" + body


def render_mpi_job(
    command: str,
    num_nodes: int,
    ranks_per_node: int,
    resources: ResourceSpec,
    threads_per_rank: int = 1,
    job_name: str = "mpi-job",
) -> str:
    """Render MPI job script with optional hybrid MPI+OpenMP."""
    total_ranks = num_nodes * ranks_per_node
    is_hybrid = threads_per_rank > 1

    resources.nodes = num_nodes
    resources.ntasks = total_ranks
    resources.cpus_per_task = threads_per_rank

    header = _sbatch_header(
        resources, job_name=job_name,
        output_pattern="slurm-%j.out",
        error_pattern="slurm-%j.err",
    )

    hybrid_section = ""
    if is_hybrid:
        hybrid_section = f"""
# Hybrid MPI + OpenMP configuration
export OMP_NUM_THREADS={threads_per_rank}
export OMP_PROC_BIND=spread
export OMP_PLACES=threads
"""

    body = f"""
# MPI job: {total_ranks} ranks across {num_nodes} node(s)
# Ranks per node: {ranks_per_node}
# Threads per rank: {threads_per_rank}
{"# Mode: Hybrid MPI + OpenMP" if is_hybrid else "# Mode: Pure MPI"}

set -euo pipefail

echo "MPI job on $(hostname)"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "Total ranks: $SLURM_NTASKS"
{hybrid_section}
echo "Starting MPI workload at $(date --iso-8601=seconds)"

# Use srun for PMIx-compatible launch
srun --mpi=pmix \\
  --ntasks={total_ranks} \\
  --ntasks-per-node={ranks_per_node} \\
  --cpus-per-task={threads_per_rank} \\
  --cpu-bind=cores \\
  --distribution=block:cyclic \\
  {command}

echo "MPI workload complete at $(date --iso-8601=seconds)"
"""
    return header + "\n" + body


def render_job_farm(
    manifest: list[dict[str, Any]],
    max_running: int = 10,
    max_pending: int = 20,
    job_name_prefix: str = "farm",
) -> str:
    """Render a job farm dispatcher script.

    The manifest is a list of dicts, each with:
      - name: str
      - command: str
      - partition: str
      - time_limit: str
      - cpus: int
      - mem: str
      - gpus: int (optional)
    """
    manifest_json = json.dumps(manifest, indent=2)

    script = f"""#!/usr/bin/env python3
\"\"\"Job farm dispatcher: submits heterogeneous tasks with rate limiting.

Generated by cluster-parallel. Submit individual jobs via cluster-slurm.
\"\"\"

import json
import subprocess
import sys
import time

MAX_RUNNING = {max_running}
MAX_PENDING = {max_pending}
POLL_INTERVAL = 30  # seconds
MAX_SUBMIT_PER_MINUTE = 10

MANIFEST = {manifest_json}


def count_user_jobs():
    \"\"\"Count running and pending jobs for current user.\"\"\"
    result = subprocess.run(
        ["squeue", "--me", "--noheader", "-o", "%T"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        return 0, 0
    states = result.stdout.strip().split("\\n") if result.stdout.strip() else []
    running = sum(1 for s in states if s.strip() == "RUNNING")
    pending = sum(1 for s in states if s.strip() == "PENDING")
    return running, pending


def submit_job(task):
    \"\"\"Submit a single job, return job ID or None.\"\"\"
    script_name = f"{{task['name']}}.slurm"
    # Write job script
    with open(script_name, "w") as f:
        f.write(task.get("script_body", "#!/bin/bash\\n" + task["command"]))
    result = subprocess.run(
        ["sbatch", "--parsable", script_name],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        return result.stdout.strip()
    print(f"WARN: Failed to submit {{task['name']}}: {{result.stderr}}", file=sys.stderr)
    return None


def main():
    submitted = []
    pending_tasks = list(MANIFEST)
    completed = []
    failed = []

    print(f"Job farm: {{len(pending_tasks)}} tasks to submit")

    while pending_tasks or submitted:
        running, pending = count_user_jobs()

        # Submit new jobs if within limits
        submitted_this_round = 0
        while (pending_tasks
               and running + len(submitted) < MAX_RUNNING
               and pending < MAX_PENDING
               and submitted_this_round < MAX_SUBMIT_PER_MINUTE):
            task = pending_tasks.pop(0)
            job_id = submit_job(task)
            if job_id:
                submitted.append({{"task": task, "job_id": job_id}})
                submitted_this_round += 1
                print(f"Submitted {{task['name']}} as job {{job_id}}")

        # Check completed jobs
        still_active = []
        for entry in submitted:
            result = subprocess.run(
                ["sacct", "-j", entry["job_id"], "--noheader", "-o", "State", "-P"],
                capture_output=True, text=True
            )
            state = result.stdout.strip().split("\\n")[0] if result.stdout.strip() else "UNKNOWN"
            if state in ("COMPLETED",):
                completed.append(entry)
            elif state in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY"):
                failed.append({{**entry, "state": state}})
            else:
                still_active.append(entry)
        submitted = still_active

        if pending_tasks or submitted:
            time.sleep(POLL_INTERVAL)

    # Write summary
    summary = {{
        "total": len(MANIFEST),
        "completed": len(completed),
        "failed": len(failed),
        "failed_tasks": [
            {{"name": f["task"]["name"], "job_id": f["job_id"], "state": f["state"]}}
            for f in failed
        ],
    }}
    with open("farm_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Farm complete: {{len(completed)}} succeeded, {{len(failed)}} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
"""
    return script


# ---------------------------------------------------------------------------
# Planner: recommend a pattern
# ---------------------------------------------------------------------------

def recommend_pattern(
    task_count: int,
    per_task_cores: int,
    per_task_mem_gb: float,
    per_task_time_seconds: int,
    partition: str = "cpu",
    cluster: str = "gautschi",
    needs_gpu: bool = False,
    needs_mpi: bool = False,
    heterogeneous: bool = False,
    has_reducer: bool = False,
) -> dict[str, Any]:
    """Recommend a parallelism pattern based on workload characteristics."""
    pspec = get_partition_spec(cluster, partition)
    cores_per_node = pspec["cores_per_node"]
    mem_per_node_gb = pspec["mem_per_node_gb"]

    recommendation: dict[str, Any] = {
        "pattern": "",
        "reason": "",
        "parameters": {},
        "warnings": [],
    }

    if needs_mpi:
        recommendation["pattern"] = "mpi"
        recommendation["reason"] = "Tightly-coupled parallel workload requiring MPI communication."
        # Recommend hybrid for large nodes
        if cores_per_node >= 64 and per_task_cores >= 4:
            ranks_per_node = cores_per_node // per_task_cores
            recommendation["parameters"] = {
                "ranks_per_node": ranks_per_node,
                "threads_per_rank": per_task_cores,
                "mode": "hybrid",
            }
            recommendation["reason"] += (
                f" Hybrid MPI+threads recommended for {cores_per_node}-core nodes."
            )
        else:
            recommendation["parameters"] = {
                "ranks_per_node": cores_per_node,
                "threads_per_rank": 1,
                "mode": "pure-mpi",
            }
        return recommendation

    if needs_gpu:
        if task_count <= 1:
            recommendation["pattern"] = "gpu-single"
            recommendation["reason"] = "Single GPU workload."
        else:
            recommendation["pattern"] = "gpu-multi"
            recommendation["reason"] = f"Multi-GPU workload with {task_count} GPUs."
        recommendation["parameters"] = {"gpu_type": pspec.get("gpu_type", "h100")}
        return recommendation

    if heterogeneous:
        recommendation["pattern"] = "job-farm"
        recommendation["reason"] = (
            "Tasks have different resource needs. "
            "Job farm allows per-task resource specification."
        )
        return recommendation

    # Can all tasks fit on one node?
    tasks_per_node = min(
        cores_per_node // per_task_cores,
        int(mem_per_node_gb // per_task_mem_gb) if per_task_mem_gb > 0 else cores_per_node,
    )

    if task_count <= tasks_per_node:
        recommendation["pattern"] = "job-steps"
        recommendation["reason"] = (
            f"All {task_count} tasks fit on one {cores_per_node}-core node "
            f"({tasks_per_node} tasks max at {per_task_cores} cores each). "
            f"Intra-node packing with srun --exclusive for clean cgroup isolation."
        )
        recommendation["parameters"] = {
            "cores_per_task": per_task_cores,
            "tasks_per_node": tasks_per_node,
        }
        return recommendation

    # Need multiple nodes: use array
    if has_reducer:
        recommendation["pattern"] = "pipeline"
        recommendation["reason"] = (
            f"{task_count} tasks exceed single-node capacity ({tasks_per_node} max). "
            f"Array job with dependency pipeline for reduction step."
        )
    else:
        recommendation["pattern"] = "array"
        recommendation["reason"] = (
            f"{task_count} homogeneous tasks exceed single-node capacity "
            f"({tasks_per_node} max). SLURM array job for embarrassingly parallel execution."
        )

    recommendation["parameters"] = {
        "array_range": f"0-{task_count - 1}",
        "max_concurrent": min(task_count, 20),
    }
    return recommendation


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def estimate_cost(plan: ParallelPlan) -> dict[str, Any]:
    """Estimate compute cost for a parallel plan."""
    total_core_hours = 0.0
    total_gpu_hours = 0.0
    total_jobs = 0

    for job in plan.jobs:
        res = job.resources if isinstance(job.resources, dict) else asdict(job.resources)
        wt_hours = parse_walltime_seconds(res.get("time_limit", "01:00:00")) / 3600.0
        cores = res.get("nodes", 1) * res.get("ntasks", 1) * res.get("cpus_per_task", 1)
        gpus = res.get("nodes", 1) * max(res.get("gpus", 0), res.get("gpus_per_node", 0))

        count = _count_array_elements(job.array_spec) if job.array_spec else 1
        total_core_hours += cores * wt_hours * count
        total_gpu_hours += gpus * wt_hours * count
        total_jobs += count

    return {
        "total_core_hours": round(total_core_hours, 2),
        "total_gpu_hours": round(total_gpu_hours, 2),
        "total_jobs": total_jobs,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Recommend a parallelism pattern for a workload."""
    per_task_mem_gb = parse_mem_gb(args.per_task_memory) if args.per_task_memory else 2.0
    per_task_time_secs = parse_walltime_seconds(args.per_task_time) if args.per_task_time else 1800

    rec = recommend_pattern(
        task_count=args.task_count,
        per_task_cores=args.per_task_cores,
        per_task_mem_gb=per_task_mem_gb,
        per_task_time_seconds=per_task_time_secs,
        partition=args.partition,
        cluster=args.cluster,
        needs_gpu=args.gpu,
        needs_mpi=args.mpi,
        heterogeneous=args.heterogeneous,
        has_reducer=args.has_reducer,
    )

    result = {
        "ok": True,
        "workload": args.workload,
        "recommendation": rec,
        "cluster": args.cluster,
        "partition": args.partition,
    }
    print(json.dumps(result, indent=2))
    return result


def cmd_render(args: argparse.Namespace) -> dict[str, Any]:
    """Render a SLURM script for a specific pattern."""
    resources = ResourceSpec(
        partition=args.partition,
        nodes=args.nodes,
        ntasks=args.ntasks,
        cpus_per_task=args.cpus_per_task,
        mem=args.mem,
        gpus_per_node=args.gpus_per_node,
        time_limit=args.time,
        account=args.account,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pattern = args.pattern
    scripts_written: list[str] = []

    if pattern == "job-steps":
        tasks = _load_tasks(args.task_file, args.command_template)
        script = render_job_steps(tasks, resources, cores_per_task=args.cpus_per_task)
        out_path = output_dir / "job-steps.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "gnu-parallel":
        script = render_gnu_parallel(
            args.task_file or "tasks.txt", resources, jobs=args.jobs,
        )
        out_path = output_dir / "gnu-parallel.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "array":
        script = render_array_job(
            array_range=args.array_range,
            command_template=args.command_template or "echo task $SLURM_ARRAY_TASK_ID",
            resources=resources,
            max_concurrent=args.max_concurrent,
        )
        out_path = output_dir / "array-job.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "pipeline":
        reduce_resources = copy.deepcopy(resources)
        reduce_resources.ntasks = 1
        reduce_resources.cpus_per_task = min(16, resources.cpus_per_task * 4)
        fan_out, reducer, launcher = render_pipeline(
            fan_out_array=args.array_range or "0-9",
            fan_out_command=args.command_template or "echo task $SLURM_ARRAY_TASK_ID",
            reduce_command=args.reduce_command or "echo reduce done",
            resources=resources,
            max_concurrent=args.max_concurrent,
            reduce_resources=reduce_resources,
        )
        for name, content in [
            ("pipeline-fanout.slurm", fan_out),
            ("pipeline-reduce.slurm", reducer),
            ("pipeline-launcher.sh", launcher),
        ]:
            p = output_dir / name
            p.write_text(content, encoding="utf-8")
            scripts_written.append(str(p))

    elif pattern == "gpu-single":
        script = render_gpu_single(
            command=args.command_template or "python3 train.py",
            resources=resources,
            gpu_type=args.gpu_type,
        )
        out_path = output_dir / "gpu-single.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "gpu-multi":
        script = render_gpu_multi(
            command=args.command_template or "python3 train_distributed.py",
            num_gpus=args.num_gpus,
            resources=resources,
            gpu_type=args.gpu_type,
        )
        out_path = output_dir / "gpu-multi.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "mpi":
        script = render_mpi_job(
            command=args.command_template or "python3 mpi_solve.py",
            num_nodes=args.nodes,
            ranks_per_node=args.ranks_per_node,
            resources=resources,
            threads_per_rank=args.threads_per_rank,
        )
        out_path = output_dir / "mpi-job.slurm"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    elif pattern == "job-farm":
        manifest = _load_manifest(args.manifest)
        script = render_job_farm(
            manifest=manifest,
            max_running=args.max_running,
            max_pending=args.max_pending,
        )
        out_path = output_dir / "job-farm-dispatcher.py"
        out_path.write_text(script, encoding="utf-8")
        scripts_written.append(str(out_path))

    else:
        raise ParallelError(f"Unknown pattern: {pattern!r}")

    # Validate the generated resources
    errors = validate_resources(resources, args.cluster)
    warnings = []
    if errors:
        warnings = [f"Validation: {e}" for e in errors]

    result = {
        "ok": True,
        "pattern": pattern,
        "scripts": scripts_written,
        "validation_errors": errors,
        "validation_warnings": warnings,
    }
    print(json.dumps(result, indent=2))
    return result


def cmd_validate(args: argparse.Namespace) -> dict[str, Any]:
    """Validate a parallel plan from JSON."""
    plan_path = Path(args.plan)
    if not plan_path.exists():
        raise ParallelError(f"Plan file not found: {plan_path}")

    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    plan = ParallelPlan(
        workload=plan_data.get("workload", ""),
        pattern=plan_data.get("pattern", ""),
        cluster=plan_data.get("cluster", "gautschi"),
        jobs=[JobSpec(**j) for j in plan_data.get("jobs", [])],
        envelope=AggregateEnvelope(**plan_data.get("envelope", {})),
        failure_policy=FailurePolicy(**plan_data.get("failure_policy", {})),
    )
    plan = validate_plan(plan)

    result = {
        "ok": len(plan.validation_errors) == 0,
        "validation_errors": plan.validation_errors,
        "validation_warnings": plan.validation_warnings,
        "cost_estimate": plan.cost_estimate,
    }
    print(json.dumps(result, indent=2))
    return result


def cmd_estimate(args: argparse.Namespace) -> dict[str, Any]:
    """Estimate cost for a parallel plan."""
    plan_path = Path(args.plan)
    if not plan_path.exists():
        raise ParallelError(f"Plan file not found: {plan_path}")

    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    plan = ParallelPlan(
        workload=plan_data.get("workload", ""),
        jobs=[JobSpec(**j) for j in plan_data.get("jobs", [])],
    )
    cost = estimate_cost(plan)

    result = {"ok": True, "cost_estimate": cost}
    print(json.dumps(result, indent=2))
    return result


def _load_tasks(task_file: str | None, command_template: str | None) -> list[str]:
    """Load tasks from file or generate from template."""
    if task_file and Path(task_file).exists():
        return [
            line.strip()
            for line in Path(task_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    if command_template:
        return [command_template]
    return ["echo 'no task specified'"]


def _load_manifest(manifest_path: str | None) -> list[dict[str, Any]]:
    """Load job farm manifest from JSON file."""
    if manifest_path and Path(manifest_path).exists():
        return json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return [{"name": "default", "command": "echo hello", "partition": "cpu",
             "time_limit": "00:10:00", "cpus": 4, "mem": "8G"}]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cluster_parallel",
        description="Parallel workload planning and script generation for SLURM clusters.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Recommend a parallelism pattern")
    p_plan.add_argument("--workload", required=True, help="Workload description")
    p_plan.add_argument("--task-count", type=int, required=True, help="Number of tasks")
    p_plan.add_argument("--per-task-cores", type=int, default=4, help="Cores per task")
    p_plan.add_argument("--per-task-memory", default="8G", help="Memory per task")
    p_plan.add_argument("--per-task-time", default="00:30:00", help="Time per task")
    p_plan.add_argument("--partition", default="cpu", help="Target partition")
    p_plan.add_argument("--cluster", default="gautschi", help="Target cluster")
    p_plan.add_argument("--gpu", action="store_true", help="Workload needs GPU")
    p_plan.add_argument("--mpi", action="store_true", help="Workload needs MPI")
    p_plan.add_argument("--heterogeneous", action="store_true", help="Tasks have different needs")
    p_plan.add_argument("--has-reducer", action="store_true", help="Needs aggregation step")

    # render
    p_render = sub.add_parser("render", help="Generate SLURM scripts")
    p_render.add_argument("--pattern", required=True,
                          choices=["job-steps", "gnu-parallel", "array", "pipeline",
                                   "gpu-single", "gpu-multi", "mpi", "job-farm"])
    p_render.add_argument("--output-dir", default="./parallel-scripts", help="Output directory")
    p_render.add_argument("--cluster", default="gautschi")
    p_render.add_argument("--partition", default="cpu")
    p_render.add_argument("--nodes", type=int, default=1)
    p_render.add_argument("--ntasks", type=int, default=1)
    p_render.add_argument("--cpus-per-task", type=int, default=4)
    p_render.add_argument("--mem", default="8G")
    p_render.add_argument("--gpus-per-node", type=int, default=0)
    p_render.add_argument("--time", default="01:00:00")
    p_render.add_argument("--account", default="")
    p_render.add_argument("--task-file", default=None, help="File with one task per line")
    p_render.add_argument("--command-template", default=None, help="Command template")
    p_render.add_argument("--array-range", default="0-9", help="Array range")
    p_render.add_argument("--max-concurrent", type=int, default=20, help="Max concurrent array tasks")
    p_render.add_argument("--reduce-command", default=None, help="Reducer command (pipeline)")
    p_render.add_argument("--gpu-type", default="h100", choices=["h100", "l40s"])
    p_render.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs (gpu-multi)")
    p_render.add_argument("--ranks-per-node", type=int, default=16, help="MPI ranks per node")
    p_render.add_argument("--threads-per-rank", type=int, default=1, help="Threads per MPI rank")
    p_render.add_argument("--jobs", type=int, default=0, help="GNU parallel --jobs")
    p_render.add_argument("--manifest", default=None, help="Job farm manifest JSON")
    p_render.add_argument("--max-running", type=int, default=10, help="Max running (job-farm)")
    p_render.add_argument("--max-pending", type=int, default=20, help="Max pending (job-farm)")

    # validate
    p_validate = sub.add_parser("validate", help="Validate a parallel plan")
    p_validate.add_argument("--plan", required=True, help="Path to plan JSON")

    # estimate
    p_estimate = sub.add_parser("estimate", help="Estimate cost for a plan")
    p_estimate.add_argument("--plan", required=True, help="Path to plan JSON")

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.subcommand == "plan":
            cmd_plan(args)
        elif args.subcommand == "render":
            cmd_render(args)
        elif args.subcommand == "validate":
            cmd_validate(args)
        elif args.subcommand == "estimate":
            cmd_estimate(args)
    except ParallelError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
