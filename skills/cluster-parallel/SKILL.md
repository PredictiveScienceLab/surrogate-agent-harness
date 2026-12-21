---
schema_version: 1
kind: skill
id: cluster-parallel
name: cluster-parallel
description: Parallel workload planning, decomposition, and script generation for SLURM clusters. Generates job plans that cluster-slurm executes.
summary: Parallel workload planning, decomposition, and script generation for SLURM clusters. Generates job plans that cluster-slurm executes.
role: leaf
---

# Cluster Parallel

Use this skill when a workload has independent or loosely-coupled tasks that should exploit cluster parallelism. This skill **plans and generates**; actual submission goes through `cluster-slurm`.

Natural-language trigger examples:

- "Run these 100 parameter sweep cases in parallel."
- "Pack 16 small extraction jobs onto one node."
- "Submit an array job for this sensitivity analysis."
- "Use multiple GPUs for this JAX training."
- "Run this MPI simulation across 4 nodes."
- "Fan out these tasks and then aggregate results."

## Contract with cluster-slurm

This skill generates a **job plan** (JSON). `cluster-slurm` executes it.

- `cluster-parallel` does: workload decomposition, resource planning, script generation, validation, cost estimation.
- `cluster-slurm` does: submission (`sbatch`), monitoring (`squeue`/`sacct`), package repair, artifact retrieval.
- No submission logic lives in `cluster-parallel`.

## First move

Analyze the workload and pick a pattern:

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py plan \
  --workload "Run 100 parameter sweep configurations" \
  --task-count 100 \
  --per-task-cores 4 \
  --per-task-memory 8G \
  --per-task-time 00:30:00 \
  --partition cpu \
  --cluster gautschi
```

## Parallelism patterns

### Pattern 1: Intra-node task packing (SLURM job steps)

Primary method for packing independent tasks onto one node. Uses `srun --exclusive` job steps for clean accounting, cgroup isolation, and CPU binding.

When to use: Many small independent tasks that each need a few cores.

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern job-steps \
  --task-file tasks.txt \
  --cores-per-task 4 \
  --partition cpu \
  --cluster gautschi
```

Fallback: GNU Parallel for simple CPU-only cases where job-step overhead is not justified.

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern gnu-parallel \
  --task-file tasks.txt \
  --jobs 48 \
  --partition cpu \
  --cluster gautschi
```

### Pattern 2: SLURM array jobs

Primary method for embarrassingly parallel work across nodes. Each array element gets its own allocation.

When to use: Homogeneous tasks (same resource needs) that can be indexed by an integer.

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern array \
  --array-range "0-99" \
  --max-concurrent 20 \
  --command-template "python run_case.py --case-id \$SLURM_ARRAY_TASK_ID" \
  --partition cpu \
  --cluster gautschi
```

Supports:
- `--array=0-N%max_concurrent` throttling
- Per-index logging with `%A_%a` patterns
- Failed-index resubmission

### Pattern 3: Dependency pipelines (fan-out / fan-in)

Workflow pattern: fan-out parallel work, then aggregate.

When to use: Parameter sweep followed by analysis. Chunked simulation followed by merge.

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern pipeline \
  --fan-out-array "0-49" \
  --fan-out-command "python simulate.py --chunk \$SLURM_ARRAY_TASK_ID" \
  --reduce-command "python aggregate.py --chunks 50" \
  --partition cpu \
  --cluster gautschi
```

Uses SLURM `--dependency=afterok:$JOBID` for sequencing.

### Pattern 4: GPU utilization

Templates for GPU workloads on Gautschi's AI and smallgpu partitions.

Sub-patterns:
- **Single GPU** (`smallgpu` or `ai`): One process, one GPU
- **Single-node multi-GPU** (`ai`): One node, up to 8 H100s, process-per-GPU
- **Multi-node distributed GPU** (`ai`): Multiple nodes, NCCL-based communication

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern gpu-single \
  --command "python train.py" \
  --gpu-type h100 \
  --cluster gautschi
```

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern gpu-multi \
  --num-gpus 4 \
  --command "python train_distributed.py" \
  --gpu-type h100 \
  --cluster gautschi
```

### Pattern 5: MPI with mpi4py

Tightly-coupled parallel workloads using MPI.

Sub-patterns:
- **Pure MPI**: One MPI rank per core
- **Hybrid MPI+threads**: MPI ranks with OpenMP threads (better for 192-core nodes)

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern mpi \
  --num-nodes 4 \
  --ranks-per-node 16 \
  --threads-per-rank 12 \
  --command "python mpi_solve.py" \
  --partition cpu \
  --cluster gautschi
```

### Pattern 6: Multi-submission job farm

For heterogeneous tasks with different resource needs. Use only when array jobs are insufficient.

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py render \
  --pattern job-farm \
  --manifest jobs_manifest.json \
  --max-running 10 \
  --max-pending 20 \
  --cluster gautschi
```

## Resource budget

The skill enforces resource limits to prevent runaway cluster usage.

### Per-job constraints (validated against partition limits)
- `partition`: Must match cluster
- `time_limit`: Must not exceed partition max
- `nodes`, `ntasks`, `cpus_per_task`: Must fit node shape
- `mem` or `mem_per_cpu`: Must fit node memory
- `gpus`, `gpu_type`: GPU requests only on GPU partitions

### Aggregate envelope
- `max_running_jobs`: default 10
- `max_pending_jobs`: default 20
- `max_array_concurrency`: default 20
- `max_total_nodes`: default 4
- `max_total_cores`: default 384
- `max_total_gpus`: default 4
- `max_core_hours`: default 1000
- `max_gpu_hours`: default 100

### Failure policy
- `max_retries`: default 2
- `failure_budget`: max fraction of tasks that can fail (default 0.1)
- `fail_fast`: stop all on first failure (default false)

## Validation

Before generating scripts, the planner validates:
- Walltime fits partition limit
- GPU requests only on GPU partitions
- Memory fits node shape
- Task packing does not oversubscribe cores
- Array concurrency within envelope
- MPI task/node combinations are sensible
- Artifact paths are unique per task

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py validate \
  --plan plan.json
```

## Cost estimation

Estimate SU cost before submitting:

```bash
python skills/cluster-parallel/scripts/cluster_parallel.py estimate \
  --plan plan.json
```

## Logging and observability

- Array jobs: logs at `slurm-%A_%a.out` / `slurm-%A_%a.err`
- Job farms: logs keyed by logical task ID
- Summary manifest: `parallel_results.json` with per-task status, exit codes, timing

## Gautschi partition quick reference

| Partition | Nodes | Cores/Node | Mem/Node | GPUs | Max Time |
|-----------|-------|------------|----------|------|----------|
| cpu       | 336   | 192        | 384 GB   | -    | 2 weeks  |
| ai        | 20    | 112        | 1 TB     | 8xH100 | 2 weeks |
| smallgpu  | 6     | 128        | 384 GB   | 2xL40S | 24h    |
| highmem   | 6     | 192        | 1.5 TB   | -    | 24h      |
| profiling | 2     | 192        | 384 GB   | -    | 24h      |

## Best practices

### Scratch and per-task temp directories

Avoid shared-filesystem contention by giving each task its own temp directory on scratch:

```bash
# In array jobs or task-packing scripts
TASK_TMPDIR="/scratch/gautschi/$USER/tmp/job-${SLURM_JOB_ID}/task-${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TASK_TMPDIR"
export TMPDIR="$TASK_TMPDIR"

# Clean up at end
trap "rm -rf $TASK_TMPDIR" EXIT
```

### Full-node exclusive jobs

For task packing and multi-GPU jobs, request `--exclusive` to avoid interference:

```bash
#SBATCH --exclusive
```

This is especially important for:
- Intra-node packing with srun job steps (prevents other jobs from sharing the node)
- Full 8xH100 GPU jobs on AI partition
- MPI jobs that need the entire node's memory/interconnect

### Checkpoint and requeue for long jobs

For jobs near the 2-week partition limit, add checkpoint/requeue support:

```bash
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
# Signal USR1 is sent 300 seconds (5 min) before walltime

# Trap handler for checkpointing
trap_handler() {
    echo "Received signal, checkpointing..."
    # Your checkpoint logic here (e.g., save model weights)
    # Then requeue the job
    scontrol requeue $SLURM_JOB_ID
}
trap 'trap_handler' USR1

# Example with Python:
python3 train.py --checkpoint-dir checkpoints/ --resume-from-latest &
wait $!
```

### NUMA-aware placement on 192-core AMD nodes

Each Gautschi CPU node has 2 NUMA domains (96 cores each). For memory-intensive tasks:

```bash
# Bind tasks to NUMA domains for better memory locality
srun --cpu-bind=ldom ...

# Or set explicit NUMA policy
export OMP_PROC_BIND=close
export OMP_PLACES=cores
```

### Job dependency chains

Use SLURM dependencies for staged workflows (generate, then process, then aggregate):

```bash
# Submit fan-out
JOB1=$(sbatch --parsable fan-out.slurm)

# Submit processing after fan-out completes
JOB2=$(sbatch --parsable --dependency=afterok:$JOB1 process.slurm)

# Submit aggregation after processing completes
JOB3=$(sbatch --parsable --dependency=afterok:$JOB2 aggregate.slurm)

echo "Pipeline: $JOB1 -> $JOB2 -> $JOB3"
```

The `pipeline` pattern automates this with `render --pattern pipeline`.

## References

- Cluster resource specs: `references/gautschi-resources.md`
- Pattern decision tree: `references/pattern-decision-tree.md`
