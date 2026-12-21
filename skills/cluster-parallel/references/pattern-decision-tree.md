# Pattern Decision Tree

Use this decision tree to select the right parallelism pattern.

## Start here

```
Is the workload tightly coupled (processes must communicate)?
  YES -> Pattern 5: MPI
    Are nodes large (192 cores)?
      YES -> Hybrid MPI+OpenMP (ranks x threads = cores_per_node)
      NO  -> Pure MPI (one rank per core)

  NO -> (loosely coupled / embarrassingly parallel)

    Does it need GPUs?
      YES ->
        How many GPUs?
          1 GPU  -> Pattern 4a: gpu-single
          2-8 on one node -> Pattern 4b: gpu-multi (single-node)
          >8 GPUs -> Pattern 4c: gpu-multi (multi-node distributed)

      NO -> (CPU-only parallel)

        Are all tasks identical (same resources)?
          NO -> Pattern 6: job-farm (heterogeneous)

          YES ->
            Do tasks fit on one node?
              Calculation: tasks_per_node = min(cores/node // cores/task, mem/node // mem/task)
              task_count <= tasks_per_node?

              YES -> Pattern 1: job-steps (intra-node packing)
                Simple CPU-only without strict cgroup needs?
                  YES -> GNU Parallel fallback is acceptable
                  NO  -> Use srun --exclusive (default)

              NO -> (need multiple nodes)
                Is there a final aggregation step?
                  YES -> Pattern 3: pipeline (array + dependency reducer)
                  NO  -> Pattern 2: array job
```

## Pattern summary

| Pattern      | Use when                          | SLURM feature        | Overhead |
|--------------|-----------------------------------|----------------------|----------|
| job-steps    | Small tasks, one node             | srun --exclusive     | Low      |
| gnu-parallel | Very simple CPU tasks, one node   | GNU parallel         | Low      |
| array        | Many identical tasks, multi-node  | --array=N%M          | Low      |
| pipeline     | Array + post-processing           | --dependency=afterok | Low      |
| gpu-single   | One GPU task                      | --gpus-per-node=1    | None     |
| gpu-multi    | Multi-GPU training                | --gpus-per-node=N    | Low      |
| mpi          | Tightly-coupled communication     | srun --mpi=pmix      | Medium   |
| job-farm     | Different resources per task      | Multiple sbatch      | High     |

## Gautschi-specific guidance

### CPU partition (192-core nodes)
- Task packing sweet spot: 4-48 tasks per node (4-48 cores each)
- Avoid pure MPI with 192 ranks/node unless memory per rank is tiny
- Hybrid MPI+threads (e.g., 16 ranks x 12 threads) is usually better
- Memory: ~2 GB per core, so 48-core tasks get ~96 GB each

### AI partition (112-core, 8xH100 nodes)
- 14 CPUs per GPU is the natural ratio
- For multi-GPU JAX: use jax.distributed.initialize() with srun
- For multi-GPU PyTorch: torchrun or srun with process-per-GPU
- NCCL over InfiniBand: set NCCL_IB_DISABLE=0, NCCL_NET_GDR_LEVEL=5

### Smallgpu partition (128-core, 2xL40S nodes)
- Max 2 GPUs per job, 24h walltime
- Good for interactive prototyping and small-scale training
- L40S: Ada Lovelace architecture, good for inference and small training

### Highmem partition (1.5 TB nodes)
- Use for memory-intensive tasks (large datasets, in-memory processing)
- Must request >48 cores per job
- Max 2 running, 24h walltime
