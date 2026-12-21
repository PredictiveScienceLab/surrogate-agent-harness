# Gautschi Cluster Resource Quick Reference

## Partitions

| Partition  | Nodes | Cores/Node | CPU Model              | Mem/Node | GPUs/Node | GPU Type  | Max Walltime |
|------------|-------|------------|------------------------|----------|-----------|-----------|--------------|
| cpu        | 336   | 192        | AMD EPYC 9654 (Genoa)  | 384 GB   | -         | -         | 14 days      |
| ai         | 20    | 112        | Intel Xeon 8480+       | 1 TB     | 8         | H100 80GB | 14 days      |
| smallgpu   | 6     | 128        | AMD EPYC 9554 (Genoa)  | 384 GB   | 2         | L40S 48GB | 24 hours     |
| highmem    | 6     | 192        | AMD EPYC 9654 (Genoa)  | 1.5 TB   | -         | -         | 24 hours     |
| profiling  | 2     | 192        | AMD EPYC 9654 (Genoa)  | 384 GB   | -         | -         | 24 hours     |

## Memory per core

| Partition | Mem/Core |
|-----------|----------|
| cpu       | ~2 GB    |
| ai        | ~9 GB    |
| smallgpu  | ~3 GB    |
| highmem   | ~8 GB    |

## Interconnect

400 Gbps NDR InfiniBand across all nodes.

## QOS options

| QOS          | Partitions | Priority | Notes                                      |
|--------------|------------|----------|--------------------------------------------|
| normal       | all        | high     | Standard, charges from account balance      |
| standby      | cpu        | low      | Idle resources, no charge, no start guarantee |
| preemptible  | ai         | low      | 0.25x GPU-hour rate, may be cancelled       |

## Key limits

- highmem: max 2 running jobs, 8 submitted, must use >48 of 192 cores
- profiling: max 1 running job, must use entire node
- smallgpu: max 8 submitted, up to 2 GPUs per job
- ai: 14 CPUs per GPU recommended (112 cores / 8 GPUs)

## Scratch paths

- `/scratch/gautschi/$USER/`

## Common module loads

```bash
# CPU environment
module --force purge
module use $HOME/privatemodules
module load conda-env/mypackages-py3.12.5

# GPU environment
module --force purge
module load modtree/gpu
module use $HOME/privatemodules
module load conda-env/mypackages-py3.12.5
unset LD_LIBRARY_PATH

# GNU parallel
module load parallel
```
