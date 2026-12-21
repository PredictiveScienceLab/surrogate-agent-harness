# Environment (solver side, cluster only)
The solver is legacy FEniCS 2019.1.0 and runs on Gautschi, not in the capsule. Recipe that was built and run (pilot/env_recipe.txt):
```
module load conda/2025.09
conda create -y -p $ROOT/env-fenics2019 -c conda-forge --override-channels python=3.7 fenics=2019.1.0 mshr scipy scikit-learn
```
Notes: sbatch scripts need `#!/bin/bash -l`; use one `DIJITSO_CACHE_DIR` per process (a shared cache races and crashes); set `OMP_NUM_THREADS=1`.
Agent side needs only numpy and jax (requirements.txt) plus ssh passthrough (`config/cluster-slurm/config.json`).

## How the agent reaches the solver (verified end to end 2026-11-21)
`simulator.py` ssh-es to Gautschi, submits one `sbatch --wait` job per call (account `account-cpu`, partition `cpu`, job name
`mm-<fidelity>-<run_id>`, at most 32 workers and 1 h) that runs `$MM_ROOT/host/mm_batch.py`, and copies the npz back. Measured: fine about
67 s per solve idle (74-76 s with 3 concurrent, 107 s with 20 concurrent), coarse about 0.16 s; a 5-bitmap coarse call takes about 45 s
wall and a 3-bitmap fine call about 110 s wall including queue and file transfer. The `account-cpu` account has a 384-core cap and
a request can pend behind other jobs.

Metering: before it solves, `mm_batch.py` appends one record per solve (time, SLURM job id, run id, split, worker, bitmap index, bitmap hash)
to `$MM_ROOT/ledgers/<run_id>/fine.jsonl` (or `coarse.jsonl`) under a directory lock, and exits 3 with `MM_CAP_EXCEEDED` if the run id would
exceed 150 fine records. Coarse is logged, uncapped. The run id comes from `MM_RUN_ID` or `workspace/.mm_run_id`. After the run, the host audits the ledger against `sacct`.
Deploy the host files with `cases/mechanical-mnist/host/deploy.sh`; it prints the sha256 values the audit compares with.

`host/mm_batch.py` also takes `MM_ROOT` (default the pilot root `/scratch/gautschi/your-username/surrogate-skill-p7/mechanical-mnist`) and needs
`$MM_ROOT/data/X_{train,test}_all.npy` (float32, 0..255; the capsule's `workspace/data/X_train.npy` is the same bitmaps as uint8).
