# skills/

The skills as installed for the agents. `arms.json` lists the skills of each arm; it is written from
`harness/arm_prompts.py`, which is what the launcher reads.

| skill | bare | guided | planning |
|---|---|---|---|
| `cluster-slurm` (submit and collect jobs on a SLURM cluster) | x | x | x |
| `regression`, `dimensionality-reduction`, `neural-operator`, `multi-fidelity` (methods) | | x | x |
| `jax-fast-code`, `cluster-parallel` (writing and scaling numerical code) | | x | x |
| `surrogate-shared` (shared libraries and diagnostics the method skills call) | | x | x |
| `surrogate-modeling-lite` (prose guide to choosing a method) | | x | |
| `surrogate-modeling`, `surrogate-dag` (orchestrator that plans the work as a graph, and its library) | | | x |

The cluster skills name the cluster and queue profiles the study used. Account names, user names and personal
paths have been replaced by placeholders (`account-cpu`, `your-username`); nothing else was changed.
