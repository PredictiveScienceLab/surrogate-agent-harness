# cluster-slurm quickstart

## Assumptions

- You already have SSH keys configured for your target cluster account.
- Built-in cluster profile pairs are Gautschi, Gilbreth, and Bell, with non-interactive login available, for example:
  - `ssh username@gautschi.rcac.purdue.edu`
  - `ssh username@gilbreth.rcac.purdue.edu`
  - `ssh username@bell.rcac.purdue.edu`

## Required per-user edits

Edit these three areas in your config:

1. `profiles.<cluster>-cpu.ssh_target` and `profiles.<cluster>-gpu.ssh_target`
2. `profiles.<cluster>-cpu.setup_commands` and `profiles.<cluster>-gpu.setup_commands`
3. `profiles.<cluster>-cpu.slurm_defaults.account` and `profiles.<cluster>-gpu.slurm_defaults.account`

Where `<cluster>` is either `gautschi` or `gilbreth`.

Examples of account values (depends on user access):

- CPU: `account-cpu`
- GPU: `account-c`

Everything else can stay as-is initially.

Set `profiles.*.remote_root` to a Codex path (recommended:
- Gautschi: `/scratch/gautschi/$USER/codex-runs`
- Gilbreth: `/scratch/gilbreth/$USER/codex-runs`
- Bell: `/scratch/bell/$USER/codex-runs`).
Do not use legacy `openclaw-runs`.

## Built-in clusters

- `setup --cluster gautschi` configures profiles `gautschi-cpu` and `gautschi-gpu`.
- `setup --cluster gilbreth` configures profiles `gilbreth-cpu` and `gilbreth-gpu`.
- `setup --cluster bell` configures profiles `bell-cpu` and `bell-gpu`.
- If current defaults are unresolved placeholders, setup auto-points `default_profile`/`gpu_profile` to the cluster being configured.
- On Gilbreth and Bell GPU partitions, job rendering auto-injects `--gres=gpu:1` when the header does not already request GPUs.
- On Bell GPU partitions, job rendering also enforces required CPU-per-GPU sizing (`gpu: 64`, `multigpu: 16` CPUs per GPU).
- Account discovery results are confidence-scored and cached (TTL-driven). Use `setup --refresh-discovery` to force live probe.

## Setup

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py setup --cluster gautschi
```
First-time setup is interactive and should be done with direct user-provided values.
During setup, choose an environment setup mode:
- setup your own environment (`custom`): use default custom setup commands, or provide explicit CPU/GPU `setup_commands` overrides
- set up a new environment used from next run (`bootstrap-env`): run `conda-env-mod create` and auto-fill both profiles from emitted module instructions
- CPU/GPU accounts are auto-detected from cluster-side signals (`sacctmgr`, `sshare`, `slist`, and `sbatch --test-only` partition checks); manual prompts are only used when detection is ambiguous or unavailable.

Custom mode is strict:
- Purge-only/no-op command lists are rejected.
- Commands must include real environment bootstrap actions (`module load/use`, `source <env activate>`, or `conda activate`).
- If custom commands are not provided yet, use default custom setup commands and only collect overrides if the user asks to customize.

Recommended custom examples:

CPU:
- `module --force purge`
- `module use $HOME/privatemodules`
- `module load conda-env/mypackages-py3.12.5`

GPU:
- `module --force purge`
- `module load modtree/gpu`
- `module use $HOME/privatemodules`
- `module load conda-env/mypackages-py3.12.5`
- `unset LD_LIBRARY_PATH`

Non-interactive setup:

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py setup \
  --cluster gautschi \
  --non-interactive \
  --setup-mode custom \
  --ssh-target username@gautschi.rcac.purdue.edu \
  --cpu-setup-command "module --force purge" \
  --cpu-setup-command "module use \$HOME/privatemodules" \
  --cpu-setup-command "module load conda-env/mypackages-py3.12.5" \
  --gpu-setup-command "module --force purge" \
  --gpu-setup-command "module load modtree/gpu" \
  --gpu-setup-command "module use \$HOME/privatemodules" \
  --gpu-setup-command "module load conda-env/mypackages-py3.12.5" \
  --gpu-setup-command "unset LD_LIBRARY_PATH"
```
Non-interactive mode works for first-run and updates, as long as `--ssh-target` and `--setup-mode` are provided.
Use `--cluster gautschi`, `--cluster gilbreth`, or `--cluster bell` to choose which profile pair to configure.
Pass `--setup-mode custom` or `--setup-mode bootstrap-env`.
In non-interactive `custom` mode, setup uses current/default CPU and GPU setup commands when command overrides are omitted.
If overriding defaults in custom mode, provide both CPU and GPU setup command lists.
In custom mode, purge-only/no-op command lists are rejected.
If CPU/GPU accounts are omitted, setup auto-detects them via `sacctmgr`, `sshare`, `slist`, and `sbatch --test-only` checks on the cluster.

Do not infer SSH targets/accounts from prior run logs or ledgers.

## Strict first-run behavior

If profile validation says "not configured", stop and ask the user directly for:
- SSH target
- Environment setup mode:
  - setup your own environment (`custom`), example commands:
    - `module --force purge`
    - `module load modtree/gpu`
    - `module use $HOME/privatemodules`
    - `module load conda-env/mypackages-py3.12.5`
  - set up a new environment used from next run

Do not probe `~/.ssh/config`, environment variables, or old ledgers/artifacts to guess these values.
Account discovery via cluster scheduler (`sacctmgr`/`sshare`/`slist` + `sbatch --test-only`) during setup is allowed.
Ask CPU/GPU accounts only when scheduler discovery fails.

Wording requirements for first-run asks:
- Use `Environment setup mode:` (never `Setup mode:`).
- Always include this custom example block:
  - `module --force purge`
  - `module load modtree/gpu`
  - `module use $HOME/privatemodules`
  - `module load conda-env/mypackages-py3.12.5`
- Do not ask for CPU/GPU setup command lists unless the user explicitly asks to override defaults.

Non-interactive bootstrap example:

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py setup \
  --cluster gautschi \
  --non-interactive \
  --setup-mode bootstrap-env \
  --env-prefix /scratch/gautschi/$USER/mypackages \
  --env-module-dir /scratch/gautschi/$USER/mypackages-modules
```

Bootstrap setup now exports `CONDA_PKGS_DIRS` to scratch (`${SCRATCH}/.conda-pkgs` fallback) so large package downloads avoid `$HOME` quota pressure.
If home quota still blocks default module-file generation, setup auto-falls back to scratch module paths (for example `module use /scratch/.../codex-modules`).

If you create shared envs with custom module paths, pass:
- `--env-prefix /depot/<lab>/apps/<env>`
- `--env-module-dir /depot/<lab>/etc/modules`

## Verify profile health

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gautschi-cpu
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gautschi-gpu
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gilbreth-cpu
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gilbreth-gpu
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile bell-cpu
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile bell-gpu
```

## High-level CPU run

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py run-workload \
  --workload "cpu smoke" \
  --prefix cpu-smoke \
  --command "python3 - <<'PY'\nimport json\nvals=list(range(1,11))\nopen('result.json','w').write(json.dumps({'count':len(vals),'sum':sum(vals)}))\nprint('ok')\nPY" \
  --wait --fetch-logs --tail 200
```

## Plan without submit

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py plan-workload \
  --workload "cpu smoke" \
  --command "python3 main.py"
```

## Triage a failed run

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py triage-failure \
  --run-id <RUN_ID> \
  --tail 200
```

If your command is `python3 main.py`, and `main.py` exists in the local working directory, the runner uploads `main.py` to the cluster run directory automatically before submit.

## High-level GPU run

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py run-workload \
  --workload "gpu smoke with nvidia-smi" \
  --prefix gpu-smoke \
  --command "nvidia-smi -L > gpu.txt && echo done" \
  --wait --fetch-logs --tail 200
```

## Download artifacts from a run

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py download \
  --run-id <RUN_ID> \
  --remote-path result.json \
  --local-path ./downloads/result.json
```

## Policy behavior

- Profile-managed env is enforced by default.
- Inline `module` or ad-hoc env creation in job commands is blocked.
- Missing Python modules are auto-repaired by default in `run-workload`:
  - detect `ModuleNotFoundError` / `No module named ...` in failed logs
  - run remote preflight over SSH on the same profile (outside the SLURM job script)
  - preflight loads profile `setup_commands`, probes import modules from command text, referenced Python scripts (for example `python3 main.py`), and logs, installs missing packages in the active writable env target
  - rerun once on the same profile with the original job command unchanged, reusing the same run directory/job script path
  - preflight forces pip cache/temp to scratch-safe locations, uses environment-scoped scratch package targets, and exports that target in rerun `PYTHONPATH` so repaired packages are always visible at runtime
- submit path runs `sbatch --test-only` before final submit and auto-fixes known header gaps (for example missing GPU request on GPU-required partitions) plus scheduler CPU-scaling hints when provided by SLURM
- If you truly need custom env overrides:
  - set `execution.allow_custom_env_override=true` in config
  - use low-level `render-job --allow-env-override`

Repair knobs live under `execution.auto_package_repair` (`enabled`, `max_repairs_per_run`, `preflight_max_rounds`, `pip_install_args`, `module_to_package`).
Use `execution.auto_package_repair.profile_overrides.<profile-id>` for profile-specific package mappings/pip args, and `execution.auto_package_repair.enforce_accelerator_compatibility` to enforce CPU/GPU-compatible builds during auto-repair.
Use `execution.auto_package_repair.installer_order` to control strategy (`["conda","pip"]` by default). Repair first attempts conda in the loaded env, then falls back to pip when needed.
`module_to_package` entries may be installer-specific objects, for example: `"torch": {"conda":"pytorch","pip":"torch"}`.
Default Gautschi, Gilbreth, and Bell GPU overrides map `jax`/`jaxlib` to `jax[cuda12]` for GPU-compatible repair installs.

## Dry-run preview

```bash
python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py --dry-run run-workload \
  --workload "gpu smoke" \
  --command "python3 -c \"import torch\""
```
