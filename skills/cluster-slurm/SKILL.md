---
schema_version: 1
kind: skill
id: cluster-slurm
name: cluster-slurm
description: Deterministic SLURM orchestration over SSH with profile-based cluster routing, strict profile-managed environments, run ledgers, and artifact retrieval.
summary: Deterministic SLURM orchestration over SSH with profile-based cluster routing, strict profile-managed environments, run ledgers, and artifact retrieval.
role: leaf
---

# Cluster SLURM

Use this skill for cluster-first execution on configured SLURM clusters. Keep orchestration local and compute on cluster.

## First-run setup

1. Initialize and configure in one pass:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py setup --cluster gautschi
```
This first setup is interactive by design and must be completed with direct user input.
Setup now prompts for:
- SSH target
- environment setup mode:
  - setup your own environment (`custom`) (use default custom setup commands, or provide overrides)
  - set up a new environment that will be used starting next run (`bootstrap-env`)
CPU/GPU accounts are auto-detected on cluster using `sacctmgr`, `sshare`, `slist`, and `sbatch --test-only` partition checks. Ask for manual account input only when detection is ambiguous or unavailable.
Account discovery now includes confidence scoring + reason traces; high-confidence selections auto-apply, ambiguous/low-confidence selections prompt for confirmation.
Account selection is validation-first: in multi-account scenarios, setup only auto-applies accounts validated by `sbatch --test-only` for the target partition; otherwise it marks discovery ambiguous and requires manual confirmation.
Shared-account clusters (Gilbreth/Bell) now explicitly allow CPU/GPU to map to the same account when that account validates for both partitions.
Account discovery is cached (`execution.discovery_cache`) with TTL; use `setup --refresh-discovery` to force live re-probe.
For Gilbreth and Bell GPU-backed partitions, the renderer auto-adds `#SBATCH --gres=gpu:1` when no GPU request is present.
For Bell GPU partitions, the renderer also enforces required CPU-per-GPU sizing (`gpu: 64 CPUs/GPU`, `multigpu: 16 CPUs/GPU`).
Gilbreth account probes include explicit `--mem` for `sbatch --test-only` compatibility with current scheduler policy.

Supported cluster presets:
- `--cluster gautschi` (profiles `gautschi-cpu`, `gautschi-gpu`)
- `--cluster gilbreth` (profiles `gilbreth-cpu`, `gilbreth-gpu`)
- `--cluster bell` (profiles `bell-cpu`, `bell-gpu`)
- If the current default routing is still unresolved placeholders, setup auto-points `default_profile`/`gpu_profile` to the cluster being configured.

Custom command example shown to users during setup:
- CPU:
  - `module --force purge`
  - `module use $HOME/privatemodules`
  - `module load conda-env/mypackages-py3.12.5`
- GPU:
  - `module --force purge`
  - `module load modtree/gpu`
  - `module use $HOME/privatemodules`
  - `module load conda-env/mypackages-py3.12.5`
  - `unset LD_LIBRARY_PATH`

Custom mode validation is strict:
- Purge-only/no-op command lists are rejected.
- Commands must include real environment bootstrap actions (`module load/use`, `source <env activate>`, or `conda activate`).
- If the user has not provided custom commands yet, use the default custom setup examples and only ask for overrides if they want to customize.

If `bootstrap-env` is selected, the tool creates the environment on cluster (`module load conda` + `conda-env-mod create ...`) and stores profile commands as:
- CPU: `module --force purge` + generated module lines
- GPU: `module --force purge`, `module load modtree/gpu`, generated module lines, `unset LD_LIBRARY_PATH`
Bootstrap setup also places Conda package cache on scratch by default (`CONDA_PKGS_DIRS=${SCRATCH}/.conda-pkgs` fallback) to avoid `$HOME` quota issues during large installs.
When home quota prevents default module file creation, bootstrap automatically falls back to scratch-backed env/module paths (for example `module use /scratch/.../codex-modules`).

2. If you prefer non-interactive setup:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py setup \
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
Non-interactive setup works for first-run and updates, as long as you provide `--ssh-target` and `--setup-mode`.
Use `--cluster gautschi`, `--cluster gilbreth`, or `--cluster bell` to select the profile pair.
Provide `--setup-mode custom` or `--setup-mode bootstrap-env`.
In non-interactive `custom` mode, setup uses current/default CPU and GPU setup commands when command overrides are omitted.
If overriding defaults in custom mode, provide both CPU and GPU setup command lists.
In custom mode, purge-only/no-op command lists are rejected.
If CPU/GPU accounts are omitted, setup auto-detects them from cluster-side signals (`sacctmgr`, `sshare`, `slist`, and `sbatch --test-only` checks) and only falls back to manual input when needed.

Optional non-interactive bootstrap of env-derived setup commands:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py setup \
  --cluster gilbreth \
  --non-interactive \
  --setup-mode bootstrap-env \
  --env-name mypackages
```
Use `--env-prefix` instead of `--env-name` when creating envs outside `$HOME`, and `--env-module-dir` for custom module file location.

3. Current built-in cluster profile pairs are Gautschi, Gilbreth, and Bell. Keep profile-managed setup commands and SLURM defaults in config.

Reference template: `references/config.template.json`.
Config now uses `config_version` and auto-migrates older versions on load.

## First-run guardrail

If any command reports `Profile ... is not configured`, stop and ask the user for setup values directly.
Do not attempt to infer values from local files:
- `~/.ssh/config`
- environment variables (`env`)
- old run ledgers or prior workspace artifacts

Allowed: account discovery from SLURM on cluster during setup (`sacctmgr`/`sshare`/`slist` + `sbatch --test-only`) after the user provides `ssh_target`.

Required questions to ask:
- SSH target (for example `username@gautschi.rcac.purdue.edu`, `username@gilbreth.rcac.purdue.edu`, or `username@bell.rcac.purdue.edu`)
- Environment setup mode:
  - setup your own environment (`custom`), example commands:
    - `module --force purge`
    - `module load modtree/gpu`
    - `module use $HOME/privatemodules`
    - `module load conda-env/mypackages-py3.12.5`
  - set up a new environment used from next run

Ask CPU/GPU accounts only if scheduler discovery does not return usable values.

Required wording for first-run asks:
- Use `Environment setup mode:` (never `Setup mode:`).
- Always include a custom-mode example block:
  - `module --force purge`
  - `module load modtree/gpu`
  - `module use $HOME/privatemodules`
  - `module load conda-env/mypackages-py3.12.5`
- Do not ask for CPU/GPU setup command lists unless the user explicitly says they want custom overrides.

## High-level workflow (default)

Prefer `run-workload`:

1. Submit workload (auto profile routing):
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py run-workload \
  --workload "<task summary>" \
  --prefix <run-prefix> \
  --command "<command 1>" \
  --command "<command 2>" \
  --wait --fetch-logs --tail 200
```
2. If needed, download artifacts:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py download \
  --run-id <RUN_ID> --remote-path <remote-file-or-dir> --local-path <local-dest>
```
3. Optional no-submit planning (agentic preflight):
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py plan-workload \
  --workload "<task summary>" \
  --command "<command 1>" \
  --command "<command 2>"
```
4. Optional failure triage:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py triage-failure \
  --run-id <RUN_ID> --tail 200
```

Outputs always include run id, profile id, job id, remote run directory, and status.
Outputs also include machine-readable explainers (`decision_trace`, `applied_fixes`, `next_actions`) for agent integration.
When workload commands reference local Python scripts (for example `python3 main.py`), the runner uploads those script files into the run directory before submit.

Automatic package repair (default):
- If a run fails with Python missing-module signatures (for example `ModuleNotFoundError: No module named 'torch'`), `run-workload` runs a remote preflight repair over SSH on the same profile.
- Preflight loads profile `setup_commands`, probes imports from workload command text, referenced Python script files (for example `python3 main.py`), and failed logs, installs missing packages into the active writable environment target, then reruns the original job unchanged once on that same profile.
- Repair reruns reuse the same run id and run directory; job script is updated in place (no extra `*-pkgfix-*` run folder).
- Multi-missing-module cases are handled in batch from unioned signals (command imports + script imports + logs).

## Profile routing

- Default: `default_profile` (CPU).
- Switches to `gpu_profile` when workload/commands match `routing.gpu_indicators`.
- Optional fallback: when CPU run fails with GPU-required signatures, it can rerun once on GPU.

## Low-level workflow (debug/explicit control)

Use when you need granular control:

1. `init-run`
2. `upload` (optional inputs)
3. `render-job`
4. `submit-job` (runs `sbatch --test-only` validation first, auto-fixes known cluster-required header gaps and scheduler CPU-scaling hints once, then submits)
5. `status` / `logs`
6. `download`
7. `cancel` (if needed)

## Environment policy

Default behavior is strict and profile-managed:

- Blocks inline `module` bootstrap in workload commands.
- Blocks ad-hoc env creation/activation (`conda create`, `venv`, `source .../activate`).
- Keeps env setup in profile config (`setup_commands` + `slurm_defaults`).

Override only when explicitly required:

- Set `execution.allow_custom_env_override=true` in config.
- Use low-level `render-job --allow-env-override`.

Auto package repair is controlled by `execution.auto_package_repair` in config (`enabled`, `max_repairs_per_run`, `preflight_max_rounds`, `preflight_timeout_seconds`, `pip_install_args`, `module_to_package`, `enforce_accelerator_compatibility`, `profile_overrides`).
Installer strategy is policy-driven: `installer_order` (default `["conda","pip"]`) tries conda first, then pip fallback; GPU defaults still prefer pip for heavy GPU stacks (`jax/jaxlib/torch/tensorflow`) unless overridden.
Per-module mapping supports installer-specific entries (`"module_to_package": {"torch": {"conda":"pytorch","pip":"torch"}}`).
Default Gautschi GPU overrides map `jax`/`jaxlib` to `jax[cuda12]` so GPU-profile repairs prefer CUDA-compatible JAX installs.
Default Gilbreth GPU overrides map `jax`/`jaxlib` to `jax[cuda12]` as well.
Default Bell GPU overrides map `jax`/`jaxlib` to `jax[cuda12]` as well.
Repair preflight keeps pip cache/temp directories on scratch-safe paths, uses environment-scoped scratch targets to avoid cross-environment contamination, and injects the selected target into rerun `PYTHONPATH` for deterministic visibility.
Transport retry policy is controlled under `execution.transport` and supports bounded retries with jitter for transient SSH/SCP failures.

## Dry Run

Use `--dry-run` to preview mutating commands without side effects:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py --dry-run run-workload \
  --workload "gpu smoke" \
  --command "python3 -c \"import torch\""
```
Dry-run returns a deterministic plan payload; no config/write/submit/cancel actions are executed.

## Health checks

Always run before first workload for each user/profile:

```bash
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gautschi-cpu
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gautschi-gpu
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gilbreth-cpu
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile gilbreth-gpu
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile bell-cpu
python skills/cluster-slurm/scripts/cluster_slurm.py doctor --profile bell-gpu
```

If a profile is still on placeholders, commands fail with a setup hint. Run:
```bash
python skills/cluster-slurm/scripts/cluster_slurm.py setup --cluster <gautschi|gilbreth|bell>
```
Do not infer SSH targets or accounts from previous run ledgers, logs, or unrelated workspaces. Always take initial setup values directly from the user.

## References

- Quickstart and common commands: `references/quickstart.md`
- Full editable template: `references/config.template.json`
- Operator runbook: `references/operator-guide.md`
- Agent integration contract: `references/agent-integration.md`
