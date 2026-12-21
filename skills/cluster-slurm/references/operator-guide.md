# cluster-slurm operator guide

## Deterministic execution model

1. Resolve profile (explicit -> gpu indicators -> default profile).
2. Build header from `slurm_defaults` + overrides + cluster requirements.
3. Render/upload job script.
4. Pre-submit validation with `sbatch --test-only`.
5. Apply one-pass known fixups (for example missing `gres=gpu:1` on GPU-required partitions).
6. Submit, monitor, fetch logs.
7. If failed and missing modules are detected, run bounded package-repair rounds.
8. If CPU run shows GPU-required signatures, perform one bounded GPU fallback rerun.

## Setup behavior

- Setup asks for SSH target and environment setup mode first.
- Scheduler account inference uses `sacctmgr`, `sshare`, `slist`, and `sbatch --test-only`.
- Inference includes confidence score + reason trace.
- High-confidence inference auto-applies.
- Low-confidence or ambiguous inference requires user confirmation.

## Safety rules

- Inline bootstrap/ad-hoc env creation is blocked by default.
- Profile setup commands are the source of truth.
- `--dry-run` previews mutating commands without side effects.
- Run ledger writes are lock-protected and atomic.
- Transport retries are bounded and only applied to transient failures.

## Troubleshooting ladder

1. `doctor --profile <id>`
2. `plan-workload ...`
3. `run-workload --wait --fetch-logs`
4. `triage-failure --run-id <id>`
5. Update config policy (`auto_package_repair`, `transport`, profile overrides)
6. Re-run with `--refresh-discovery` during setup when account state changed

## Config migration

- `config_version` is mandatory.
- Older configs are auto-migrated to current version on load.
- Migration adds missing execution policy blocks while preserving user overrides.
