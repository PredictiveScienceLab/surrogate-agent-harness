# cluster-slurm agent integration

## Stable response fields

All success payloads are JSON objects. Agent consumers should rely on:

- `ok`
- `result`
- `error_code` (on failures)
- `result.decision_trace` when available
- `result.applied_fixes` when available
- `result.next_actions` when available

## High-value commands

1. `plan-workload` for no-submit planning.
2. `run-workload` for submit/monitor/repair/fallback orchestration.
3. `triage-failure` for root-cause and next-action generation.
4. `doctor` for profile health checks.

## Failure handling contract

On failure, parse:

- `error_code`
- `error`
- `details` (if present)
- `stderr`/`stdout` for shell failures

Recommended branch logic:

1. `PROFILE_NOT_CONFIGURED` -> run setup.
2. `SUBMIT_VALIDATION_FAILED` -> inspect header/partition/account.
3. `PACKAGE_REPAIR_FAILED` -> inspect mapping + pip policy overrides.
4. `COMMAND_FAILED` with transient transport signatures -> safe retry at caller if policy permits.

## Idempotency and dry-run

- Use `--dry-run` before mutating operations in autonomous loops.
- For repeated workflows, reuse existing `run_id` when reruns are intended.
- Run state writes are atomic and lock-protected.
