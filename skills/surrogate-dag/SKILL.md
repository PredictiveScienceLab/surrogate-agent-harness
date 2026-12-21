---
schema_version: 1
kind: skill
id: surrogate-dag
name: surrogate-dag
description: Orchestration library for the full surrogate-modeling harness — a typed plan DAG with validated handoffs, budget preflight wiring, two-currency spend accounting, and the lower-bound reconstruction veto. NOT invoked directly; the surrogate-modeling skill drives it via dag_cli.py. Install it only if you are using the full orchestrator.
summary: DAG/spend/veto library backing the full surrogate-modeling orchestrator. A dependency, not a task skill.
role: library
---

# surrogate-dag — orchestration library

This is **not a task skill**; do not invoke it to do work. It is the machinery the
`surrogate-modeling` orchestrator drives. `surrogate-modeling-lite` does not use it — that
skill sequences the same steps by hand instead.

| path | what it is |
|---|---|
| `dag_cli.py` | CLI: `build`, `check [--final --save]`, `status`, `veto`, `set-status`, `spend {record,show,replan}` — see below |
| `schema.py`, `edges.py` | node/edge types and typed-handoff validation |
| `build.py`, `executor.py` | construct a plan DAG (incl. `from_preflight`) and walk it |
| `spend.py` | two-currency (token + simulation) accounting across attempts |
| `veto.py` | DR lower-bound reconstruction veto — a basis that cannot reach the threshold |

Driven by: `surrogate-modeling` (the full orchestrator).

## `dag_cli.py` subcommands

Run every command from the **project root** (the directory holding `surrogate/`, where
`model.py` lands) with `--base-dir .`; `build` stamps artifact paths relative to it. This
is the complete set — there is no `validate`, no `set-metrics`, and no `build --parent`.

| subcommand | what it does | example |
|---|---|---|
| `build` | starting DAG from a preflight plan (`--fields u,v` for multi-field; `--id` names the DAG) | `python dag_cli.py build --plan surrogate/preflight_plan.json --out dag.json --base-dir .` |
| `check` | validate the DAG definition + every edge whose upstream node is `done`; exit 2 on a hard-gate fault. `--final` validates every edge regardless of node status (use once all nodes are done; neither form looks at `results.json`, which the harness writes after the session); `--save` persists findings into the DAG ledger | `python dag_cli.py check --dag dag.json` |
| `status` | node statuses, what is runnable next, `parent_dag`/`replan_reason`, budget banner | `python dag_cli.py status --dag dag.json` |
| `veto` | lower-bound reconstruction veto on every DR basis; exit 2 = no regressor on this basis can reach `--threshold` (`--margin`, `--save` optional) | `python dag_cli.py veto --dag dag.json --threshold 0.05` |
| `set-status` | set a node's status (`pending`, `running`, `done`, `advisory`, `failed`, `skipped`), appended to the ledger | `python dag_cli.py set-status --dag dag.json --node collect --status done` |
| `spend record` | read this attempt's spend off the DAG's node `metrics` into the campaign ledger (`--reused-data`, `--note` optional) | `python dag_cli.py spend record --dag dag.json --ledger budget_spend.json` |
| `spend show` | print the ledger totals | `python dag_cli.py spend show --ledger budget_spend.json` |
| `spend replan` | plan the next strategy against declared budget minus spend; exit 2 = remaining infeasible. Always pass `--budget` (a missing file is an empty budget) | `python dag_cli.py spend replan --ledger budget_spend.json --budget budget.yaml --input-dim 2 --output-type scalar` |

Node `metrics` (`{"sim_calls": N}` on `collect`, `{"compute_seconds": t}` on training
nodes) are set by editing `dag.json` directly. A re-plan is a second `build` with
`--id dag-2 --out dag2.json`, then `parent_dag`/`replan_reason` set by editing that JSON.
