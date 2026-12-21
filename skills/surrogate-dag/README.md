# Shared DAG — typed-edge orchestration for surrogate builds

A plan to build a surrogate is a **DAG of skill-invocation nodes** connected by
**typed edges** (validated data contracts). This package is the representation +
integrity layer. Full design: `notes/090-dag-orchestration.md`.

It is deliberately **agent-side**, in `skills/surrogate-shared/` — NOT in `tools/harness.py`.
The harness is the independent examiner ("no agent involvement in evaluation"); the
DAG is the student's reasoning. Keeping it here also means it works when a skill is
vendored into a real workspace with no harness present.

## What this is (slice 1) — and is not

- **Is**: a typed DAG data structure, a catalog of edge validators, DAG-definition +
  data-contract integrity checks, and a trivial readiness/ledger pass.
- **Is not**: a skill-running engine. The agent still drives each skill. Re-planning
  on failure is **doctor-driven and non-deterministic** — the agent designs the next
  DAG from the diagnosis; there is no fixed strategy ladder ("otherwise it's a script").

## Layout

```
schema.py     DAG / Node / Edge / Artifact — topology, cycle detection, ledger, JSON
edges.py      the typed-edge catalog + validate_edge (structural validators)
executor.py   validate_structure (definition) + validate_edges (contracts) + ready_nodes
veto.py       lower-bound vetoes (DR reconstruction floor > threshold -> re-plan)
spend.py      two-currency spend ledger + re-plan against the REMAINING budget (B1b)
build.py      from_preflight — a preflight plan -> the starting DAG topology
dag_cli.py    build / check / status / set-status / spend — the wiring the agent runs
__init__.py   re-exports the above
tests/        labeled good/bad corpus per edge type + a multi-field DAG + from_preflight
```

## CLI (how validate_edges gets used)

The agent builds a `dag.json` from its preflight plan and validates each handoff:

```bash
DAG=$SKILLS_DIR/surrogate-dag/dag_cli.py
python $DAG build --plan preflight_plan.json --out dag.json [--fields u,v]
python $DAG set-status --dag dag.json --node collect --status done
python $DAG check --dag dag.json        # exit 2 on a hard-gate edge fault
python $DAG status --dag dag.json       # statuses + what's runnable next
```

`from_preflight(plan, fields=...)` maps `method_key` to the topology: scalar →
`collect→regress`; field → `collect→reduce→regress`; multi-field → per-field fan-out +
`combine`; FNO → `collect→operator`. It refuses an `infeasible` plan.

## Nodes and edges

Node kinds (v1): `preflight · collect · reduce · regress · operator · combine · evaluate`.
`combine` (multi-field fan-in) and `preflight` (the budget planner) are first-class.

Typed-edge catalog (producer → consumer), each with a **structural** contract:

| EdgeType | Artifact | Producer → Consumer |
|---|---|---|
| `BudgetPlan` | `preflight_plan.json` | preflight → collect |
| `SurrogateData` | `surrogate_data/` (`data_*/X.npy`, `Y_<field>.npy`, `meta.json`) | collect → reduce/regress/operator |
| `DRManifest` | `dr_manifest.json` + `data_*/Y_<output>.npy` (n, rank) | reduce → regress |
| `FieldPredictions` | dir of per-field `Y_<field>.npy` | regress → combine |
| `SurrogateModel` | `model.py` + `X_test.npy` + `Y_test.npy` | regress/operator/combine → evaluate |
| `Metrics` | `results.json` | evaluate → (terminal) |

## Gating doctrine (soft for now)

Edge validation is **structural, never performance** — it asserts a handoff is
*well-formed*, never that the pipeline will *pass*. A field surrogate with a high
reconstruction floor still has a valid `DRManifest` edge. A failed edge contract is the
one **correctness hard gate** here (the consumer can't run on malformed input), so its
findings carry `hard_gate=True`. The `SurrogateModel` validator reuses the passthrough
static scan, so a simulator import surfaces as an `edge_model_passthrough` fault.

Performance gates stay **advisory** (the metric doctor's job at a node is *continue vs
re-plan*, not pass/fail) — with ONE exception: the **lower-bound veto** (`veto.py`). A
veto aborts a strategy when a node metric is a PROVEN lower bound on the final metric that
already exceeds the threshold, so it can never kill a strategy that would have passed.
Implemented: the DR reconstruction floor — a reduced surrogate decodes through the basis,
so `prediction_nRMSE ≥ reconstruction_nRMSE`; if a field's held-out reconstruction nRMSE
exceeds the case threshold, no regressor on that basis can pass → re-plan (raise PCA
rank/variance, VAE, or FNO) BEFORE training. Run it after a `reduce` node:

```bash
python $DAG veto --dag dag.json --threshold <case_nrmse_threshold>   # exit 2 = re-plan
```

It is the threshold-aware promotion of the DR doctor's advisory `recon_floor`.

## Re-plan against the REMAINING budget (`spend.py`)

A re-plan is a NEW DAG (`parent_dag` chain), and each attempt SPENDS. Without
accounting, `preflight` re-plans against the FULL declared budget every time — blind to
what earlier attempts burned — so the campaign discovers it is out of budget only by
hitting the wall. `spend.py` tracks spend across attempts and re-plans against
`total − spent`, so an unaffordable next strategy is caught BEFORE collecting/training
for it. Two currencies, different re-spend semantics:

- **simulator calls / seconds** — spent once at collect and REUSABLE across attempts
  (sunk). A replan that reuses the dataset adds zero new sim calls.
- **compute (wall-seconds / GPU-hours)** — RE-SPENT every attempt; training never gives
  the old compute back.

This split is why the dr+gp → FNO replan is the high-stakes one: it reuses the data (0
new sim calls) but escalates the compute class — so "out of budget on replan" is mostly
a compute question. `remaining_budget` reduces the sim and compute caps independently;
re-planning is then just `plan_case(budget=remaining)`, reusing the whole feasibility
ladder. Spend is read off node metrics the agent records as it runs them (collect:
`{"sim_calls": ...}`; train: `{"compute_seconds": ...}`).

```bash
DAG=$SKILLS_DIR/surrogate-dag/dag_cli.py
python $DAG spend record --dag dag.json --ledger budget_spend.json   # after an attempt
python $DAG spend show   --ledger budget_spend.json                  # campaign totals
python $DAG spend replan --ledger budget_spend.json --budget budget.yaml \
       --input-dim 10 --output-type scalar     # exit 2 = remaining budget infeasible
```

## Use

```python
import sys; sys.path.insert(0, "skills/surrogate-shared")
import dag

plan = dag.DAG(id="d1", strategy="scalar_gp", base_dir="/path/to/workspace",
               nodes=[...], edges=[...])

# 1. definition integrity (no disk)
problems = dag.validate_structure(plan)          # [] == well-formed

# 2. data-contract integrity (validates artifacts that exist on disk; ledgers events)
report = dag.validate_edges(plan)                # {ok, n_checked, findings, edge_results}

# 3. what's runnable next (pending nodes whose upstream producers are `done`)
nxt = dag.ready_nodes(plan)

# the agent runs the skill for `nxt`, then:
plan.set_status("collect", "done")               # appends to the DAG ledger

# re-plan: a new DAG with provenance
plan2 = dag.DAG(id="d2", parent_dag="d1",
                replan_reason="recon_floor (0.12) > threshold (0.05): basis caps the fit",
                nodes=[...], edges=[...])
```

## Ledger = DAG + traversal

There is no separate ledger format. `DAG.to_dict()` serializes nodes (status, metrics,
doctor reports), edges, and the append-only `events` log; a re-plan is a new `DAG`
record with `parent_dag` + `replan_reason`. The full attempt history — and why each
strategy was abandoned — is replayable, satisfying CLAUDE.md's traceability and
realizing the run-ledger roadmap item as the DAG's own event log.

## Next slices (not built)

- The lower-bound veto, once the bounds problem is settled.
- A real end-to-end run: drive an actual case build through the DAG (build → per-step
  check → re-plan), refining the artifact-path conventions and the `combine` contract
  against a live multi-field case.
