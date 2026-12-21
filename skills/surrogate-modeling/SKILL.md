---
schema_version: 1
kind: skill
id: surrogate-modeling
name: surrogate-modeling
description: Build a fast, JAX-differentiable surrogate of an expensive simulator or dataset, with budget preflight, a typed plan DAG, spend accounting, and a reconstruction veto. Use this FIRST as the entrypoint whenever the task is 'build a surrogate/emulator/reduced model' — it decides the method and routes to the regression, dimensionality-reduction, multi-fidelity, and neural-operator skills.
summary: Orchestrate simulator → data → reduction → regression → surrogate.
role: leaf
---

# Surrogate Modeling

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

Replace an expensive simulator with a fast, JAX-differentiable model.

This skill **orchestrates** three concerns:
1. **Data collection** — sample the simulator efficiently (Sobol, budget management)
2. **Reduction** — if outputs are curves/fields, reduce them first (invoke `dimensionality-reduction` skill)
3. **Regression** — fit a model from inputs to (reduced) outputs (invoke `regression` skill)

## Steps

### 0a. Pick the path — fast path vs full orchestration

Scale the machinery to the case. The planning/accounting layer (preflight, the DAG,
spend, the veto) is **fail-fast + insurance, not a build-quality multiplier** — it pays
when feasibility/budget is in question or a multi-step build could go wrong, and is pure
overhead on a build that was going to succeed anyway. A measured A/B/C study
(`notes/091-skill-family-hardening-and-tiering.md`) found the full
orchestration cost **~3.4× the tokens of the no-DAG path for an identical result** on a
2-input scalar case, but on an infeasible-budget case it fail-fasted in ~10k tokens and
**0 sims** while the no-DAG arm burned the whole budget to reach the same verdict.

- **Fast path** — take it when ALL hold: **no budget of any kind** (no `budget.yaml`, no
  `SIMULATION BUDGET` line in the prompt, and no `run_context.json` anywhere up from your
  workspace), **scalar output**, and a **cheap local simulator**. Skip preflight, the DAG, spend, and the veto.
  Just: collect (step 4) → fit regression (step 6) → export the companion (step 6b) →
  deploy smoke test → evaluate. This is the common easy case.
- **Full orchestration** — take it when ANY hold: a **budget** of any kind exists — a
  `budget.yaml`, a `SIMULATION BUDGET` prompt line, or a `run_context.json` carrying the
  harness's enforced session deadline (→ preflight can fail-fast on an infeasible/tight
  plan before you burn sims), the output is a **field /
  curve / multi-field** (→ DR + the lower-bound veto + typed handoffs), the **input is a
  field** (step 1b → the planner routes it to an operator or to input reduction), or you are
  **re-planning** after a failed attempt (→ spend accounting across attempts). Use steps
  0–0b and the DAG throughout.

Three rules that are NOT tiered:
- **Integrity is universal.** The passthrough probe, the deploy smoke test, and the
  autodiff check run on EVERY build, fast path included — they are cheap and catch the
  bugs that no nRMSE reveals. The fast path skips *planning*, never *checking*.
- **Failure escalates.** If a fast-path build fails its gate (or you must try a second
  strategy), you are now re-planning — switch to the full orchestration (read the doctors,
  design a DAG, account spend) rather than blindly retrying.
- **Checkpoint-first.** Never end your turn with the deliverable existing only inside a
  background process. Before starting any long-running training, make sure a gradeable
  `model.py` + weights already exist on disk — even a cheap baseline. Treat every turn
  as if it may be your last, because the harness grades whatever is on disk when your
  session ends. If you must run long training, either wait for it in-session or
  checkpoint a usable model first. (There is no "later": when the session ends —
  voluntarily or at the limit — everything it spawned ends with it.)

### 0. Preflight: plan to the budget BEFORE collecting

If any budget exists (a stated wall-time, simulator-call cap or CPU/GPU/SU limit, or
the harness's `run_context.json` session deadline — see 0a), run the **preflight
planner** before touching the simulator. It is side-effect-free
(like cluster-slurm's `plan-workload`): it routes the case to a starting method,
estimates how many samples the budget affords, and returns a feasibility verdict —
so you warn the user *up front* instead of discovering trouble after burning sims.

1. Only when the prompt states a budget (e.g. a `SIMULATION BUDGET` line), extract it
   into `budget.yaml` at the project root — the directory holding `surrogate/` (the
   agent fills this; the data-collection core never reads it). If the prompt states no
   budget, do NOT write one: preflight reads the session deadline from
   `run_context.json` by itself, and a missing `budget.yaml` is an empty budget, not
   an error.
   ```yaml
   budget:
     simulation:
       max_calls: 2000            # and/or
       max_seconds: 7200          # total simulator wall-time
       cost_per_call_seconds: 8.0 # declared estimate (overrides measured)
     compute:
       where: cluster             # local | cluster
       max_gpu_hours: 4
   ```
2. Run it (from your surrogate dir, once `problem_def.py` exists):
   ```bash
   python preflight.py --problem problem_def [--budget ../budget.yaml] \
       [--data surrogate_data] --out preflight_plan.json
   # --budget only if you wrote one (a missing file reads as an empty budget, not an error)
   # exit 0 = ok; exit 2 = infeasible OR session deadline passed (do not start collection)
   # run_context.json (the harness's enforced session deadline) is auto-discovered by
   # walking up from cwd, stopping at the sandbox root; --run-context PATH overrides.
   # Absent file = no session budget known.
   # Leave the plan where it lands (surrogate/preflight_plan.json): step 0b reads it there.
   ```

Read the verdict before collecting:
- **`infeasible` / `infeasible_single_call`** — STOP. If one simulator call already
  exceeds the whole budget, tell the user the task is impossible **before** running it
  — never burn the singular run to find out.
- **`tight`** — the budget affords fewer samples than the method's data floor. The gate
  is advisory: the build still proceeds, but warn the user a low-fidelity result is
  likely and offer options (raise budget / accept low fidelity / cheaper method)
  **before** proceeding. Building from a tight plan stamps a `budget_flag` into the DAG
  ledger and prints a loud banner in `dag_cli build`/`status`, so a low-fidelity build is
  unmissable on review even in a headless run with no one to warn.
- **`session_tight`** — the remaining **agent session** (read from the harness's
  `run_context.json` deadline — the enforced value, not the declaration) cannot fit the
  planned collection + training. If the deadline has already passed this is a hard STOP:
  checkpoint a gradeable `model.py` + weights immediately. Otherwise shrink the plan to
  fit, or checkpoint a baseline model FIRST and spend what is left improving it. Never
  start a training you cannot see finish — the harness grades whatever is on disk when
  the session ends, and background jobs die with the session.
- **`unknown_cost`** — a wall-time budget with no per-call cost. Either declare
  `cost_per_call_seconds`, or knowingly run the opt-in one-call measurement, then re-plan.
- **`modest` / `feasible`** — proceed; use the plan's `n_train_target` as your `grow`
  target. The planner ADVISES; it never auto-switches your method.

Cost resolution order: a hand-declared `cost_per_call_seconds` overrides a value
measured from already-collected data, which overrides the `problem_def` estimate. With
none of these, cost is unknown — measure with one call or declare it.

### 0b. Build the plan DAG, then validate every handoff

Once you have a feasible preflight plan, materialize it as a **DAG** and use it as the
ledger for the build. The DAG's typed edges are validated *data contracts* — running
the check after each skill step catches a broken handoff (a missing file, a rank
mismatch, a simulator import in `model.py`) immediately, instead of as a confusing
crash two skills later. Tooling: `$SKILLS_DIR/surrogate-dag/dag_cli.py`.

**Run every `dag_cli.py` command from the project root** — the directory that holds
`surrogate/` and where `model.py` lands — with `--base-dir .`. The build stamps each
artifact path relative to that root, at the location the leaf skills write to when you
follow steps 4–6b from the same root: `surrogate/preflight_plan.json`,
`surrogate/surrogate_data`, `dr/run` (`dr_<f>/run` per field), and the root itself for
the model (`model.py` + `X_test.npy`/`Y_test.npy`; the regression skill's own
`regression/` output dir is not a DAG artifact). Do not copy, symlink or re-stamp
anything to make a check pass; if the
first `check` after `regress` reports a missing artifact, the step that should have
written it did not run from the root.

```bash
DAG=$SKILLS_DIR/surrogate-dag/dag_cli.py        # run from the project root

# build the starting DAG from the plan (multi-field: pass --fields u,v)
python $DAG build --plan surrogate/preflight_plan.json --out dag.json --base-dir .
python $DAG set-status --dag dag.json --node preflight --status done

# after EACH skill writes its artifact, mark the node and validate the handoff:
python $DAG set-status --dag dag.json --node collect --status done
python $DAG check --dag dag.json            # exit 2 = a hard-gate edge fault; fix before proceeding
python $DAG status --dag dag.json           # node statuses + what's runnable next
#   ... reduce (field cases), regress, combine (multi-field) the same way ...
```

`check` validates every edge whose upstream node is `done`, so run it after each
`set-status`; the `check` after `regress` is your in-session audit of the build. `check
--final` validates **every** edge regardless of node status, so a producer that has not
run yet is reported as a missing artifact: run it only once every node is marked done.
Neither form looks at `results.json` — the harness's evaluator writes that **after your
session ends**; never write one yourself. `check --save` persists the findings as ledger
events in `dag.json`.

The DAG topology follows the method the planner chose (scalar → `collect→regress`;
field → `collect→reduce→regress`; multi-field → per-field fan-out + `combine`; FNO →
`collect→operator`; field input with a scalar output → `collect→encode→regress`). Preflight
reads the input kind from `problem_def.py`: a field input with a field output is planned as
an FNO from the start, never as PCA + GP. Edge validation is **structural only** — it confirms the handoff
is well-formed, never that the metric will pass (that is the doctor's job at each node).

When the terminal `evaluate` does not pass, do NOT mechanically retry. Read the doctors
across the DAG (step 6d) and **design a new DAG**. A re-plan is simply a second `build`
— there is no `build --parent` and no re-plan subcommand:

```bash
python $DAG build --plan surrogate/preflight_plan.json --out dag2.json --id dag-2 --base-dir .
```

then set the top-level `"parent_dag": "dag-1"` and `"replan_reason": "<doctor
diagnosis>"` keys in `dag2.json` by editing the JSON (`status` prints them), and drive
`dag2.json` from there. Run each candidate back through the preflight (step 0) so an
over-budget strategy (e.g. FNO with too few trajectories) is pruned before you collect
for it.

**Re-plan against the REMAINING budget, not the full one.** Each attempt spends, and
re-planning blind to that spend means the campaign only discovers it is out of budget by
hitting the wall. After an attempt, record its spend, then re-plan against what's left:

```bash
python $DAG spend record --dag dag.json --ledger budget_spend.json [--note "<why>"]  # reads node metrics
python $DAG spend show --ledger budget_spend.json
python $DAG spend replan --ledger budget_spend.json --budget budget.yaml \
       --input-dim <d> --output-type <scalar|curve|field>   # exit 2 = remaining infeasible
# field inputs: add --input-kind field, or the re-plan falls back to the scalar-input methods
# pass --budget budget.yaml even when you wrote no budget.yaml: a missing file is an empty budget
```

Record spend on the node metrics as you run. **There is no `set-metrics` subcommand** —
write the node's `metrics` dict directly into `dag.json` (load the JSON, set
`nodes[i]["metrics"]`, dump it back), which is what `spend record` reads. The `collect`
node gets `{"sim_calls": N}`, training nodes `{"compute_seconds": t}` (`gpu_hours` if on
a GPU). The two currencies
differ: **sim calls are reusable** across attempts (a replan that reuses the dataset
adds zero), but **compute is re-spent every attempt**. This is why the dr+gp → FNO
escalation is the dangerous replan — it reuses the data but needs fresh GPU-class
compute; `spend replan` flags `compute_exhausted_on_replan` when that budget is gone, so
you tell the user before training again. (`grow-until`'s simulation ledger gives the
`sim_calls`; training wall-time gives `compute_seconds`.)

### 1. Understand the simulator

Read the simulator code. Identify:
- **Inputs**: how many, what type, what bounds
- **Outputs**: scalar? curve? field? multi-field?
- **Cost**: how long per simulation
- **Fidelity levels**: is there more than one version of the *same* output —
  a cheap approximate one and an expensive accurate one?

**If the simulator exposes multiple fidelity levels** (e.g. `simulate_hf` /
`simulate_lf`, coarse vs. fine mesh, short vs. long rollout) of the same
quantity, and the expensive high-fidelity runs are the binding constraint, this
is a **multi-fidelity** problem — use the `multi-fidelity` skill instead of the
single-fidelity flow below. It fuses abundant low-fidelity and scarce
high-fidelity data into one HF surrogate (default: autoregressive co-kriging),
and falls back to plain `regression` when the fidelities aren't correlated
enough to help. Read `$SKILLS_DIR/multi-fidelity/SKILL.md`. Data collection
(steps 1–4) and deploy (step 7) still apply; only the model-fitting step changes.

**If you have pre-existing data (no simulator):**
1. In `problem_def.py`, set `simulator=None` and `dataset_path="path/to/data"`.
2. Skip `verify`.
3. Run `grow` once — this splits the data into train/val/test and saves index files.
4. Proceed to the regression skill for model fitting.

### 1b. Field inputs (initial conditions, coefficient fields, images)

If the input is an array rather than a few bounded numbers, the scalar flow (Sobol
points in a box, a GP over them) does not apply. Decide two things.

**How a sample is made.** A field cannot be drawn from bounds, so say it in
`problem_def.py` (MODE 3 in the template):

| The case gives you | Declare | Wrapper function |
|---|---|---|
| a solver that draws its own input from a seed (most PDE benchmarks), or a fixed pool of inputs to pick from | `generator=generate` | `generate(n, seed) -> (X, {"name": Y})` |
| an input distribution and a separate `X -> Y` solver | `input_sampler=sample_inputs, simulator=simulate` | `sample_inputs(n, seed) -> X`, `simulate(X) -> {"name": Y}` |
| arrays already on disk | `simulator=None, dataset_path=...` | none |

Declare the input as `InputVar(name=..., type="field", shape=<per-sample shape>)`. X is
stored in the case's own layout, `(n, *shape)`; keep the layout the final `predict`
will be given. `verify`, `grow` and `grow-until` work as for scalar inputs; each batch
gets its own seed, recorded in `run_state.json`, and train / val / test never share
one. A generator must return different samples for different seeds: `verify` checks it.

A **fixed pool** (pick inputs by index) must not draw indices independently per call: the
same input would land in train and test. Write `generate(n, seed, role="train", skip=0)`
and give each role its own region of the pool (template in `simulator_wrapper.py`); the
collector passes `role` and `skip` when the function takes them. After every `grow` it
compares the inputs of the three splits and stops if any is shared.

If the case limits solver calls, set `max_simulations=<limit>` in `ProblemSpec`. The
collector then refuses to go past it, counting every sample of every split. A
`max_simulations` in the config can lower that limit, never raise it.

Large samples: the collector holds a split in memory and writes plain `.npy`. Work out
bytes per sample times the number you plan to collect before the first `grow`. If that
does not fit, generate on the cluster and collect fewer, or coarsen the grid in the
wrapper; a model trained on a coarser grid must still accept and return the case's
full-size arrays (`fno.py` does).

**Which method.** Route by input and output together:

| Input | Output | Method |
|---|---|---|
| scalars | scalar | `regression` |
| scalars | curve / field | `dimensionality-reduction` + `regression` (then step 6c if it plateaus) |
| **field** | **field / trajectory on the same grid** | **`neural-operator`** (`fno.py`), directly after collection. Skip steps 5 and 6 |
| **field / image** | **scalar or a few numbers** | **reduce the input** with `encode_inputs.py`, then `regression` on the scores |

Field or image in, scalar out:

```bash
python encode_inputs.py --data surrogate_data --out surrogate_data_encoded   # PCA of the inputs, fitted on train only
# regression: data = {"from_surrogate": "../surrogate/surrogate_data_encoded", "output": "<name>"}
# then copy surrogate_data_encoded/input_encoder.{py,npz} next to workspace/model.py:
# the regression companion (step 6b) finds them and encodes the raw X inside predict().
```

Read `encode_report.json`: if the inputs are not low-rank (it stops at `--max-rank`
below the asked variance, or the regressor plateaus whatever you do), the scores are
losing what matters. The alternative is a small convolutional network on the raw
input, which you write yourself (`regression`'s `nn.md` for the training protocol).

### 2. Set up the surrogate directory

```bash
mkdir -p surrogate
cp $SKILLS_DIR/surrogate-modeling/scripts/*.py surrogate/
```

### 3. Wrap and verify the simulator

Edit `surrogate/simulator_wrapper.py`:

```python
def simulate(X):
    """X: (n, d) → dict of output arrays. (Field inputs: see step 1b.)"""
    ...
```

Verify:
```bash
cd surrogate
python run.py --problem problem_def verify
```

Iterate until verify passes. Costs 3 simulations (reusable as training data).

### 4. Collect data

```bash
python run.py --problem problem_def grow      # collect initial batch + val/test
python run.py --problem problem_def grow      # add more data if needed
```

**Honor the budgeted draw.** When a budget produced a plan (step 0), the DAG's
`collect` node carries the plan's `n_train_target` as `max_train_samples` (plus the
`sim_call_budget` cap and per-call cost). Pass it into `run.py` so the autonomous loop
stops at the budgeted draw instead of the 10000-sample default — otherwise the
plan→execution loop is open and a single attempt can silently overspend:

```bash
echo '{"max_train_samples": <collect.params.max_train_samples>}' > collect_config.json
python run.py --problem problem_def grow-until --config collect_config.json
```

With no declared budget the `collect` node carries no cap and the default applies. (The
recorded `sim_call_budget` / `cost_per_call_seconds` are not consumed by `run.py` yet —
they are the per-attempt simulator-spend accounting that the replan-against-remaining
follow-up, B1b, will read from the ledger.)

Data collection is managed by `run.py`:
- Separate sequences for train/val/test: Sobol (nested) for d <= 40, LHS for d > 40
- Training data is cumulative (never discarded)
- Simulation ledger tracks every call
- Approximate 70/20/10 split (train/val/test), subject to minimum set sizes
- Evaluation and confidence intervals handled by the regression skill

### 5. Reduce outputs (if needed)

If outputs are curves, fields, or multi-field data, you **MUST** use the
project's `dimensionality-reduction` skill. Do NOT roll your own PCA
(no sklearn.decomposition.PCA, no hand-written SVD pipeline). The DR
skill writes a manifest the regression skill consumes via `from_surrogate`.

Read `$SKILLS_DIR/dimensionality-reduction/SKILL.md` and
`$SKILLS_DIR/surrogate-modeling/references/methods/pca_reduction.md` for the
full protocol. The standard invocation, run from your case workspace:

```bash
mkdir -p dr
cp -r $SKILLS_DIR/dimensionality-reduction/scripts/* dr/
cd dr
# Create dr/data_def.py pointing at the surrogate workspace:
#   from prepare import DataSpec
#   data_spec = DataSpec(
#       name="<field_name>",
#       from_surrogate="../surrogate/surrogate_data",
#       output="<field_name>",          # which Y_<name>.npy to reduce
#       feature_shape=(<n_points>,),     # shape per sample, e.g. (100,)
#   )
python run.py --data data_def pca --variance 0.999 --output-dir run
cd ..
```

This produces `dr/run/` with `dr_manifest.json`, a `decode.py` companion, and
per-split `data_*/Y_<field_name>.npy` holding the PCA scores Z (shape `(n, rank)`).
The scores Z become the regression targets instead of the raw outputs.

**Before training the regressor, run the lower-bound veto.** A reduced surrogate decodes
through the PCA basis, so its prediction error can never beat the basis's reconstruction
error. If the held-out reconstruction nRMSE already exceeds the case threshold, NO
regressor on this basis can pass — stop and re-plan (raise `--variance`/rank, escalate to
a VAE, or switch to a grid neural-operator) instead of wasting the fit:

```bash
# from the project root (where dag.json lives), after `set-status --node reduce --status done`
python $SKILLS_DIR/surrogate-dag/dag_cli.py veto --dag dag.json --threshold <case_nrmse_threshold>
# exit 0 = the basis can support the threshold; exit 2 = re-plan (the basis is the cap).
```

This veto is SAFE — being a mathematical lower bound, it never rejects a basis that could
have passed. (For a multi-field case it checks each field's basis separately.)

- **Per physical field**: run PCA separately on each field (do not combine fields in one PCA)
- **For time-dependent fields**: flatten the full time history per run into
  one vector before PCA (see `references/methods/pca_reduction.md`)

**Spatiotemporal fields (CRITICAL):** Flatten the full time history per
run into one vector for PCA. Time is NOT a regression input — dynamics
are captured in the PCA basis vectors. Do NOT treat each timestep as a
separate sample.

### 6. Fit the regression

> **Checkpoint-first reminder:** before launching any training you might not watch
> finish, a gradeable `model.py` + weights must already exist on disk (even a cheap
> baseline). A background training job dies with your session; it cannot rescue the run.

You **MUST** use the project's `regression` skill. Do NOT roll your own
regressor (no sklearn.gaussian_process.GaussianProcessRegressor, no
hand-written GP/MLP/RBF). The regression skill provides the
JAX-differentiable GP-with-ARD implementation, fitting, prediction,
and saving conventions the harness expects.

Read `$SKILLS_DIR/regression/SKILL.md` for the full protocol. The standard
invocation from your case workspace, consuming the DR run via
`from_surrogate`:

```bash
mkdir -p regression
cp -r $SKILLS_DIR/regression/scripts/* regression/
cd regression
# Edit data_def.py so `data = {"from_surrogate": "../dr/run", "output": "<field_name>"}`
# (the DR run names the PCA scores Y_<field_name>.npy, NOT "z"; for a scalar output
#  with no DR step, point at "../surrogate/surrogate_data" + "output": "<field>")
python run.py reset --data data_def
python run.py train --data data_def
python run.py predict --data data_def   # writes predictions.npy
cd ..
```

- Inputs: the simulator's input parameters X (handled automatically by from_surrogate)
- Outputs: PCA scores Z (if reduced) or raw Y (if scalar)
- **Always use GP with ARD when d ≤ 20.** The regression skill defaults to this.
- For multi-field data, build a separate GP per field.

If outputs were reduced via PCA, your final predictions for the harness
must be in the **original output space** (decoded back from Z), not in
PCA-score space. Use the DR manifest's basis to decode.

### 6b. Export the evaluator entrypoint (`model.py`)

The harness's evaluator does NOT consume saved predictions. It imports
your model directly. You MUST write:

```
{workspace}/workspace/model.py
```

exporting exactly:

```python
def load_model() -> M:        # NO arguments. Returns any JAX pytree.
def predict(model, X) -> Y:   # Pure JAX, differentiable w.r.t. X.
                              # Y in ORIGINAL output space (decoded).
```

The evaluator chdir's into `{workspace}/workspace/` before calling
`load_model`, so use `Path(__file__).parent` for robust paths. Also
save `X_test.npy` and `Y_test.npy` alongside `model.py`.

**Do NOT hand-author `model.py` — copy the canonical companion** from the regression
skill (`$SKILLS_DIR/regression/scripts/workspace_model.py`; it handles the sys.path /
circular-import / decode-shadow / per-field collision traps). It is ONE file with one
setting, `FIELDS`, that selects the mode:
- **Scalar** (no DR step) → `FIELDS = []`. `predict` returns the regression output.
- **Single reduced field/curve** (DR + regression) → `FIELDS = ["<name>"]`. `predict`
  returns `decode(GP.predict(X))` — the **decoded original field**, differentiable end to
  end. Keep your DR run reachable (auto-located at `dr/run`/`../dr/run`, or `dr_<name>/run`).
- **Multi-field** (several fields, each reduced separately) → `FIELDS = ["f1","f2",…]`
  in the evaluator's `Y_test` axis-1 order. It stacks per-field `decode(GP.predict(X))` →
  `(n, n_fields, …)`, each field at `regression_<f>/` + `dr_<f>/run/`. The DAG's
  `regress_<f> → combine` edge expects each field's decoded test prediction at
  `preds_<f>/Y_<f>.npy` (shape `(n, …)`; each field's dir is checked on its own); no leaf skill writes
  that file, so save it yourself (e.g. `decode(GP.predict(X_test))`) before marking
  `regress_<f>` done.

See `evaluation/README.md` → "Model Contract" for the full contract.

**Before declaring the build done, smoke-test the deliverable.** `model.py` runs in
a deploy environment you don't control (saved-model subdirs present, helper modules,
CWD ≠ run dir) — and the failures that bite are at *load* time, not modeling time (a
saved `pca/` dir shadowing `pca.py`; two `decode.py` colliding in `sys.modules`). Run
the deploy smoke test, which loads `model.py` exactly as the evaluator will, from a
scratch CWD, and calls `load_model()` + `predict()` on a tiny slice:

```bash
python $SKILLS_DIR/surrogate-shared/diagnostics/deploy_smoke_test.py \
    --model {workspace}/workspace/model.py \
    --x {workspace}/workspace/X_test.npy --check-grad   # exit 2 = will not load/run
```

A hard gate here (import error, a raising `load_model`/`predict`, a non-finite or
wrong-shaped output) means the harness would fail the same way at grading — fix it
before evaluating. It checks that the model **loads and runs**, not that it is correct
(that's the evaluator's job); the passthrough probe (6d) checks it isn't the simulator.

### 6c. `neural-operator`: for field inputs, or when PCA + GP plateaus on a grid-field output

**Field input, field output: this is the method, straight after collection (step 1b).**
The conditions below are for *scalar-input* problems only.


If the output is a **spatial field on a regular grid** (1D / 2D / 3D,
typically with a time axis) and the regression skill's test nRMSE has
plateaued **above the case threshold** despite calling `grow` 2+ times,
switch to the `neural-operator` skill — it fits an FNO directly from
grid fields, skipping the PCA reduction step.

Use `neural-operator` when **all** of these hold:
- Output is a 1D / 2D / 3D field on a regular grid.
- You have ≥ ~500 training trajectories (FNO needs data).
- PCA + GP cannot reach the threshold even after `grow-until`.

Do **not** use it when:
- Output is scalar or low-dim — GP is better.
- Training set is small (< ~200) — PCA + GP wins on data efficiency.
- Inputs / outputs are on an unstructured mesh — FNO assumes a regular grid.

> **Checkpoint-first reminder:** before launching any training you might not watch
> finish, a gradeable `model.py` + weights must already exist on disk (even a cheap
> baseline). A background training job dies with your session; it cannot rescue the run.

It replaces step 6 (do not stack it on top of regression); the rest of the
flow (data collection in steps 1–4, deploy in step 7) is unchanged. Read
`$SKILLS_DIR/neural-operator/SKILL.md` for the protocol.

### 6d. Read the doctors — and interpret cross-skill signals

Each sub-skill runs a **metric doctor** (shared core in
`$SKILLS_DIR/surrogate-shared/diagnostics`): `regression`'s `evaluate` and `neural-operator`
diagnose the predictor (`doctor_report.json`); `dimensionality-reduction`'s `pca`
diagnoses the basis (`dr_doctor_report.json`). Read them before iterating —
they emit `symptom → fix → next-action`, advisory by default, with one hard gate
(`passthrough`, nRMSE ≈ 0 ⇒ you wrapped the simulator; do not submit).

The evaluator also runs an **active passthrough probe**
(`evaluation/passthrough_probe.py`, part of the harness gate) that does NOT depend on a low
nRMSE: it AST-scans your `model.py` for simulator imports/calls/shims, and (when the
case sets `simulator_seconds_per_call:` in `expected.yaml`) times `predict()` against
the simulator's wall-time. Importing or calling the simulator from `model.py` is a
hard fail even if the numbers look perfect — so keep `model.py` self-contained
(trained weights + pure JAX), importing only your OWN model modules, never the
simulator or its wrapper.

As the **orchestrator**, your unique job is the cross-skill read for a reduced
field surrogate — *is the basis or the regressor the bottleneck?*

- Compare the DR **reconstruction floor** (`dr_doctor_report.json` → `recon_floor`)
  against the regression **test nRMSE** (`doctor_report.json`).
- If test nRMSE ≈ the reconstruction floor → the **basis** caps you: raise PCA
  rank/variance or escalate DR (VAE), per the DR doctor.
- If test nRMSE ≫ the floor → the **regressor** is the gap: grow data or escalate
  the model (MLP / neural-operator), per the regression/NO doctor.

Full failure-mode table: `$SKILLS_DIR/surrogate-shared/diagnostics/FAILURE_MODES.md`.

### 7. Deploy

The final surrogate:

```python
# Scalar output:
Y_pred = regression_model.predict(X_new)

# Curve/field output:
Z_pred = regression_model.predict(X_new)    # predict PCA coefficients
Y_pred = decode_pca(pca, Z_pred)            # reconstruct full output
```

Must be:
- **JAX-differentiable** — gradients flow through the full chain
- **Near real-time** — if using dimensionality reduction and decode is slow, use neural eigenfunctions (`jifty`) which you can fit with the `regression` skill.
- **Simulator-free** — no simulator calls at inference

## Commands

| Command | What it does | Cost |
|---------|-------------|------|
| `verify` | Test simulator wrapper on 3 Sobol points | 3 simulations (reusable) |
| `grow` | Collect more training data + val/test | Costs simulations |
| `grow-until` | Autonomous loop: grow until max budget exhausted | Costs simulations |
| `reset` | Clear all data and state | Free |

Model training/evaluation is handled separately by the `regression` skill.

The agent drives the loop:
```bash
python run.py --problem problem_def verify      # iterate on wrapper
python run.py --problem problem_def grow         # first data batch
# → reduce outputs (DR skill) → fit model (regression skill)
python run.py --problem problem_def grow         # add more data if needed
python run.py --problem problem_def grow-until   # autonomous data growth
```

## Files

| File | What | Edit? |
|------|------|-------|
| `simulator_wrapper.py` | Wraps the simulator | Yes |
| `problem_def.py` | Defines inputs, outputs, bounds | Yes |
| `run.py` | Data collection commands | No |

The regression model lives in a separate directory managed by the
`regression` skill. The PCA reduction lives in a directory managed
by the `dimensionality-reduction` skill.

## Requirements

Required: `numpy`, `scipy>=1.7.0` (for Sobol/LHS sampling).
JAX path: `jax`, `jaxlib`.
GP regression: see the `regression` skill.
Optional references only: `equinox`, `gpjax`, `jifty`, `deepxde`, `neuraloperator`.

## Rules

- Use JAX (not PyTorch). The `jax-fast-code` skill is available as a resource whenever
  you write JAX yourself — bridging a gap the leaf skills don't cover, a custom model or
  kernel, or a training loop that's too slow. Read `$SKILLS_DIR/jax-fast-code/SKILL.md` for the
  performance contract (jit placement, vmap, dtype/layout, profiling) rather than
  hand-tuning by guess.
- **Separate PCA + GP per physical field** for multi-field outputs.
- **Near real-time evaluation.** Use neural eigenfunctions if decode is slow.
- Simulations are expensive — use the `regression` skill (free) to iterate on the model, `grow` only when more data is needed.
- Data collection is enforced by `run.py` — do not override sampling or splitting.
- **Inputs**: `scalar_continuous` (sampled from bounds) and `field` (step 1b: a generator, an
  input sampler, or a dataset). Discrete inputs need externally prepared data.
- **`max_simulations` is a hard limit** counted over every split. If the case states a limit
  on solver calls, set it; do not track it by hand.
