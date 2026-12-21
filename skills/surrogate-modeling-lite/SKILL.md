---
schema_version: 1
kind: skill
id: surrogate-modeling-lite
name: surrogate-modeling-lite
description: Build a fast, JAX-differentiable surrogate of an expensive simulator or dataset by sequencing the leaf skills by hand and reading their doctor reports. Use this FIRST as the entrypoint whenever the task is 'build a surrogate/emulator/reduced model' — it decides the method and routes to the regression, dimensionality-reduction, multi-fidelity, and neural-operator skills.
summary: Orchestrate the leaf surrogate skills in prose — pick the method, collect data, sequence the skills, read the doctors.
role: orchestrator
---

# Surrogate Modeling (lite)

> **Paths.** `$SKILLS_DIR` is the directory these skills are installed in —
> `~/.claude/skills` when installed, or `<project>/skills` when working in the repo.
> Claude Code reports this skill's own location as "Base directory for this skill";
> `$SKILLS_DIR` is its parent. Set it once (e.g. `SKILLS_DIR=~/.claude/skills`) before
> running the commands below. This family installs as siblings under that directory,
> including the shared `surrogate-shared/` library the diagnostics live in.

You are the orchestrator, **in prose**. This skill sequences the leaf method skills —
`regression`, `dimensionality-reduction`, `neural-operator` — into a working surrogate,
using the shared diagnostics to decide what to do next. You plan, sequence, and check the
handoffs yourself by reading the doctors and reasoning about them.

> **Referent note.** Other skills point at "the `surrogate-modeling` skill" or "the
> standard `surrogate-modeling` (PCA + GP) flow" (e.g. `neural-operator` says "try
> surrogate-modeling first"; `dimensionality-reduction` cites its `pca_reduction.md`;
> `surrogate-shared/diagnostics` cites "surrogate-modeling SKILL.md step 6d"). In this
> configuration THIS skill is that referent — it carries the same step numbering (6b/6c/6d)
> and the same `references/methods/`. Follow those cross-references here.

## Steps

### 0a. You own the plan
Hold the plan yourself (in your head, or a short `notes/` scratch): decide the method
(scalar inputs: scalar output → GP; field/curve output → DR + GP, then a neural operator if it
plateaus, step 6c. Field inputs: step 1b), collect enough
data, and after each leaf skill runs, **read its doctor report and validate the handoff
before continuing** (step 6d). Judge feasibility and when to stop from the simulator cost
and the DR/regression doctors.

- **Integrity is universal.** The deploy smoke test (step 6b), the autodiff check, and the
  evaluator's passthrough probe run on EVERY build — a surrogate that wraps the simulator
  fails regardless of how good the numbers look.
- **On failure, re-plan by hand.** If a build fails its gate, read the doctors (step 6d),
  change the method or grow data, and try again — you are the retry loop.
- **Checkpoint-first.** Never end your turn with the deliverable existing only inside a
  background process. Before starting any long-running training, make sure a gradeable
  `model.py` + weights already exist on disk — even a cheap baseline. Treat every turn
  as if it may be your last, because the harness grades whatever is on disk when your
  session ends. If you must run long training, either wait for it in-session or
  checkpoint a usable model first. (There is no "later": when the session ends —
  voluntarily or at the limit — everything it spawned ends with it.)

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
cp $SKILLS_DIR/surrogate-modeling-lite/scripts/*.py surrogate/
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
`grow` is cumulative (training data is never discarded) and records every draw in
`surrogate_data/run_state.json`. Simulations are expensive — grow only when the doctors
(step 6d) say more data is the bottleneck. To cap the autonomous loop at a chosen training
size instead of the default, pass a config:
```bash
echo '{"max_train_samples": <N>}' > collect_config.json
python run.py --problem problem_def grow-until --config collect_config.json
```
Data collection is managed by `run.py`:
- Separate sequences for train/val/test: Sobol (nested) for d ≤ 40, LHS for d > 40
- Training data is cumulative (never discarded)
- Approximate 70/20/10 split (train/val/test), subject to minimum set sizes
- Evaluation and confidence intervals handled by the `regression` skill

### 5. Reduce outputs (if needed)
If outputs are curves, fields, or multi-field data, you **MUST** use the project's
`dimensionality-reduction` skill. Do NOT roll your own PCA (no `sklearn.decomposition.PCA`,
no hand-written SVD). The DR skill writes a manifest the regression skill consumes via
`from_surrogate`. Read `$SKILLS_DIR/dimensionality-reduction/SKILL.md` and
`$SKILLS_DIR/surrogate-modeling-lite/references/methods/pca_reduction.md`. Standard invocation
from your case workspace:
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
This produces `dr/run/` with `dr_manifest.json`, a `decode.py` companion, and per-split
`data_*/Y_<field_name>.npy` holding the PCA scores Z. The scores Z become the regression
targets instead of the raw outputs.

**Reconstruction-floor check — do this before you fit.** A reduced surrogate decodes
through the PCA basis, so its
prediction error can NEVER beat the basis's reconstruction error. After the PCA run, read
the DR doctor (`dr/run/dr_doctor_report.json` → `recon_floor`): if the held-out
reconstruction nRMSE already exceeds the case threshold, **no regressor on this basis can
pass** — raise `--variance`/rank, escalate to a VAE, or switch to a grid neural-operator
(step 6c) *before* wasting the fit. (This is a mathematical lower bound, so acting on it
never discards a basis that could have passed. Multi-field: check each field's basis.)

- **Per physical field**: run PCA separately on each field (do not combine fields).
- **Time-dependent fields (CRITICAL):** flatten the full time history per run into one
  vector before PCA (see `references/methods/pca_reduction.md`). Time is NOT a regression
  input — dynamics are captured in the basis vectors. Do NOT treat each timestep as a
  separate sample.

### 6. Fit the regression

> **Checkpoint-first reminder:** before launching any training you might not watch
> finish, a gradeable `model.py` + weights must already exist on disk (even a cheap
> baseline). A background training job dies with your session; it cannot rescue the run.

You **MUST** use the project's `regression` skill (no hand-rolled GP/MLP/RBF). It provides
the JAX-differentiable GP-with-ARD, fitting, prediction, and the saving conventions the
harness expects. Read `$SKILLS_DIR/regression/SKILL.md`. Standard invocation, consuming the DR
run via `from_surrogate`:
```bash
mkdir -p regression
cp -r $SKILLS_DIR/regression/scripts/* regression/
cd regression
# Edit data_def.py so `data = {"from_surrogate": "../dr/run", "output": "<field_name>"}`
# (scalar output with no DR step → point at "../surrogate/surrogate_data" + "output": "<field>")
python run.py reset --data data_def
python run.py train --data data_def
python run.py predict --data data_def
cd ..
```
- **Always use GP with ARD when d ≤ 20** (the regression skill's default).
- For multi-field data, build a separate GP per field.
- If outputs were reduced via PCA, your final predictions for the harness MUST be in the
  **original output space** (decoded back from Z), not PCA-score space.

### 6b. Export the evaluator entrypoint (`model.py`)
The harness's evaluator does NOT consume saved predictions. It imports your model directly.
You MUST write `{workspace}/workspace/model.py` exporting exactly:
```python
def load_model() -> M:        # NO arguments. Returns any JAX pytree.
def predict(model, X) -> Y:   # Pure JAX, differentiable w.r.t. X. Y in ORIGINAL output space.
```
The evaluator chdir's into `{workspace}/workspace/` before calling `load_model`, so use
`Path(__file__).parent` for robust paths. Also save `X_test.npy` and `Y_test.npy` alongside
`model.py`.

**Do NOT hand-author `model.py` — copy the canonical companion** from the regression skill
(`$SKILLS_DIR/regression/scripts/workspace_model.py`; it handles the sys.path / circular-import /
decode-shadow / per-field collision traps). One setting, `FIELDS`, selects the mode:
- **Scalar** (no DR) → `FIELDS = []`; `predict` returns the regression output.
- **Single reduced field/curve** → `FIELDS = ["<name>"]`; `predict` returns
  `decode(GP.predict(X))` — the decoded original field, differentiable end to end.
- **Multi-field** → `FIELDS = ["f1","f2",…]` in the evaluator's `Y_test` axis-1 order; it
  stacks per-field `decode(GP.predict(X))`, each at `regression_<f>/` + `dr_<f>/run/`.

See `evaluation/README.md` → "Model Contract" for the full contract.

**Before declaring the build done, smoke-test the deliverable.** `model.py` runs in a deploy
environment you don't control, and the failures that bite are at *load* time (a saved `pca/`
dir shadowing `pca.py`; two `decode.py` colliding in `sys.modules`). Run:
```bash
python $SKILLS_DIR/surrogate-shared/diagnostics/deploy_smoke_test.py \
    --model {workspace}/workspace/model.py \
    --x {workspace}/workspace/X_test.npy --check-grad   # exit 2 = will not load/run
```
A hard failure here (import error, raising `load_model`/`predict`, non-finite or wrong-shaped
output) means the harness would fail the same way — fix it before evaluating.

### 6c. `neural-operator`: for field inputs, or when PCA + GP plateaus on a grid-field output

**Field input, field output: this is the method, straight after collection (step 1b).**
The conditions below are for *scalar-input* problems only.

If the output is a **spatial field on a regular grid** (1D/2D/3D, often with a time axis)
and the regression test nRMSE has plateaued **above the case threshold** despite calling
`grow` 2+ times, switch to the `neural-operator` skill — it fits an FNO directly from grid
fields, skipping PCA. Use it when **all** hold:
- Output is a 1D/2D/3D field on a regular grid.
- You have ≥ ~500 training trajectories (FNO needs data).
- PCA + GP cannot reach the threshold even after growing.

Do **not** use it when: output is scalar/low-dim (GP is better); training set is small
(< ~200; PCA + GP wins on data efficiency); or inputs/outputs are on an unstructured mesh.

> **Checkpoint-first reminder:** before launching any training you might not watch
> finish, a gradeable `model.py` + weights must already exist on disk (even a cheap
> baseline). A background training job dies with your session; it cannot rescue the run.

It **replaces** step 6 (do not stack it on regression); steps 1–4 and 7 are unchanged. Read
`$SKILLS_DIR/neural-operator/SKILL.md`.

### 6d. Read the doctors — and interpret cross-skill signals
Each sub-skill runs a **metric doctor** (shared core in `$SKILLS_DIR/surrogate-shared/diagnostics`):
`regression`'s `evaluate` and `neural-operator` diagnose the predictor
(`doctor_report.json`); `dimensionality-reduction`'s `pca` diagnoses the basis
(`dr_doctor_report.json`). Read them before iterating — they emit `symptom → fix →
next-action`, advisory by default, with one hard gate (`passthrough`, nRMSE ≈ 0 ⇒ you
wrapped the simulator; do not submit).

The harness also runs an **active passthrough probe** that does NOT depend on a low nRMSE:
it AST-scans your `model.py` for simulator imports/calls/shims, and (when the case sets
`simulator_seconds_per_call:`) times `predict()` against the simulator's wall-time.
Importing or calling the simulator from `model.py` is a hard fail even if the numbers look
perfect — keep `model.py` self-contained (trained weights + pure JAX), importing only your
OWN model modules, never the simulator or its wrapper.

**Your unique job as the (prose) orchestrator** is the cross-skill read for a reduced-field
surrogate — *is the basis or the regressor the bottleneck?*
- Compare the DR **reconstruction floor** (`dr_doctor_report.json` → `recon_floor`) against
  the regression **test nRMSE** (`doctor_report.json`).
- If test nRMSE ≈ the reconstruction floor → the **basis** caps you: raise PCA rank/variance
  or escalate DR (VAE), per the DR doctor.
- If test nRMSE ≫ the floor → the **regressor** is the gap: grow data or escalate the model
  (MLP / neural-operator), per the regression/NO doctor.

Full failure-mode table: `$SKILLS_DIR/surrogate-shared/diagnostics/FAILURE_MODES.md`.

### 7. Deploy
The final surrogate must be:
- **JAX-differentiable** — gradients flow through the full chain (decode included).
- **Near real-time** — if decode is slow, use neural eigenfunctions (`jifty`) fit with the
  `regression` skill.
- **Simulator-free** — no simulator calls at inference.

## Commands
| Command | What it does | Cost |
|---------|-------------|------|
| `verify` | Test simulator wrapper on 3 Sobol points | 3 simulations (reusable) |
| `grow` | Collect more training data + val/test | Costs simulations |
| `grow-until` | Autonomous loop: grow until a data cap (or the 10000 default) | Costs simulations |
| `reset` | Clear all data and state | Free |

Model training/evaluation is handled separately by the `regression` skill.

## Files
| File | What | Edit? |
|------|------|-------|
| `simulator_wrapper.py` | Wraps the simulator | Yes |
| `problem_def.py` | Defines inputs, outputs, bounds | Yes |
| `run.py` | Data collection commands | No |

The regression model and the PCA reduction each live in their own directory, managed by the
`regression` and `dimensionality-reduction` skills respectively.

## Requirements
Required: `numpy`, `scipy>=1.7.0` (Sobol/LHS). JAX path: `jax`, `jaxlib`. GP regression: see
the `regression` skill. Optional references only: `equinox`, `gpjax`, `jifty`.

## Rules
- Use JAX (not PyTorch). The `jax-fast-code` skill is available as a resource whenever
  you write JAX yourself — bridging a gap the leaf skills don't cover, a custom model or
  kernel, or a training loop that's too slow. Read `$SKILLS_DIR/jax-fast-code/SKILL.md` for the
  performance contract (jit placement, vmap, dtype/layout, profiling) rather than
  hand-tuning by guess.
- **Separate PCA + GP per physical field** for multi-field outputs.
- **Near real-time evaluation.** Use neural eigenfunctions if decode is slow.
- Simulations are expensive — use the `regression` skill (free) to iterate; `grow` only when
  the doctors say data is the bottleneck.
- Data collection is enforced by `run.py` — do not override sampling or splitting.
- **Inputs**: `scalar_continuous` (sampled from bounds) and `field` (step 1b: a generator, an
  input sampler, or a dataset). Discrete inputs need externally prepared data.
- **`max_simulations` is a hard limit** counted over every split. If the case states a limit
  on solver calls, set it; do not track it by hand.
