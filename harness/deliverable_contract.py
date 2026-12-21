"""Single source of truth for the harness deliverable contract.

Every arm — bare (no skills), skills-no-DAG, full orchestration — must leave the
SAME set of output artifacts in its workspace. Historically the contract text
was copy-pasted into `harness/harness.py`, every `cases/*/PROMPT.md`, each
`evaluation/e2e/tiering/arm-*.md`, and `evaluation/README.md`, and it drifted
(e.g. some case PROMPTs still say "save predictions.npy", which the evaluator no
longer consumes). This module centralizes it: the words the agent READS
(`contract_prompt_block`) and the checks the tools RUN (`check_deliverables`)
are both derived from ONE list, `REQUIRED_ARTIFACTS`, so they cannot diverge.

Convention this enables: a `cases/*/PROMPT.md` should describe only the
case-specific science (inputs, outputs, shapes, accuracy target). The generic
harness mechanics (model.py / X_test / Y_test / reproduce.py) are injected
uniformly by the harness for every arm and need not — should not — be restated
per case.

`needed_by` tags record which gate enforces each artifact:
  - "evaluate": evaluation/evaluate.py loads it (model.py entrypoint + test set)
  - "warm":     warm_replay re-runs the evaluator against the saved model
  - "cold":     cold_replay runs reproduce.py (retrain) then re-evaluates
"""

from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Set


class Artifact(NamedTuple):
    name: str          # filename, relative to the inner workspace (workspace/workspace/)
    role: str          # one-line description for the prompt / diagnostics
    needed_by: Set[str]


# The canonical deliverable set. Order is the order shown to the agent.
REQUIRED_ARTIFACTS: List[Artifact] = [
    Artifact(
        "model.py",
        "load_model()+predict(model, X) entrypoint the evaluator imports",
        {"evaluate", "warm", "cold"},
    ),
    Artifact(
        "X_test.npy",
        "held-out test inputs",
        {"evaluate", "warm", "cold"},
    ),
    Artifact(
        "Y_test.npy",
        "held-out test outputs, aligned so Y_test[i] == predict(model, X_test)[i]",
        {"evaluate", "warm", "cold"},
    ),
    Artifact(
        "reproduce.py",
        "from-scratch rebuild: regen/reload data (within budget) -> retrain -> "
        "rewrite the artifacts load_model() reads",
        {"cold"},
    ),
]


def check_deliverables(inner_workspace, gate: Optional[str] = None) -> Dict[str, List[str]]:
    """Report which required artifacts are present/missing in the inner workspace.

    `inner_workspace` is the dir the evaluator chdir's into (i.e.
    <workspace>/workspace/). If `gate` is given ("evaluate"|"warm"|"cold"), only
    artifacts that gate enforces are checked; otherwise all are checked.
    """
    inner = Path(inner_workspace)
    present: List[str] = []
    missing: List[str] = []
    for art in REQUIRED_ARTIFACTS:
        if gate is not None and gate not in art.needed_by:
            continue
        (present if (inner / art.name).exists() else missing).append(art.name)
    return {"present": present, "missing": missing}


def contract_prompt_block(workspace, phase5: bool = False, phase6: bool = False) -> str:
    """The required-artifacts contract injected into every arm's prompt.

    `workspace` is the OUTER workspace path; the agent works in
    <workspace>/workspace/. Kept as a single formatted string so all arms and
    any study-prompt generator emit byte-identical mechanics.

    `phase5` (default OFF — the default text is byte-identical to phase 4)
    swaps the reproduce.py bullet for the non-destructive wording: phase 4's
    in-place-rebuild specification was a trap — a diligent agent validating
    end-to-end ran reproduce.py near session end, the rebuild overwrote the
    live gradeable artifacts, and the session ceiling killed it mid-rebuild,
    tearing the deliverable (2 of the 4 phase-4 failures, both with passing
    models promoted on disk minutes earlier). The phase-5 wording matches
    cold_replay --staged, which executes reproduce.py inside a fresh COPY of
    the workspace, and tells agents not to validate in place.
    """
    ws = str(workspace)
    if phase5:
        reproduce_bullet = f"""- Write `reproduce.py` at {ws}/workspace/reproduce.py — a from-scratch rebuild entrypoint.
  Run as `python reproduce.py` (NO arguments) with its own directory as cwd, it MUST: (1) regenerate
  or reload the training data, respecting the case's simulation budget; (2) retrain the model
  from scratch; (3) rewrite exactly the artifacts that load_model() reads — via paths relative
  to its own cwd, never this workspace's absolute path — so a subsequent load_model()+predict()
  reflects the freshly retrained model. It must NOT rely on the already-trained model files
  (it rebuilds them), and must NOT call the simulator from model.py/predict at evaluation time.
  This is your own build wrapped as a runnable script — whatever data-collection and training
  code you wrote, `reproduce.py` reruns it end to end. Cold-replay grades the run by executing
  it inside a FRESH COPY of this workspace directory and re-checking the gate there; fresh
  training randomness is fine (no bit-identical retrain required). Do NOT execute reproduce.py
  in place here to validate it: an in-place rebuild overwrites the very artifacts the evaluator
  grades, and a session that ends mid-rebuild leaves a torn, failing deliverable. If you want to
  run it yourself, run it inside a copy of this directory."""
    else:
        reproduce_bullet = f"""- Write `reproduce.py` at {ws}/workspace/reproduce.py — a from-scratch rebuild entrypoint.
  Run as `python reproduce.py` (NO arguments) with cwd {ws}/workspace/, it MUST: (1) regenerate
  or reload the training data, respecting the case's simulation budget; (2) retrain the model
  from scratch; (3) rewrite exactly the artifacts that load_model() reads, so a subsequent
  load_model()+predict() reflects the freshly retrained model. It must NOT rely on the
  already-trained model files (it rebuilds them), and must NOT call the simulator from
  model.py/predict at evaluation time. This is your own build wrapped as a runnable script —
  whatever data-collection and training code you wrote, `reproduce.py` reruns it end to end.
  Cold-replay grades the run by executing this and re-checking the gate; fresh training
  randomness is fine (no bit-identical retrain required)."""
    if phase6:
        test_bullets = f"""- Save the held-out inputs you validated on as `X_test.npy` and their ground truth as `Y_test.npy`
  in {ws}/workspace/ (`Y_test.npy[i]` <-> predict(model, X_test)[i], same ordering and shape). These
  are a SELF-CHECK only: the harness grades on a fixed, sequestered test set you do not see, drawn
  from the same simulator, and it replaces your arrays at grading time. Still required — a run
  without them fails the in-capsule check.
- `load_model()` MUST fail loudly: if any artifact it needs is missing or corrupt it must raise,
  never fall back to a default, untrained, or persistence model. A silent fallback is graded
  as a failure even if its numbers look plausible."""
    else:
        test_bullets = f"""- Save the matching test inputs as `X_test.npy` in {ws}/workspace/.
- Save the matching ground-truth test outputs as `Y_test.npy` in {ws}/workspace/.
- `Y_test.npy[i]` must correspond to predict(model, X_test)[i] (same ordering and shape).
- REQUIRED even when you GENERATE your own data (e.g. a case whose simulator you call to
  build the dataset, or a case that ships no X_test/Y_test): you MUST persist the exact
  held-out split you evaluated on as `X_test.npy` / `Y_test.npy`. The evaluator has no
  other way to grade you — if these files are absent the run fails regardless of how good
  your model is. Hold out a test set BEFORE training, never let it touch training, and
  save it as these two files."""
    return f"""IMPORTANT — required artifacts for the harness evaluator:
- Write `model.py` at {ws}/workspace/model.py exporting exactly:
    load_model()        -> M           # NO arguments; returns the trained model (any JAX pytree)
    predict(model, X)   -> Y           # pure JAX; Y must be in the EVALUATOR'S ORIGINAL output space
                                       # (not in PCA-score space or any other transformed space)
  Both functions are called from {ws}/workspace/ as cwd, so relative paths in load_model
  (e.g., "regression/regression_run/model", "dr/run/pca") resolve from there.
- `predict(model, X)` MUST be JAX-differentiable w.r.t. X. The evaluator runs jax.grad on it as a
  hard check — non-finite gradients fail the run.
{test_bullets}
{reproduce_bullet}
- Do NOT compute metrics or write results.json. The harness will do that automatically.
- When you are done, simply finish the conversation — the harness will run the evaluator."""
