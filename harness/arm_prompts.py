"""Arm (tier) definitions for the surrogate-agent tiering study.

The study (see notes/110-statistical-analysis-plan.md)
contrasts three treatment arms that differ ONLY in how much of the
skill/orchestration stack the agent has:

  bare   (B) — no method skills at all; build everything from scratch.
  skills (C) — the leaf skills (regression, dimensionality-reduction,
               neural-operator, ...) PLUS a PROSE orchestrator
               (surrogate-modeling-lite): same method routing, but the agent
               sequences the leaves by hand. NO harness — no surrogate-dag, no
               preflight planner, no spend ledger, no automated veto.
  full   (F) — everything, including the full surrogate-modeling orchestrator
               with step-0a self-routing and the DAG/preflight/spend/veto harness.

The skills→full contrast is therefore the HARNESS specifically (DAG + preflight +
spend + veto), not the presence of orchestration guidance: skills orchestrates in
prose (surrogate-modeling-lite), full orchestrates via the harness (surrogate-modeling
+ surrogate-dag). This is the "pure skills" vs "harness-based" distinction.

CAPABILITY BY CONSTRUCTION. The arm is enforced by what is PRESENT in the iar capsule,
not by "do not use X" prompt text (which is noisy and unenforceable). `arm_registered_skills`
lists the skills INSTALLED into the capsule per arm; the prompt fragment is POSITIVE-only
(it points at what IS available). So a bare agent has no surrogate skills installed at all,
and a skills-arm agent has no harness to escalate to.

DELIVERY = INSTALLATION (2026-07-20). Skills are registered into the capsule's
CLAUDE_CONFIG_DIR/skills — exactly how a user installs them — so Claude surfaces each
description in its always-on inventory and invokes the skill BY NAME. The whole `skills/`
tree is excluded from the workspace snapshot for every arm, so registration is the only
delivery path and there is no second copy to read around the boundary. This also makes the
study match the reader's experience: they will install these skills, not file them.

WHAT IS ALWAYS PRESENT: the harness + gate — `tools/` and `evaluation/`. The gate must be
identical across arms and is fully self-contained under `evaluation/` (the passthrough
integrity probe lives at `evaluation/passthrough_probe.py`, not under skills/), so no method
skill is needed for it. `cluster-slurm` is registered in EVERY arm because it is compute
ACCESS, not a modeling skill: PDE cases are unsolvable on the local CPU box and need the
cluster, and the study measures modeling capability, not whether a tier can reach HPC
(decided with Max 2026-07-15). Everything else — the surrogate methods, the orchestrators,
jax-fast-code — is the treatment and is registered per arm.

Two library skills back the family and are registered, never invoked directly:
`surrogate-shared` (the diagnostics: metric doctor, deploy smoke test, failure modes) goes
to skills+full; `surrogate-dag` (the DAG/spend/veto machinery) goes to full ONLY — that
split is what keeps skills->full a pure harness contrast now that registration copies whole
skill directories.

One branch, subsets per arm: a single branch holds ALL skills; each arm installs only its
own subset. No need to maintain parallel B/C/F branches.
"""

from pathlib import Path
from typing import Dict, List

ARMS = ("bare", "skills", "full")

ARM_LABELS: Dict[str, str] = {
    "bare": "B — bare (no skills)",
    "skills": "C — skills, no orchestration",
    "full": "F — full orchestration (auto-route)",
}

# ─────────────────────────────────────────────────────────────────────────────
# DELIVERY: skills are REGISTERED, not filed (decided with Max 2026-07-20).
#
# Previously each arm got its skills as plain files in the capsule workspace, and the
# prompt told the agent to go read SKILL.md. That is NOT how a user receives these
# skills: they install them into ~/.claude/skills, where Claude Code surfaces each
# description in an always-on inventory and invokes the skill by name. Filing them
# measured a weaker, non-representative delivery — and it showed: jax-fast-code was
# opened in 3 of 144 runs because nothing advertised it.
#
# So the capsule now EXCLUDES the whole skills/ tree from the workspace snapshot, and
# each arm instead REGISTERS its skills (iar --skill NAME -> capsule
# CLAUDE_CONFIG_DIR/skills/NAME). Capability-by-construction is unchanged: an arm can
# only use what was registered for it.
# ─────────────────────────────────────────────────────────────────────────────

# INFRASTRUCTURE — compute ACCESS, shared by ALL arms including bare. The study measures
# surrogate-MODELING capability, so no arm is handicapped on reaching HPC: a PDE case is
# unsolvable on the local CPU box and needs cluster-slurm to dispatch data-gen/training.
# Decided with Max 2026-07-15 (Option 1). NOTE: jax-fast-code is deliberately NOT infra —
# it changes how well the agent writes the surrogate, so it stays part of the treatment.
INFRA_SKILLS = ["cluster-slurm"]

# LEAF method skills + the shared diagnostics library they all read. Present in skills
# and full, absent from bare.
LEAF_SKILLS = ["regression", "dimensionality-reduction", "neural-operator",
               "multi-fidelity", "jax-fast-code",
               "cluster-parallel"]
DIAGNOSTICS_LIB = ["surrogate-shared"]

# The HARNESS that distinguishes full (F) from skills (C): the full orchestrator plus the
# DAG/spend/veto library. skills gets the PROSE orchestrator instead, so skills->full
# isolates the harness rather than orchestration guidance in general.
FULL_ORCHESTRATOR = ["surrogate-modeling", "surrogate-dag"]
PROSE_ORCHESTRATOR = ["surrogate-modeling-lite"]


def arm_registered_skills(arm: str) -> List[str]:
    """Skill NAMES to register into the capsule for `arm` (iar `--skill`).

    This is the capability boundary now: an arm can only use what is registered.
    bare gets compute access only; skills gets the leaves + diagnostics + the prose
    orchestrator; full swaps the prose orchestrator for the real one + its DAG library.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    if arm == "bare":
        return list(INFRA_SKILLS)
    common = LEAF_SKILLS + DIAGNOSTICS_LIB + INFRA_SKILLS
    if arm == "skills":
        return common + PROSE_ORCHESTRATOR
    return common + FULL_ORCHESTRATOR

_REPO = Path(__file__).resolve().parent.parent


def arm_capsule_excludes(arm: str, project_root=None) -> List[str]:
    """Repo-relative dirs to exclude from the iar capsule snapshot for `arm`.

    The WHOLE skills/ tree is excluded for every arm: skills now reach the agent by
    REGISTRATION (see arm_registered_skills), the way a user installs them, not as
    workspace files. Keeping a second workspace copy would let an agent read a skill its
    arm never registered, and would stop us from measuring the real delivery mechanism.

    tools/ and evaluation/ (harness + self-contained gate) are never excluded — the gate
    must be identical across arms.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return ["skills"]


def arm_instructions(arm: str, project_root, cluster_aux_line: str = "") -> str:
    """Return the POSITIVE method-policy line for `arm`, injected by the harness.

    Positive-only: it names what the agent HAS, never what it must avoid (absence is
    enforced by which skills were REGISTERED for the arm). Skills are installed in the
    capsule, so they are referenced BY NAME — Claude lists each one's description and
    invokes it directly; the prompt must not send the agent hunting for files.
    `cluster_aux_line` is appended for arms that get cluster-slurm.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

    if arm == "bare":
        return (
            "METHOD — no surrogate-modeling skills are installed for this run. Build the "
            "surrogate from scratch: write your own data collection, model, and the "
            "required deliverables using standard libraries (numpy, jax, optax, scipy)."
            f"{cluster_aux_line}"
        )

    if arm == "skills":
        return (
            "METHOD — the surrogate-modeling skills are installed and available to invoke "
            "by name. Start with the `surrogate-modeling-lite` skill as your entrypoint: it "
            "is the PROSE orchestrator — it decides the method, then routes to the leaf "
            "skills (`regression`, `dimensionality-reduction`, `multi-fidelity`, "
            "`neural-operator`) and tells you how to sequence them and read their doctor "
            "reports. You orchestrate the steps yourself."
            f"{cluster_aux_line}"
        )

    # arm == "full"
    return (
        "METHOD — the surrogate-modeling skills are installed and available to invoke by "
        "name. Start with the `surrogate-modeling` skill as your entrypoint and follow it "
        "from step 0a (self-routing): it routes cheap-local scalar cases to the fast path "
        "and escalates harder / field / budgeted cases to the full orchestration "
        "(preflight planning, a DAG with typed edges, spend accounting, and the "
        "lower-bound veto)."
        f"{cluster_aux_line}"
    )
