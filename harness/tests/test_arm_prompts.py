#!/usr/bin/env python3
"""Tests for the tiering-study arm definitions: positive-only prompts + the
capability-by-construction capsule exclude manifest.

Standalone:  ./venv/bin/python harness/tests/test_arm_prompts.py
Also pytest-discoverable.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from harness.arm_prompts import (
    ARMS, arm_capsule_excludes, arm_instructions, arm_registered_skills,
)

ROOT = "/repo"
CLUSTER = "\nAuxiliary skill (always available): cluster-slurm. ..."


def test_three_arms_defined():
    assert ARMS == ("bare", "skills", "full")


def test_prompts_are_distinct_and_positive():
    texts = {a: arm_instructions(a, ROOT, CLUSTER) for a in ARMS}
    assert len(set(texts.values())) == 3
    # Positive-only: no "do not"/"don't" admonitions in any arm prompt.
    for a, t in texts.items():
        low = t.lower()
        assert "do not" not in low and "don't" not in low, f"{a} prompt is not positive-only"


def test_bare_prompt_says_from_scratch_and_keeps_cluster():
    # Option 1 (2026-07-15): cluster-slurm is shared infrastructure, so bare builds
    # surrogates from scratch (no method skills) BUT keeps compute access.
    t = arm_instructions("bare", ROOT, CLUSTER)
    assert "from scratch" in t
    assert "/repo/skills" not in t  # bare still isn't pointed at any method skill
    assert CLUSTER in t             # ...but cluster-slurm IS available to it


def test_skills_prompt_points_at_lite_orchestrator_and_keeps_cluster():
    # skills are REGISTERED now, so the prompt names the skill; it must NOT send the
    # agent hunting for a file path.
    t = arm_instructions("skills", ROOT, CLUSTER)
    assert "surrogate-modeling-lite" in t
    assert "surrogate-modeling`" not in t          # not the full (harness) orchestrator
    assert "SKILL.md" not in t and "/repo/skills" not in t   # no path-hunting
    assert "regression" in t
    assert CLUSTER in t


def test_full_prompt_points_at_surrogate_modeling_and_keeps_cluster():
    t = arm_instructions("full", ROOT, CLUSTER)
    assert "`surrogate-modeling`" in t
    assert "surrogate-modeling-lite" not in t
    assert "step 0a" in t
    assert "SKILL.md" not in t and "/repo/skills" not in t   # no path-hunting
    assert CLUSTER in t


def test_excludes_all_arms_drop_the_workspace_skills_tree():
    # Skills reach the agent by registration, never as workspace files, so no arm keeps
    # a second copy it could read around its own capability boundary.
    for arm in ARMS:
        assert arm_capsule_excludes(arm) == ["skills"], arm


def test_registered_skills_bare_gets_only_infra():
    # bare keeps compute ACCESS (cluster-slurm) but no surrogate-method skills.
    reg = arm_registered_skills("bare")
    assert reg == ["cluster-slurm"]
    for absent in ("regression", "surrogate-modeling", "surrogate-modeling-lite",
                   "surrogate-dag", "surrogate-shared", "jax-fast-code"):
        assert absent not in reg


def test_registered_skills_skills_arm_gets_leaves_and_prose_orchestrator():
    reg = arm_registered_skills("skills")
    for present in ("regression", "dimensionality-reduction", "neural-operator",
                    "multi-fidelity", "surrogate-shared", "surrogate-modeling-lite",
                    "cluster-slurm"):
        assert present in reg, present
    # the HARNESS is what skills must not have
    assert "surrogate-modeling" not in reg
    assert "surrogate-dag" not in reg


def test_registered_skills_full_arm_gets_the_harness_not_the_prose_variant():
    reg = arm_registered_skills("full")
    assert "surrogate-modeling" in reg
    assert "surrogate-dag" in reg                  # the DAG/spend/veto library
    assert "surrogate-modeling-lite" not in reg    # exactly one orchestrator
    # leaves + diagnostics are shared with the skills arm
    for present in ("regression", "surrogate-shared", "cluster-slurm"):
        assert present in reg


def test_skills_and_full_differ_ONLY_by_the_harness():
    s, f = set(arm_registered_skills("skills")), set(arm_registered_skills("full"))
    assert f - s == {"surrogate-modeling", "surrogate-dag"}
    assert s - f == {"surrogate-modeling-lite"}


def test_every_registered_skill_exists_and_is_resolvable():
    # iar resolve_skills requires <root>/<name>/SKILL.md — a missing one is a hard error
    # at launch, so catch it here instead.
    root = Path(__file__).resolve().parents[2] / "skills"
    for arm in ARMS:
        for name in arm_registered_skills(arm):
            assert (root / name / "SKILL.md").is_file(), f"{arm}: {name}"


def test_unknown_arm_raises_both_functions():
    for fn in (lambda: arm_instructions("turbo", ROOT), lambda: arm_capsule_excludes("turbo")):
        try:
            fn()
        except ValueError as e:
            assert "turbo" in str(e)
        else:
            raise AssertionError("expected ValueError for an unknown arm")


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _main()
