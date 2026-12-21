---
schema_version: 1
kind: skill
id: surrogate-shared
name: surrogate-shared
description: Support library for the surrogate-modeling family — the metric doctor (symptom/fix/next-action reports for any fit), the reconstruction-floor logic, the deploy smoke test, and the shared failure-mode table. NOT invoked directly; the regression, dimensionality-reduction, neural-operator, multi-fidelity, and surrogate-modeling skills read it. Install it alongside them.
summary: Shared diagnostics library (metric doctor, deploy smoke test, failure modes). A dependency, not a task skill.
role: library
---

# surrogate-shared — diagnostics library

This is **not a task skill**; do not invoke it to do work. It is the shared diagnostic
layer the surrogate-modeling family depends on. If a skill told you to read a doctor
report or run the deploy smoke test, the code lives here.

| path | what it is |
|---|---|
| `diagnostics/metric_doctor.py` | the shared doctor core — turns metrics into `symptom → fix → next-action` findings |
| `diagnostics/deploy_smoke_test.py` | loads a `model.py` exactly as the evaluator will, from a scratch CWD |
| `diagnostics/thresholds.yaml` | the doctor's calibrated thresholds |
| `diagnostics/FAILURE_MODES.md` | the full failure-mode table |

Consumers: `regression`, `dimensionality-reduction`, `neural-operator`, `multi-fidelity`,
`surrogate-modeling`, `surrogate-modeling-lite`.
