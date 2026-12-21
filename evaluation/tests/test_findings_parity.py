#!/usr/bin/env python3
"""Drift guard: the gate's finding kernel (evaluation/findings.py) must stay
identical to the skill doctors' copy (skills/surrogate-shared/diagnostics/metric_doctor.py).

They are deliberately duplicated so the gate is self-contained under evaluation/
(no import from skills/) while the doctors stay portable skill-side. This test is
the tripwire that keeps the shared output contract (schema_version "1") from
silently diverging — same idiom the repo uses for DEFAULT_THRESHOLDS vs
thresholds.yaml.

Standalone:  ./venv/bin/python evaluation/tests/test_findings_parity.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "skills" / "surrogate-shared" / "diagnostics"))

from evaluation import findings as gate
import metric_doctor as doctor  # skills/surrogate-shared/diagnostics/metric_doctor.py


def test_schema_version_matches():
    assert gate.SCHEMA_VERSION == doctor.SCHEMA_VERSION


def test_severity_rank_matches():
    assert gate._SEVERITY_RANK == doctor._SEVERITY_RANK


def test_make_finding_identical():
    args = ("r1", "critical", "msg", "fix")
    kw = dict(confidence=0.85, needs_measurement=True, next_action="do x", hard_gate=True)
    assert gate.make_finding(*args, **kw) == doctor.make_finding(*args, **kw)


def test_build_report_identical_envelope():
    f = [gate.make_finding("a", "low", "m", "f"),
         gate.make_finding("b", "critical", "m", "f", hard_gate=True)]
    # rebuild findings from each so ordering/keys are apples-to-apples
    gf = [gate.make_finding(x["rule_id"], x["severity"], x["message"], x["suggested_fix"],
                            hard_gate=x["hard_gate"]) for x in f]
    df = [doctor.make_finding(x["rule_id"], x["severity"], x["message"], x["suggested_fix"],
                              hard_gate=x["hard_gate"]) for x in f]
    assert gate.build_report(gf) == doctor.build_report(df)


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
