"""Shared finding-schema kernel for the evaluation gate.

The finding/report envelope (schema_version "1") is the common output contract
for integrity checks. It lives HERE, in the gate layer, which is present in every
arm's capsule — so the passthrough gate (evaluation/passthrough_probe.py) is
fully self-contained under evaluation/ and never imports from skills/. This is
what lets the bare arm exclude ALL of skills/ without weakening the hard gate.

The skill-side doctors (skills/surrogate-shared/diagnostics/metric_doctor.py) keep their
own copy of this small, stable kernel for skill-side portability; the two are
kept identical and evaluation/tests/test_findings_parity.py asserts they never
drift (the same "embedded mirror + parity test" idiom this repo uses for
DEFAULT_THRESHOLDS vs thresholds.yaml).
"""

SCHEMA_VERSION = "1"

# Severity ordering for sorting / "highest_severity".
_SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


def make_finding(rule_id, severity, message, suggested_fix,
                 *, confidence=0.9, needs_measurement=False,
                 next_action=None, hard_gate=False):
    return {
        "rule_id": rule_id,
        "severity": severity,
        "confidence": round(float(confidence), 3),
        "message": message,
        "suggested_fix": suggested_fix,
        "needs_measurement": bool(needs_measurement),
        "next_action": next_action,
        "hard_gate": bool(hard_gate),
    }


def build_report(findings, positives=None, *, passing=None, metrics_seen=None):
    """Assemble the shared finding-report envelope from a list of findings.

    Sorts findings by severity, detects the hard gate, and builds the summary +
    envelope. Callers supply their own findings (via make_finding) and positives;
    only the packaging is shared.
    """
    positives = positives or []
    findings = sorted(findings,
                      key=lambda f: (-_SEVERITY_RANK.get(f["severity"], 0), f["rule_id"]))
    hard = any(f.get("hard_gate") for f in findings)
    highest = (max((f["severity"] for f in findings),
                   key=lambda s: _SEVERITY_RANK.get(s, 0)) if findings else None)
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": not hard,
        "hard_gate_tripped": hard,
        "summary": {
            "finding_count": len(findings),
            "highest_severity": highest,
            "positive_count": len(positives),
            "passing": passing,
        },
        "findings": findings,
        "positives": positives,
        "metrics_seen": metrics_seen or {},
    }
