"""The reported corpus: ten cases, three arms, ten sessions per arm, read from results/.

results/runs.csv has one row per session (columns in results/SCHEMA.md) and results/cases.json has the gate,
the metric and the time limit of every case. Standard library only.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cases_table import GROUPS, ROWS  # noqa: E402  (paper order and labels of the cases)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
EXTRACT = RESULTS / "sessions"          # per-session side tables

_meta = json.loads((RESULTS / "cases.json").read_text())
ARMS = _meta["arms"]
assert ARMS == ["bare", "guided", "planning"], ARMS
PLANNED = _meta["sessions_per_arm"]
META = {c["case"]: c for c in _meta["cases"]}                         # case -> metadata
KEYS = [k for _, ks in GROUPS for k in ks if k in META]                # paper order
CASE_ID = {k: k for k in KEYS}
CASE_ORDER = list(KEYS)
LABEL = {k: ROWS[k][0] for k in KEYS}                                  # case -> LaTeX label
KEY_OF = dict(CASE_ID)


def run_rows():
    """One dict per session (the columns of results/runs.csv)."""
    with open(RESULTS / "runs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["case"] for r in rows} == set(CASE_ORDER), "results/runs.csv and results/cases.json disagree on the cases"
    assert {r["arm"] for r in rows} <= set(ARMS), "unknown arm in results/runs.csv"
    assert len({r["session"] for r in rows}) == len(rows), "duplicate session in results/runs.csv"
    assert all(len(v) <= PLANNED for v in cells(rows).values()), "a cell has more than the planned sessions"
    return rows


def cells(rows=None):
    """(case, arm) -> list of that cell's rows."""
    out = defaultdict(list)
    for r in rows if rows is not None else run_rows():
        out[(r["case"], r["arm"])].append(r)
    return out


def complete(cell_rows):
    return len(cell_rows) == PLANNED


def outcome(r):
    """pass | nd (no usable model at the end of the session) | gate (model graded over the
    error threshold) | check (within the threshold but failed another check)."""
    if r["passed"] == "True":
        return "pass"
    if r["deliverable_present"] != "True":
        return "nd"
    return "gate" if r["passed_nrmse"] != "True" else "check"
