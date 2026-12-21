"""Phase 7 runs ledger: which runs exist, which count, which are still needed.

The plan is CASES x ARMS x R. The ledger is not kept by hand: it is read from the experiment directories
(`.iar/experiments/p7*`), so it cannot drift from what is on disk. One row per capsule, in one of these states:

  counted     a finished, graded session under a counting id (`p7-canary-<key>-<arm>`, `p7r-<key>-<arm>-NN`)
  running     a counting id whose session has not finished
              (column `slot`: `waiting` = no GPU slot yet, session clock not started; `admitted` = in session)
  unfinished  a counting id that stopped without a graded result (needs a person: set aside, or regrade)
  set_aside   the experiment directory was renamed `<id>.<reason>`; never counts (nothing is deleted)
  other       any other p7 id (smokes, spot checks, earlier batches); never counts

A counted row carries `review` when something about it should be looked at before it is reported (agent exit code,
a very short session, a gate violation). Pass and fail both count: a failed run is a result.

Discarding a run = renaming its experiment directory with a reason. That is the only way a run leaves the count.

  python harness/p7_ledger.py status                 table of have / running / need per cell
  python harness/p7_ledger.py todo                   one line per run still needed: case arm experiment-id
  python harness/p7_ledger.py write                  analysis/p7_ledger/{runs.csv,cells.json}
  python harness/p7_ledger.py check CASE ARM         exit 1 when the cell needs no more runs

`harness/study_run.py --phase7` calls `refuse_if_full` for counting ids, so a launch beyond the plan is refused.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parent.parent
R = 10
ARMS = ["bare", "skills", "full"]
KEYS = {"autoinjector": "autoinjector", "concrete": "concrete", "burgers": "burgers",
        "diffusion-reaction": "diffreact", "kelvin-helmholtz": "cfd", "darcy": "darcy",
        "shallow-water": "swe", "kuramoto-sivashinsky": "ks", "beams2d": "engibench",
        "mechanical-mnist": "mm"}
CASES = list(KEYS)
BY_KEY = {v: k for k, v in KEYS.items()}
COUNTING = re.compile(r"^(?:p7-canary-(?P<ckey>[a-z0-9]+)-(?P<carm>bare|skills|full)"
                      r"|p7r-(?P<rkey>[a-z0-9]+)-(?P<rarm>bare|skills|full)-(?P<n>\d{2,}))$")
SHORT_SESSION_S = 600
FIELDS = ["experiment", "run", "case", "arm", "state", "reason", "review", "passed", "metric", "value",
          "agent_rc", "session_s", "gpu_held_s", "started_at", "finished_at", "commit", "slot", "gpu_short_polls"]


def parse_id(experiment: str) -> Optional[Dict[str, str]]:
    """Case and arm of a counting experiment id, or None."""
    m = COUNTING.match(experiment)
    if not m:
        return None
    key, arm = m.group("ckey") or m.group("rkey"), m.group("carm") or m.group("rarm")
    return {"case": BY_KEY[key], "arm": arm} if key in BY_KEY else None


def _json(path: Path) -> Optional[Dict[str, Any]]:
    for p, op in ((path, open), (path.with_name(path.name + ".gz"), gzip.open)):
        if p.exists():
            try:
                with op(p, "rt") as fh:
                    return json.load(fh)
            except (OSError, ValueError):
                return None
    return None


def _row(exp: Path, cap: Path) -> Dict[str, Any]:
    name, _, aside = exp.name.partition(".")
    ident = parse_id(name)
    status = _json(cap / "output" / "status.json") or {}
    summ = _json(cap / "workspace" / "bench" / "benchmark_summary.json")
    row: Dict[str, Any] = dict.fromkeys(FIELDS, "")
    row.update(experiment=exp.name, run=cap.name, started_at=status.get("started_at", ""),
               finished_at=status.get("finished_at", ""),
               commit=str((status.get("git") or {}).get("commit", (status.get("git") or {}).get("head", "")))[:12])
    if ident:
        row.update(ident)
    # slot: `waiting` = launched, session clock not started (no GPU slot yet); `admitted` = in session or over.
    # Empty for sessions launched before the marker existed (2026-11-24).
    row["slot"] = (_json(cap / "workspace" / "bench" / "p7_slot.json") or {}).get("state", "")
    if summ:
        ev, agent, gate = summ.get("evaluation") or {}, summ.get("agent") or {}, (summ.get("gpu") or {}).get("gate") or {}
        metric = next((k for k in ev if k.startswith("test_")), "")
        held = sum(float(j.get("wait_s") or 0) for j in (gate.get("jobs") or {}).values() if isinstance(j, dict))
        row.update(case=summ.get("case") or row["case"], arm=summ.get("arm") or row["arm"], passed=summ.get("passed"),
                   metric=metric[5:], value=ev.get(metric, ""), agent_rc=agent.get("returncode", ""),
                   session_s=round(float(agent.get("duration_sec") or 0)), gpu_held_s=round(held),
                   gpu_short_polls=(gate.get("short") or {}).get("polls", ""))
        if ident and (row["case"], row["arm"]) != (ident["case"], ident["arm"]):
            row["review"] = f"id says {ident['case']}/{ident['arm']}"
    if aside:
        row.update(state="set_aside", reason=aside)
    elif not ident:
        row.update(state="other")
    elif summ and summ.get("golden_graded") and summ.get("evaluation"):
        flags = [row["review"]] if row["review"] else []
        if row["agent_rc"] not in (0, ""):
            flags.append(f"agent rc {row['agent_rc']}")
        if row["session_s"] != "" and row["session_s"] < SHORT_SESSION_S:
            flags.append(f"session {row['session_s']} s")
        if ((summ.get("gpu") or {}).get("gate") or {}).get("violations"):
            flags.append("gpu gate violation")
        if row["gpu_short_polls"]:      # another user took GPUs after admission (harness/p7_gpu.py, `short`)
            flags.append(f"more sessions than GPUs on {row['gpu_short_polls']} polls")
        if not (summ.get("environment") or {}).get("ok", True):
            flags.append("environment differs")
        row.update(state="counted", review="; ".join(flags))
    elif status.get("status") == "running" and not status.get("finished_at"):
        row.update(state="running")
    else:
        row.update(state="unfinished", reason="no graded result" if summ else "no summary")
    return row


def scan(root: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(root) if root else REPO / ".iar" / "experiments"
    rows = []
    for exp in sorted(root.glob("p7*")):
        caps = sorted((exp / "capsules").glob("run-*")) if (exp / "capsules").is_dir() else []
        if not caps:        # launched, no capsule yet (or an empty leftover): still occupies its id
            row = dict.fromkeys(FIELDS, "")
            row.update(experiment=exp.name, **(parse_id(exp.name.partition(".")[0]) or {}))
            aside = exp.name.partition(".")[2]
            row.update(state="set_aside" if aside else ("running" if parse_id(exp.name) else "other"), reason=aside)
            rows.append(row)
        rows.extend(_row(exp, c) for c in caps)
    return rows


def cells(rows: List[Dict[str, Any]], r: int = R) -> Dict[str, Dict[str, Any]]:
    out = {f"{c}/{a}": {"case": c, "arm": a, "planned": r, "counted": 0, "passed": 0, "running": 0, "unfinished": 0,
                        "review": 0, "set_aside": 0, "runs": []} for c in CASES for a in ARMS}
    for row in rows:
        cell = out.get(f"{row['case']}/{row['arm']}")
        if cell is None or row["state"] == "other":
            continue
        cell[row["state"]] += 1
        if row["state"] == "counted":
            cell["passed"] += bool(row["passed"])
            cell["review"] += bool(row["review"])
            cell["runs"].append(f"{row['experiment']}/{row['run']}")
    # An unfinished run holds its place until a person sets it aside (or regrades it). P7_REPLACE_UNFINISHED=1 lifts
    # that: the keep-going loop sets it only once nothing else is left to launch, so the replacement of an unfinished
    # run is the last thing queued and a regrade before then makes it unnecessary (Max 2026-11-27, note 231).
    held = 0 if os.environ.get("P7_REPLACE_UNFINISHED") == "1" else 1
    for cell in out.values():
        cell["need"] = max(0, r - cell["counted"] - cell["running"] - held * cell["unfinished"])
    return out


def next_ids(rows: List[Dict[str, Any]], case: str, arm: str, n: int) -> List[str]:
    """Fresh `p7r-` ids. A number is never reused, including one whose directory was set aside."""
    stem = f"p7r-{KEYS[case]}-{arm}-"
    used = {int(m.group("n")) for row in rows
            for m in [COUNTING.match(row["experiment"].partition(".")[0])] if m and m.group("n")
            and row["experiment"].startswith(stem)}
    out, i = [], 1
    while len(out) < n:
        if i not in used:
            out.append(f"{stem}{i:02d}")
        i += 1
    return out


def todo(rows: List[Dict[str, Any]], r: int = R) -> List[Dict[str, str]]:
    return [{"case": c["case"], "arm": c["arm"], "experiment": e}
            for c in cells(rows, r).values() for e in next_ids(rows, c["case"], c["arm"], c["need"])]


def refuse_if_full(experiment: str, case: str, arm: str, runs: int = 1, root: Optional[Path] = None, r: int = R) -> None:
    """Launcher guard. Ids that do not count (smokes, pilots) are not checked."""
    ident = parse_id(experiment)
    if ident is None:
        return
    if (ident["case"], ident["arm"]) != (case, arm):
        raise SystemExit(f"[abort] ledger: experiment id {experiment} names {ident['case']}/{ident['arm']}, "
                         f"launch is {case}/{arm}")
    if runs != 1:
        raise SystemExit(f"[abort] ledger: a counting experiment holds one run (got --runs {runs})")
    rows = [x for x in scan(root) if x["experiment"] != experiment]
    cell = cells(rows, r)[f"{case}/{arm}"]
    if cell["need"] < 1:
        raise SystemExit(f"[abort] ledger: {case}/{arm} needs no more runs ({cell['counted']} counted, "
                         f"{cell['running']} running, {cell['unfinished']} unfinished, plan {r}). "
                         "Set a run aside by renaming its experiment directory if it should be replaced.")


def write(rows: List[Dict[str, Any]], out: Path, r: int = R) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    c = cells(rows, r)
    tot = {k: sum(x[k] for x in c.values()) for k in ("planned", "counted", "passed", "running", "unfinished", "need")}
    (out / "cells.json").write_text(json.dumps({"R": r, "total": tot, "cells": c}, indent=1) + "\n")


def table(rows: List[Dict[str, Any]], r: int = R) -> str:
    c = cells(rows, r)
    lines = [f"{'case':24s} " + " ".join(f"{a:>22s}" for a in ARMS), f"{'':24s} " + " ".join(["  have(pass) run unf need"] * 3)]
    for case in CASES:
        parts = []
        for a in ARMS:
            x = c[f"{case}/{a}"]
            parts.append(f"{x['counted']:6d}({x['passed']:2d}) {x['running']:5d} {x['unfinished']:3d} {x['need']:4d}")
        lines.append(f"{case:24s} " + " ".join(parts))
    tot = {k: sum(x[k] for x in c.values()) for k in ("counted", "passed", "running", "unfinished", "need", "review")}
    lines.append(f"plan {len(c) * r}: counted {tot['counted']} (passed {tot['passed']}, to review {tot['review']}), "
                 f"running {tot['running']}, unfinished {tot['unfinished']}, still needed {tot['need']}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["status", "todo", "write", "check"])
    p.add_argument("rest", nargs="*")
    p.add_argument("--root", default=None, help="experiments directory (default: .iar/experiments of this repo)")
    p.add_argument("--out", default=str(REPO / "analysis" / "p7_ledger"))
    p.add_argument("-R", type=int, default=R)
    a = p.parse_args(argv)
    rows = scan(a.root)
    if a.cmd == "status":
        print(table(rows, a.R))
        for row in rows:
            if row["state"] == "unfinished" or row["review"]:
                print(f"  look at: {row['experiment']}/{row['run']}  {row['state']}  {row['reason'] or row['review']}")
    elif a.cmd == "todo":
        for t in todo(rows, a.R):
            print(t["case"], t["arm"], t["experiment"])
    elif a.cmd == "write":
        write(rows, Path(a.out), a.R)
        print(f"wrote {a.out}/runs.csv ({len(rows)} rows) and cells.json")
    else:
        case, arm = a.rest
        need = cells(rows, a.R)[f"{case}/{arm}"]["need"]
        print(need)
        return 0 if need else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
