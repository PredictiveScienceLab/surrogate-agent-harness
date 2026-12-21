#!/usr/bin/env python3
"""Sessions by whether the agent read the deadline file and whether the session ran to its time limit.

A session read the deadline file when any tool call of the agent names it (`deadline_read` in
results/sessions/session_extras.csv). A session ran to its time limit when `enforcement` is `kill_denied`
in results/runs.csv. Writes results/paper/deadline_file_by_arm.csv. Standard library only.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["bare", "guided", "planning"]


def main():
    runs = {r["session"]: r for r in csv.DictReader(open(ROOT / "results" / "runs.csv"))}
    extras = {r["session"]: r for r in csv.DictReader(open(ROOT / "results" / "sessions" / "session_extras.csv"))}
    assert set(runs) == set(extras), "runs.csv and session_extras.csv list different sessions"
    rows = []
    for arm in ARMS + ["all"]:
        for read in ("True", "False"):
            sel = [s for s, r in runs.items() if arm in (r["arm"], "all") and extras[s]["deadline_read"] == read]
            at = [s for s in sel if runs[s]["enforcement"] == "kill_denied"]
            rows.append({"arm": arm, "read_deadline_file": "yes" if read == "True" else "no", "n": len(sel),
                         "at_time_limit": len(at), "not_at_time_limit": len(sel) - len(at),
                         "at_time_limit_pass": sum(runs[s]["passed"] == "True" for s in at)})
    out = ROOT / "results" / "paper" / "deadline_file_by_arm.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
