#!/usr/bin/env python3
"""Regenerate results/paper from results/ and check that no table changed.

    python analysis/run_all.py

Tables (results/paper/tables.tex, deadline_file_by_arm.csv) must come out byte for byte as committed; the script
exits 1 and names the file if one does not. Figures are redrawn and not compared (their files carry a creation time).
"""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results" / "paper"
SCRIPTS = ["paper/cases_table.py", "paper/render_tables.py", "deadline_file_table.py", "paper/failure_bars.py",
           "paper/accuracy.py"] + sorted(f"paper/{p.name}" for p in (ROOT / "analysis" / "paper").glob("posterior_*.py"))
CHECKED = ["tables.tex", "deadline_file_by_arm.csv"]


def digest(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main() -> int:
    before = {n: digest(PAPER / n) for n in CHECKED}
    for s in SCRIPTS:
        script = ROOT / "analysis" / s
        if not script.exists():      # a figure of a case that this copy does not hold
            continue
        r = subprocess.run([sys.executable, str(script)], cwd=ROOT)
        if r.returncode != 0:
            print(f"FAILED: analysis/{s}")
            return 1
    changed = [n for n in CHECKED if before[n] is not None and digest(PAPER / n) != before[n]]
    for n in changed:
        print(f"CHANGED: results/paper/{n} differs from the committed file")
    if not changed:
        print("ok: tables regenerated and unchanged" if all(before.values()) else "ok: tables written (nothing to compare with)")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
