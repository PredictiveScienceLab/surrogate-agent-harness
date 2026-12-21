#!/usr/bin/env python3
"""Phase 7: rewrite a capsule's copy of cases/<case>/expected.yaml and budget.yaml
without comments.

Those comments hold gate calibration tables, baseline scores and pilot results.
The agent must see exactly one accuracy number (the harness's floor line), so the
capsule copies keep their values and lose their prose. Run INSIDE the capsule by
harness/study_run.py --phase7, before the harness starts; never run it on the repo
copy (it refuses unless the path is under a capsule or --force is given).
"""
import sys
from pathlib import Path

import yaml

FILES = ("expected.yaml", "budget.yaml")


def strip(case_dir: Path) -> list:
    done = []
    for name in FILES:
        p = case_dir / name
        if not p.exists():
            continue
        data = yaml.safe_load(p.read_text())
        p.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=False))
        done.append(name)
    return done


STATE_MARK = "Current state of the study"


def strip_study_state(claude_md: Path) -> bool:
    """Drop the study-state block (corpus size, pass counts, where runs live) from the
    capsule's CLAUDE.md; the working rules above it stay. It is always the last block."""
    if not claude_md.exists():
        return False
    lines = claude_md.read_text().split("\n")
    k = [i for i, l in enumerate(lines) if STATE_MARK in l]
    if not k:
        return False
    claude_md.write_text("\n".join(lines[:k[0]]).rstrip() + "\n")
    return True


def main(argv) -> int:
    force = "--force" in argv
    args = [a for a in argv if a != "--force"]
    if len(args) != 1:
        print("usage: strip_case_comments.py <case_dir> [--force]", file=sys.stderr)
        return 2
    case_dir = Path(args[0]).resolve()
    if ".iar" not in case_dir.parts and not force:
        print(f"refusing: {case_dir} is not inside a capsule (.iar); pass --force to override", file=sys.stderr)
        return 2
    print("stripped comments:", ", ".join(strip(case_dir)) or "(nothing)")
    if strip_study_state(case_dir.parent.parent / "CLAUDE.md"):
        print("stripped study-state block from CLAUDE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
