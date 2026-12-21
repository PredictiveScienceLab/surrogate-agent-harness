#!/usr/bin/env python3
"""Run sessions of one case and one arm, in the configuration the paper reports.

    python harness/run_session.py --case darcy --arm guided --experiment my-darcy-guided-01 [--dry-run]

This is `harness/study_run.py --phase7` with the paper's arm names. Inside the harness code the guided arm is
called `skills` and the planning arm `full` (see harness/README.md); every other option is passed through.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ARM = {"bare": "bare", "guided": "skills", "planning": "full"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(argv):
        if a == "--arm" and i + 1 < len(argv):
            if argv[i + 1] not in ARM:
                raise SystemExit(f"--arm must be one of {sorted(ARM)}")
            argv[i + 1] = ARM[argv[i + 1]]
    if "--phase7" not in argv:
        argv.append("--phase7")
    from harness import study_run
    sys.argv = ["harness/study_run.py", *argv]
    study_run.main()


if __name__ == "__main__":
    main()
