"""Sandbox-safe discovery of sibling skills (note 198, R1).

Inside an iar capsule the seatbelt profile is `(deny default)`: a `Path.exists()` on any
path outside the capsule raises PermissionError rather than returning False. A plain
"walk up `__file__.parents` until `skills/surrogate-shared` appears" therefore crashes
the moment it climbs past the capsule root, which is exactly what killed `preflight.py`
in every September full-arm run that invoked it (note 197).

Three rules, applied by every loader in this skill:

1. Probe the installed copy first: `$CLAUDE_CONFIG_DIR/skills/<name>`. iar points
   CLAUDE_CONFIG_DIR at the capsule's `claude-home`, where the harness installs the
   arm's skills, so this resolves inside the sandbox.
2. Every probe is guarded: an OSError (PermissionError included) counts as "absent".
3. The dev-time walk-up stops at the first ancestor named `capsules` or at `$HOME`,
   whichever comes first, so it can never leave the capsule even when nothing is found.

`skills/surrogate-modeling/scripts/preflight.py` carries its own copy of these three
helpers: the agent runs a workspace copy of that file, with nothing else beside it.
"""

from __future__ import annotations

import os
from pathlib import Path


def safe_exists(p) -> bool:
    try:
        return Path(p).exists()
    except OSError:
        return False


def config_skills_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser() / "skills"


def walk_roots(start):
    """Yield `start` and its ancestors, stopping before `capsules/` or `$HOME`."""
    start = Path(start).resolve()
    home = Path(os.environ.get("HOME", "")).resolve() if os.environ.get("HOME") else None
    for p in [start, *start.parents]:
        if p.name == "capsules" or (home is not None and p == home):
            return
        yield p


def find_installed_skill(relative) -> Path | None:
    """`$CLAUDE_CONFIG_DIR/skills/<relative>` when it exists, else None."""
    cand = config_skills_dir() / relative
    return cand if safe_exists(cand) else None


def find_up(relative, start, *, probe=None) -> Path | None:
    """First `<ancestor>/<relative>` whose `probe` (default: itself) exists, else None.

    Walks from `start` (a file or directory) upward under the capsule/HOME stop rule.
    """
    for root in walk_roots(start):
        cand = root / relative
        if safe_exists(cand / probe if probe else cand):
            return cand
    return None
