"""Phase 7 pins: one model, one effort level, one Claude Code version for every corpus run.

harness/p7_pins.json is the single source. Three uses:
  preflight(model, effort)  refuse to launch when the request or the installed CLI differs from the pins
                            (study_run.py on the host, harness.py again inside the capsule, before every run)
  agent_flags() / agent_env()  make the pins explicit on the agent's command line and switch the updater off,
                            so nothing depends on which settings.json the capsule was handed
  audit_log(log)            read back what the session actually used (CLI version in the init record, the model
                            of every assistant message, the models billed) -> benchmark_summary.json["pins"]
"""
from __future__ import annotations
import json, re, subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

PINS_FILE = Path(__file__).resolve().parent / "p7_pins.json"


class PinMismatch(RuntimeError):
    pass


def load() -> Dict[str, str]:
    return json.loads(PINS_FILE.read_text())


def cli_version(claude: str = "claude") -> str:
    out = subprocess.run([claude, "--version"], capture_output=True, text=True, timeout=30).stdout
    m = re.match(r"\s*(\d+\.\d+\.\d+)", out or "")
    if not m:
        raise PinMismatch(f"cannot parse `{claude} --version` output: {out!r}")
    return m.group(1)


def preflight(model: str, effort: Optional[str] = None, *, version: Optional[str] = None) -> Dict[str, str]:
    """Raise PinMismatch unless model, effort (when given) and the installed CLI equal the pins. Returns the pins."""
    pins = load()
    bad: List[str] = []
    if model != pins["model"]:
        bad.append(f"model {model!r} != pinned {pins['model']!r}")
    if effort is not None and effort != pins["effort"]:
        bad.append(f"effort {effort!r} != pinned {pins['effort']!r}")
    v = version if version is not None else cli_version()
    if v != pins["claude_code_version"]:
        bad.append(f"Claude Code {v} != pinned {pins['claude_code_version']}")
    if bad:
        raise PinMismatch("phase 7 pins violated (harness/p7_pins.json): " + "; ".join(bad))
    return pins


def agent_flags() -> List[str]:
    return ["--effort", load()["effort"]]


def agent_env(base: Optional[Dict[str, str]]) -> Dict[str, str]:
    import os
    env = dict(base) if base is not None else os.environ.copy()
    env["DISABLE_AUTOUPDATER"] = "1"
    return env


def audit_log(log_file: Path) -> Dict[str, Any]:
    """What the session used, from its stream-json transcript. ok is False on any deviation or when unverifiable."""
    pins = load()
    versions, init_models, msg_models, billed = set(), set(), {}, set()
    try:
        with open(log_file, errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                if d.get("type") == "system" and d.get("claude_code_version"):
                    versions.add(d["claude_code_version"])
                    if d.get("model"):
                        init_models.add(d["model"])
                m = (d.get("message") or {}).get("model") if isinstance(d.get("message"), dict) else None
                if m and m != "<synthetic>":
                    msg_models[m] = msg_models.get(m, 0) + 1
                if d.get("type") == "result":
                    billed |= set((d.get("modelUsage") or {}).keys())
    except OSError as e:
        return {"pinned": pins, "ok": False, "problems": [f"cannot read {log_file.name}: {e}"]}
    problems: List[str] = []
    if versions != {pins["claude_code_version"]}:
        problems.append(f"claude_code_version seen {sorted(versions)}")
    for label, seen in (("session model", init_models), ("message models", set(msg_models)), ("billed models", billed)):
        extra = seen - {pins["model"]}
        if extra:
            problems.append(f"{label} include {sorted(extra)}")
    if not msg_models:
        problems.append("no assistant message carries a model id")
    return {"pinned": pins, "effort_flag": pins["effort"], "claude_code_versions": sorted(versions),
            "message_models": msg_models, "billed_models": sorted(billed), "ok": not problems, "problems": problems}
