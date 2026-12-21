#!/usr/bin/env python3
"""Launch repeated Claude Code workers in isolated local run capsules.

This runner intentionally does not score or interpret outputs. It creates
capsules, launches workers, and preserves raw artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import fnmatch
import hashlib
import json
import os
import platform
import shutil
import shlex
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_EXCLUDES = [
    ".iar",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "venv",
    ".venv",
]
IARIGNORE_FILENAME = ".iarignore"


def load_iarignore_patterns(project_dir: Path) -> list[str]:
    path = project_dir / IARIGNORE_FILENAME
    if not path.is_file():
        return []
    patterns: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(line)
    return patterns


def resolve_excludes(project_dir: Path, extra: list[str] | None) -> list[str]:
    return [
        *DEFAULT_EXCLUDES,
        *load_iarignore_patterns(project_dir),
        *(extra or []),
    ]
CLAUDE_CONFIG_FILES = [
    ".credentials.json",
    "settings.json",
]
CLAUDE_HOME_FILES = [
    ".claude.json",
]
CLUSTER_SKILL_NAMES = {"cluster-slurm"}
CLUSTER_ISOLATION_STATUS = "out of scope"
DETACHED_CONFIG_VERSION = 1
DETACHED_START_TIMEOUT_SECONDS = 120.0
RUN_ARG_FIELDS = [
    "runs",
    "parallel",
    "network",
    "cluster_passthrough",
    "git_mode",
    "ssh_mode",
    "python",
    "skip_venv",
    "exclude",
    "agent_command",
]


class IARError(RuntimeError):
    """User-facing runner error."""


@dataclass(frozen=True)
class Paths:
    project_dir: Path
    experiment_dir: Path
    controller_dir: Path
    capsules_dir: Path


@dataclass(frozen=True)
class SkillSource:
    name: str
    source: Path
    origin: str


@dataclass(frozen=True)
class Backend:
    name: str
    strong: bool
    reason: str


@dataclass(frozen=True)
class RunContext:
    project: Path
    task_text: str
    task_path: Path | None
    task_hash: str
    experiment: str
    paths: Paths
    backend: Backend
    skills: list[SkillSource]
    probe: dict[str, Any]


_LOG_LOCK = threading.Lock()


def now_utc() -> str:
    return (
        dt.datetime.now(dt.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def slugify(raw: str, fallback: str = "experiment") -> str:
    import re

    token = re.sub(r"[^a-zA-Z0-9]+", "-", raw.strip().lower()).strip("-")
    token = re.sub(r"-{2,}", "-", token)
    return token[:80] or fallback


def auto_experiment_id(task_text: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    digest = hashlib.sha256(task_text.encode("utf-8")).hexdigest()[:8]
    first_line = next(
        (line.strip() for line in task_text.splitlines() if line.strip()), "experiment"
    )
    return f"{slugify(first_line)[:40]}-{stamp}-{digest}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def real(path: Path) -> Path:
    return path.expanduser().resolve()


def require_file(path: Path, label: str) -> Path:
    resolved = real(path)
    if not resolved.is_file():
        raise IARError(f"{label} not found: {resolved}")
    return resolved


def require_dir(path: Path, label: str) -> Path:
    resolved = real(path)
    if not resolved.is_dir():
        raise IARError(f"{label} not found: {resolved}")
    return resolved


def command_exists(name: str) -> str | None:
    return shutil.which(name)


def paths_for(project_dir: Path, experiment: str) -> Paths:
    project = real(project_dir)
    iar = project / ".iar"
    exp = iar / "experiments" / experiment
    return Paths(
        project_dir=project,
        experiment_dir=exp,
        controller_dir=exp / "controller",
        capsules_dir=exp / "capsules",
    )


def load_task(args: argparse.Namespace) -> tuple[str, Path | None, str]:
    if getattr(args, "task_file", None):
        task_path = require_file(Path(args.task_file), "task file")
        text = read_text(task_path)
        return text, task_path, sha256_file(task_path)
    raw = getattr(args, "task", None)
    if raw:
        data = raw.encode("utf-8")
        return raw, None, sha256_bytes(data)
    raise IARError("Provide --task-file or --task.")


def get_claude_home() -> Path:
    return real(Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")))


def resolve_skills(skill_names: Iterable[str], project_dir: Path) -> list[SkillSource]:
    claude_skills_root = get_claude_home() / "skills"
    project_skills_root = project_dir / "skills"
    resolved: list[SkillSource] = []
    seen: set[str] = set()

    for name in skill_names:
        token = slugify(name, fallback=name.strip().lower())
        if not token:
            continue
        if token in seen:
            continue
        seen.add(token)
        candidates = [
            (project_skills_root / token, project_skills_root, "project"),
            (claude_skills_root / token, claude_skills_root, "claude-home"),
        ]
        found: SkillSource | None = None
        for candidate, allowed_root, origin in candidates:
            if not candidate.exists():
                continue
            candidate_real = real(candidate)
            allowed_real = real(allowed_root)
            if not is_relative_to(candidate_real, allowed_real):
                raise IARError(
                    f"Skill {token} resolves outside its skills root: {candidate} -> {candidate_real}"
                )
            if not (candidate_real / "SKILL.md").is_file():
                raise IARError(
                    f"Skill {token} does not contain SKILL.md: {candidate_real}"
                )
            found = SkillSource(name=token, source=candidate_real, origin=origin)
            break
        if found is None:
            raise IARError(
                f"Skill {token} was not found in {project_skills_root} or {claude_skills_root}"
            )
        resolved.append(found)
    return resolved


def should_ignore(rel: Path, excludes: list[str]) -> bool:
    text = rel.as_posix()
    name = rel.name
    for pattern in excludes:
        if not pattern:
            continue
        if text == pattern or name == pattern:
            return True
        if fnmatch.fnmatch(text, pattern) or fnmatch.fnmatch(name, pattern):
            return True
        if text.startswith(pattern.rstrip("/") + "/"):
            return True
    return False


def copytree_safe(src: Path, dst: Path, *, excludes: list[str] | None = None) -> None:
    src_real = real(src)
    excludes = excludes or []
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    def copy_entry(source: Path, rel: Path) -> None:
        if should_ignore(rel, excludes):
            return
        target = dst / rel
        if source.is_symlink():
            link_target = (source.parent / os.readlink(source)).resolve()
            if not is_relative_to(link_target, src_real):
                raise IARError(
                    f"Refusing symlink that escapes source tree: {source} -> {link_target}"
                )
            if link_target.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                for child in link_target.iterdir():
                    copy_entry(child, rel / child.name)
            elif link_target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(link_target, target)
            return
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            for child in source.iterdir():
                copy_entry(child, rel / child.name)
        elif source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    for child in src_real.iterdir():
        copy_entry(child, Path(child.name))


def copy_file_if_exists(src: Path, dst: Path) -> bool:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def prepare_claude_home(capsule: Path, skills: list[SkillSource]) -> dict[str, Any]:
    source_home = get_claude_home()
    target_home = capsule / "claude-home"
    target_home.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    for name in CLAUDE_CONFIG_FILES:
        if copy_file_if_exists(source_home / name, target_home / name):
            copied_files.append(name)

    # iar Foundry override (local patch, 2026-06-22): capsules must authenticate
    # via Azure Foundry independently of the interactive session, which now logs
    # in with the Claude Pro/Max subscription (OAuth). The host settings.json
    # carries `forceLoginMethod: claudeai`, which would force OAuth inside the
    # capsule and ignore any ANTHROPIC_AUTH_TOKEN. If a dedicated Foundry
    # settings file exists, it REPLACES the capsule's settings.json so every iar
    # run authenticates against Foundry. The interactive session is untouched.
    # Auth mode (local patch, 2026-07-08): default to the interactive Claude
    # subscription — the capsule uses the copied ~/.claude/.credentials.json
    # (OAuth token) + settings.json (forceLoginMethod: claudeai). Set
    # IAR_USE_FOUNDRY=1 to instead force the Azure Foundry override
    # (settings.iar-foundry.json) for the proprietary-data path. Backup at
    # isolated_agent_runs.py.bak-20260708-subauth.
    foundry_override = source_home / "settings.iar-foundry.json"
    use_foundry = os.environ.get("IAR_USE_FOUNDRY", "").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if foundry_override.exists() and use_foundry:
        shutil.copyfile(foundry_override, target_home / "settings.json")
        copied_files.append("settings.json(iar-foundry-override)")

    capsule_home = capsule / "home"
    capsule_home.mkdir(parents=True, exist_ok=True)
    copied_home_files: list[str] = []
    user_home = Path.home()
    for name in CLAUDE_HOME_FILES:
        if copy_file_if_exists(user_home / name, capsule_home / name):
            copied_home_files.append(name)

    skills_dir = target_home / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    copied_skills = []
    for skill in skills:
        dst = skills_dir / skill.name
        copytree_safe(skill.source, dst)
        copied_skills.append(
            {"name": skill.name, "origin": skill.origin, "source": str(skill.source)}
        )

    return {
        "source_claude_home": str(source_home),
        "claude_config_dir": str(target_home),
        "config_files": copied_files,
        "home_files": copied_home_files,
        "skills": copied_skills,
    }


def prepare_ssh_home(capsule_home: Path, ssh_mode: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ssh_mode": ssh_mode,
        "copied": [],
        "ssh_auth_sock": os.environ.get("SSH_AUTH_SOCK"),
    }
    if ssh_mode == "none":
        return result

    real_ssh = Path.home() / ".ssh"
    if not real_ssh.is_dir():
        return result
    target = capsule_home / ".ssh"
    target.mkdir(parents=True, exist_ok=True)
    os.chmod(target, 0o700)
    safe_names = ["config", "known_hosts", "known_hosts2"]
    if ssh_mode == "files":
        safe_names.extend(
            name
            for name in os.listdir(real_ssh)
            if name.endswith(".pub") or name in {"authorized_keys"}
        )
    for name in safe_names:
        src = real_ssh / name
        if src.is_file():
            shutil.copy2(src, target / name)
            os.chmod(target / name, 0o600)
            result["copied"].append(name)
    return result


def check_ssh_agent_loaded() -> dict[str, Any]:
    """Return {'loaded': bool, 'detail': str} for the host's ssh-agent.

    `ssh-add -l` exits 0 with identities, 1 with none, 2 if no agent.
    """
    sock = os.environ.get("SSH_AUTH_SOCK")
    if not sock:
        return {"loaded": False, "detail": "SSH_AUTH_SOCK is not set"}
    if not command_exists("ssh-add"):
        return {"loaded": False, "detail": "ssh-add not on PATH"}
    try:
        result = subprocess.run(
            ["ssh-add", "-l"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"loaded": False, "detail": f"ssh-add probe failed: {exc}"}
    if result.returncode == 0:
        return {"loaded": True, "detail": result.stdout.strip()}
    if result.returncode == 1:
        return {"loaded": False, "detail": "ssh-agent reports no identities"}
    return {
        "loaded": False,
        "detail": f"ssh-add exit {result.returncode}: {result.stderr.strip()}",
    }


def find_cluster_config() -> Path | None:
    env = os.environ.get("CLUSTER_SLURM_CONFIG")
    if env and Path(env).expanduser().is_file():
        return real(Path(env))
    default = Path.home() / ".config" / "cluster-slurm" / "config.json"
    if default.is_file():
        return default.resolve()
    return None


def prepare_cluster_config(
    capsule: Path, requested_skills: list[str], cluster_passthrough: str
) -> dict[str, Any]:
    active = cluster_passthrough == "on" or (
        cluster_passthrough == "auto"
        and any(name in CLUSTER_SKILL_NAMES for name in requested_skills)
    )
    result: dict[str, Any] = {"requested": active, "config_copied": False}
    if not active:
        return result
    src = find_cluster_config()
    if src is None:
        result["warning"] = (
            "cluster-slurm config not found; worker may need setup or may fail to submit."
        )
        return result
    dst = capsule / "config" / "cluster-slurm" / "config.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    original_local_runs_dir = None
    try:
        payload = read_json(src)
        if isinstance(payload, dict):
            original_local_runs_dir = payload.get("local_runs_dir")
            payload["local_runs_dir"] = ".claude/cluster-runs"
            write_json(dst, payload)
        else:
            shutil.copy2(src, dst)
    except Exception as exc:
        shutil.copy2(src, dst)
        result["warning"] = (
            f"cluster-slurm config was copied but local_runs_dir could not be normalized: {exc}"
        )
    result.update(
        {
            "config_copied": True,
            "source": str(src),
            "path": str(dst),
            "local_runs_dir": ".claude/cluster-runs",
            "original_local_runs_dir": original_local_runs_dir,
        }
    )
    return result


def install_bg_wrapper(capsule: Path) -> dict[str, Any]:
    """Drop an `iar-bg` helper into the capsule's PATH.

    Backgrounding with bare `&` from inside Claude Code's Bash tool does not
    survive the invocation: when the tool returns, the shell exits and
    descendants are reaped. `iar-bg <cmd...>` wraps the launch in
    `setsid nohup` and detaches stdio so long jobs (training, SLURM polling)
    survive the Bash tool's exit. Stdout/stderr default to
    `$IAR_OUTPUT/bg-<ts>.log` so the user can still tail progress.
    """
    if platform.system() == "Windows":
        return {"installed": False, "reason": "windows-not-supported"}
    bin_dir = capsule / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    wrapper = bin_dir / "iar-bg"
    write_text(
        wrapper,
        textwrap.dedent(
            """\
            #!/bin/sh
            # iar-bg: run a command detached so it survives the Bash tool's exit.
            # Usage:   iar-bg <cmd> [args...]
            #          iar-bg -o /path/to/log.txt <cmd> [args...]
            set -e
            log=""
            if [ "$1" = "-o" ]; then
              log="$2"
              shift 2
            fi
            if [ $# -eq 0 ]; then
              echo "iar-bg: nothing to run" >&2
              exit 64
            fi
            if [ -z "$log" ]; then
              out_dir="${IAR_OUTPUT:-${TMPDIR:-/tmp}}"
              mkdir -p "$out_dir"
              log="$out_dir/bg-$(date +%Y%m%dT%H%M%S)-$$.log"
            fi
            if command -v setsid >/dev/null 2>&1; then
              setsid nohup "$@" >"$log" 2>&1 </dev/null &
            else
              nohup "$@" >"$log" 2>&1 </dev/null &
            fi
            pid=$!
            disown 2>/dev/null || true
            echo "iar-bg: pid=$pid log=$log"
            """
        ),
    )
    os.chmod(wrapper, 0o755)
    return {"installed": True, "path": str(wrapper)}


def install_uv(capsule: Path) -> dict[str, Any]:
    """Make the `uv` binary available on the capsule PATH (sandbox-local copy).

    Capsules run under a seatbelt sandbox that blocks exec of host paths like
    ~/.local/bin, so a uv on the host PATH is not reachable from inside the
    capsule. Copy the resolved uv binary into capsule/bin (already prepended to
    PATH in env_for_capsule) so the in-capsule agent can `uv pip install` into
    the per-run venv. pip remains the fallback when uv is unavailable.
    """
    if platform.system() == "Windows":
        return {"installed": False, "reason": "windows-not-supported"}
    uv_src = shutil.which("uv")
    if not uv_src:
        return {"installed": False, "reason": "uv-not-found-on-host"}
    bin_dir = capsule / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    dst = bin_dir / "uv"
    try:
        shutil.copy2(uv_src, dst)
        os.chmod(dst, 0o755)
    except OSError as exc:
        return {"installed": False, "reason": f"copy-failed: {exc}"}
    return {"installed": True, "path": str(dst), "source": uv_src}


def prepare_git_mode(capsule: Path, git_mode: str) -> dict[str, Any]:
    if git_mode == "host":
        return {"mode": "host", "shim": None}
    bin_dir = capsule / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Windows":
        shim = bin_dir / "git.cmd"
        write_text(
            shim,
            "@echo off\r\n"
            "echo isolated-agent-runs: git is disabled in this capsule; rerun with --git-mode host to enable. 1>&2\r\n"
            "exit /b 127\r\n",
        )
    else:
        shim = bin_dir / "git"
        write_text(
            shim,
            "#!/bin/sh\n"
            "echo 'isolated-agent-runs: git is disabled in this capsule; rerun with --git-mode host to enable.' >&2\n"
            "exit 127\n",
        )
        os.chmod(shim, 0o755)
    return {"mode": "block", "shim": str(shim)}


def ensure_build_backend(venv: Path) -> dict[str, Any]:
    """Make setuptools importable inside a freshly created capsule venv.

    Agents install local packages with `pip install --no-build-isolation ./pkg`
    -- the only form that works once the capsule's network is blocked -- and
    that needs the PEP 517 backend already in the venv. Neither `uv venv
    --seed` nor stdlib `venv` provides one on Python >= 3.12: CPython 3.12
    dropped setuptools from `ensurepip`, so both seed pip alone. Seed it here,
    while the host still has a network, rather than letting the agent fail
    mid-run with `BackendUnavailable`.
    """
    python_bin = venv / (
        "Scripts/python.exe" if platform.system() == "Windows" else "bin/python"
    )
    probe = subprocess.run(
        [str(python_bin), "-c", "import setuptools.build_meta"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe.returncode == 0:
        return {"seeded": False, "reason": "already-present"}
    uv_bin = shutil.which("uv")
    commands = []
    if uv_bin:
        commands.append(
            [uv_bin, "pip", "install", "--python", str(python_bin),
             "setuptools", "wheel"]
        )
    commands.append(
        [str(python_bin), "-m", "pip", "install", "--quiet", "setuptools", "wheel"]
    )
    errors = []
    for cmd in commands:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return {"seeded": True, "tool": Path(cmd[0]).name}
        errors.append(f"{Path(cmd[0]).name}: {result.stderr.strip()[-400:]}")
    # Not fatal: a run that never builds an sdist is unaffected. Record the
    # failure so preflight can surface it before wall time is spent.
    return {"seeded": False, "reason": "failed", "errors": errors}


def create_venv(capsule: Path, python: str, skip: bool) -> dict[str, Any]:
    venv = capsule / "env" / ".venv"
    if skip:
        (capsule / "env").mkdir(parents=True, exist_ok=True)
        return {"created": False, "path": str(venv), "reason": "skipped"}
    if venv.exists():
        return {"created": False, "path": str(venv), "reason": "already-exists"}
    venv.parent.mkdir(parents=True, exist_ok=True)
    # Prefer uv for venv creation (much faster, better resolver for the agent's
    # subsequent `uv pip install`). `--seed` installs pip so plain `pip` still
    # works as a fallback inside the capsule; on Python >= 3.12 that is all it
    # installs, so ensure_build_backend() adds setuptools/wheel afterwards.
    # Fall back to stdlib venv if uv is absent or errors.
    uv_bin = shutil.which("uv")
    if uv_bin:
        uv_result = subprocess.run(
            [uv_bin, "venv", "--python", python,
             "--system-site-packages", "--seed", str(venv)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if uv_result.returncode == 0:
            return {
                "created": True,
                "path": str(venv),
                "python": python,
                "tool": "uv",
                "build_backend": ensure_build_backend(venv),
            }
        # uv failed — clean up any partial venv and fall through to stdlib venv.
        if venv.exists():
            shutil.rmtree(venv, ignore_errors=True)
    result = subprocess.run(
        [python, "-m", "venv", "--system-site-packages", str(venv)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise IARError(f"Failed to create venv at {venv}:\n{result.stderr.strip()}")
    return {
        "created": True,
        "path": str(venv),
        "python": python,
        "tool": "venv",
        "build_backend": ensure_build_backend(venv),
    }


def preflight_venv_overlay(
    project_dir: Path, python: str, skip: bool
) -> dict[str, Any]:
    probe = project_dir / ".iar" / "venv-probe"
    if probe.exists():
        shutil.rmtree(probe)
    try:
        result = create_venv(probe, python, skip)
        venv = probe / "env" / ".venv"
        python_bin = venv / (
            "Scripts/python.exe" if platform.system() == "Windows" else "bin/python"
        )
        if not skip and python_bin.exists():
            check = subprocess.run(
                [
                    str(python_bin),
                    "-c",
                    "import site, sys; print(sys.prefix); print(site.ENABLE_USER_SITE)",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if check.returncode != 0:
                raise IARError(
                    f"Preflight venv import check failed:\n{check.stderr.strip()}"
                )
            result["python_bin"] = str(python_bin)
            result["check_stdout"] = check.stdout.strip()
        result["ok"] = True
        return result
    finally:
        shutil.rmtree(probe, ignore_errors=True)
        try:
            probe.parent.rmdir()
        except OSError:
            pass


def env_for_capsule(
    capsule: Path,
    experiment: str,
    run_id: str,
    cluster_config: dict[str, Any],
    extra_read_roots: list[Path] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    home = capsule / "home"
    tmp = capsule / "tmp"
    cache = capsule / "cache"
    venv = capsule / "env" / ".venv"
    venv_bin = venv / ("Scripts" if platform.system() == "Windows" else "bin")
    path_parts = []
    capsule_bin = capsule / "bin"
    if capsule_bin.exists():
        path_parts.append(str(capsule_bin))
    if venv_bin.exists():
        path_parts.append(str(venv_bin))

    env.update(
        {
            "HOME": str(home),
            "TMPDIR": str(tmp),
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "CLAUDE_CONFIG_DIR": str(capsule / "claude-home"),
            # Redirect Claude Code's Bash-tool scratch root into the capsule so
            # its mkdir of `<base>/claude-${UID}/<encoded-workspace>` lands in
            # writable space under the seatbelt profile (default base is /tmp,
            # which the profile blocks).
            "CLAUDE_CODE_TMPDIR": str(capsule / "claude-scratch"),
            "XDG_CACHE_HOME": str(cache / "xdg"),
            "PIP_CACHE_DIR": str(cache / "pip"),
            "UV_CACHE_DIR": str(cache / "uv"),
            # Per-capsule JAX persistent compilation cache. Without this,
            # concurrent capsules race on ~/.cache/jax and emit
            # FileExistsError warnings.
            "JAX_COMPILATION_CACHE_DIR": str(cache / "jax"),
            "CONDA_PKGS_DIRS": str(cache / "conda" / "pkgs"),
            "CONDA_ENVS_DIRS": str(home / "conda" / "envs"),
            "MAMBA_ROOT_PREFIX": str(home / "mamba"),
            "PYTHONUSERBASE": str(home / ".local"),
            "VIRTUAL_ENV": str(venv),
            "IAR_EXPERIMENT_ID": experiment,
            "IAR_RUN_ID": run_id,
            "IAR_CAPSULE_ROOT": str(capsule),
            "IAR_WORKSPACE": str(capsule / "workspace"),
            "IAR_OUTPUT": str(capsule / "output"),
        }
    )
    if extra_read_roots:
        env["IAR_EXTRA_READ_ROOTS"] = os.pathsep.join(
            str(real(root)) for root in extra_read_roots
        )
    if path_parts:
        env["PATH"] = os.pathsep.join(path_parts) + os.pathsep + env.get("PATH", "")
    if cluster_config.get("path"):
        env["CLUSTER_SLURM_CONFIG"] = str(cluster_config["path"])
    if "SSH_AUTH_SOCK" not in os.environ:
        env.pop("SSH_AUTH_SOCK", None)
    return env


def python_read_roots(python: str) -> list[Path]:
    roots: list[Path] = []
    for raw in [python, sys.executable, sys.prefix, sys.base_prefix]:
        if not raw:
            continue
        path = Path(raw).expanduser()
        if path.name.startswith("python") and path.parent.name in {"bin", "Scripts"}:
            path = path.parent.parent
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.exists() and resolved not in roots:
            roots.append(resolved)
    return roots


def detect_backend(requested: str, allow_degraded: bool) -> Backend:
    system = platform.system()
    if requested != "auto":
        backend = backend_by_name(requested)
        if not backend.strong and not allow_degraded:
            raise IARError(
                f"Backend {backend.name} is degraded; pass --allow-degraded to use it."
            )
        return backend

    if system == "Darwin" and command_exists("sandbox-exec"):
        return Backend("seatbelt", True, "macOS sandbox-exec Seatbelt profile")
    if system == "Linux" and command_exists("bwrap"):
        return Backend("bubblewrap", True, "Linux bubblewrap mount namespace")
    if allow_degraded:
        return Backend("folder-only", False, "No supported OS sandbox backend found")
    raise IARError(
        f"No strong local sandbox backend found for {system}. Install/enable sandbox-exec or bubblewrap, "
        "or pass --allow-degraded for folder-only debug mode."
    )


def backend_by_name(name: str) -> Backend:
    if name == "seatbelt":
        if platform.system() != "Darwin":
            raise IARError("seatbelt backend is only available on macOS.")
        if not command_exists("sandbox-exec"):
            raise IARError("sandbox-exec not found.")
        return Backend("seatbelt", True, "macOS sandbox-exec Seatbelt profile")
    if name == "bubblewrap":
        if platform.system() != "Linux":
            raise IARError("bubblewrap backend is only available on Linux.")
        if not command_exists("bwrap"):
            raise IARError("bwrap not found.")
        return Backend("bubblewrap", True, "Linux bubblewrap mount namespace")
    if name == "folder-only":
        return Backend("folder-only", False, "No OS read boundary; debug mode only")
    raise IARError(f"Unknown backend: {name}")


def shell_quote_sbpl(path: Path | str) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _binary_install_roots(name: str) -> list[Path]:
    """Resolve install dirs for a CLI binary that must be readable in the sandbox.

    Follows symlinks (e.g. nvm's `bin/claude → lib/node_modules/.../claude.exe`
    or homebrew shims) and returns the longest common ancestor path so one
    subpath rule covers the whole install tree.
    """
    found = shutil.which(name)
    if not found:
        return []
    raw = Path(found).expanduser().absolute()
    try:
        resolved = raw.resolve()
    except OSError:
        resolved = raw
    if raw == resolved:
        return [raw.parent]
    common: list[str] = []
    for piece_a, piece_b in zip(raw.parts, resolved.parts):
        if piece_a != piece_b:
            break
        common.append(piece_a)
    if len(common) > 1:
        return [Path(*common)]
    return [raw.parent, resolved.parent]


def claude_runtime_read_roots() -> list[Path]:
    return _binary_install_roots("claude")


def conda_runtime_read_roots() -> list[Path]:
    """Read roots for conda/mamba/micromamba install trees.

    The install tree is static, so multiple capsules reading it cannot
    contaminate each other. Writes are redirected per-capsule via
    `CONDA_PKGS_DIRS` / `CONDA_ENVS_DIRS` / `MAMBA_ROOT_PREFIX` in
    `env_for_capsule()`.
    """
    roots: list[Path] = []
    for name in ("conda", "mamba", "micromamba"):
        for root in _binary_install_roots(name):
            if root not in roots:
                roots.append(root)
    return roots


def seatbelt_profile(capsule: Path, env: dict[str, str]) -> str:
    cap = real(capsule)
    allowed_literals = [
        "/private/etc/profile",
        "/etc/profile",
        "/var/select/developer_dir",
        "/private/var/select/developer_dir",
    ]
    ssh_sock = env.get("SSH_AUTH_SOCK")
    if ssh_sock:
        allowed_literals.append(str(Path(ssh_sock).resolve()))

    literals = "\n       ".join(
        f'(literal "{shell_quote_sbpl(item)}")' for item in allowed_literals
    )
    extra_roots: list[Path] = []
    for item in env.get("IAR_EXTRA_READ_ROOTS", "").split(os.pathsep):
        if item.strip():
            extra_roots.append(real(Path(item)))
    for root in (*claude_runtime_read_roots(), *conda_runtime_read_roots()):
        resolved_root = real(root)
        if resolved_root not in extra_roots:
            extra_roots.append(resolved_root)
    extra_root_rules = "\n          ".join(
        f'(subpath "{shell_quote_sbpl(item)}")' for item in extra_roots
    )
    extra_ancestor_rules = "\n          ".join(
        f'(path-ancestors "{shell_quote_sbpl(item)}")' for item in extra_roots
    )
    return (
        textwrap.dedent(
            f"""
        (version 1)
        (deny default)
        (import "system.sb")
        (allow process*)
        (allow signal (target self))
        (allow signal (target pgrp))
        (allow sysctl-read)
        (allow mach-lookup)
        (allow network*)
        (allow network-outbound)
        (allow file-read-metadata file-test-existence
          (path-ancestors "{shell_quote_sbpl(cap)}")
          {extra_ancestor_rules})
        (allow file-read-metadata (subpath "/private/tmp") (subpath "/private/var/folders"))
        (allow file-read* file-test-existence file-map-executable
          (subpath "/bin")
          (subpath "/sbin")
          (subpath "/usr/bin")
          (subpath "/usr/sbin")
          (subpath "/usr/libexec")
          (subpath "/usr/local")
          (subpath "/opt/homebrew")
          (subpath "/var/select")
          (subpath "/private/var/select")
          (subpath "/Applications/Xcode.app")
          (subpath "/Library/Developer/CommandLineTools")
          (subpath "{shell_quote_sbpl(cap)}")
          {extra_root_rules}
          {literals})
        (allow file-write* file-write-create file-write-data file-write-unlink file-write-mode file-write-owner
          (subpath "{shell_quote_sbpl(cap)}")
          (literal "/dev/null"))
        """
        ).strip()
        + "\n"
    )


def ancestor_dirs(path: Path) -> list[Path]:
    out: list[Path] = []
    current = Path("/")
    for part in real(path).parts[1:-1]:
        current = current / part
        out.append(current)
    return out


def wrap_command(
    backend: Backend, command: list[str], capsule: Path, env: dict[str, str]
) -> list[str]:
    if backend.name == "folder-only":
        return command
    if backend.name == "seatbelt":
        profile_path = capsule / "output" / "sandbox.sb"
        write_text(profile_path, seatbelt_profile(capsule, env))
        return ["sandbox-exec", "-f", str(profile_path), *command]
    if backend.name == "bubblewrap":
        cap = real(capsule)
        args = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
        ]
        for parent in ancestor_dirs(cap):
            args.extend(["--dir", str(parent)])
        system_roots = [
            "/bin",
            "/usr",
            "/lib",
            "/lib64",
            "/sbin",
            "/etc/ssl",
            "/usr/local",
            "/opt",
        ]
        for root in system_roots:
            p = Path(root)
            if p.exists():
                args.extend(["--ro-bind", root, root])
        args.extend(["--bind", str(cap), str(cap), "--chdir", str(cap / "workspace")])
        args.extend(
            [
                "--setenv",
                "HOME",
                env["HOME"],
                "--setenv",
                "TMPDIR",
                env["TMPDIR"],
                "--setenv",
                "CLAUDE_CONFIG_DIR",
                env["CLAUDE_CONFIG_DIR"],
            ]
        )
        return [*args, *command]
    raise IARError(f"Unsupported backend wrapper: {backend.name}")


def canary_read_command(canary: Path) -> list[str]:
    if platform.system() == "Windows":
        return ["cmd", "/C", "type", str(canary)]
    return ["/bin/cat", str(canary)]


def probe_backend(
    backend: Backend, project_dir: Path, allow_degraded: bool
) -> dict[str, Any]:
    probe_root = project_dir / ".iar" / "backend-probe"
    if probe_root.exists():
        shutil.rmtree(probe_root)
    capsule = probe_root / "capsule"
    sibling = probe_root / "sibling"
    (capsule / "workspace").mkdir(parents=True, exist_ok=True)
    (capsule / "home").mkdir(parents=True, exist_ok=True)
    (capsule / "tmp").mkdir(parents=True, exist_ok=True)
    (capsule / "cache").mkdir(parents=True, exist_ok=True)
    (capsule / "output").mkdir(parents=True, exist_ok=True)
    sibling.mkdir(parents=True, exist_ok=True)
    canary = sibling / "canary.txt"
    canary.write_text("IAR-SHOULD-NOT-BE-READABLE\n", encoding="utf-8")
    env = env_for_capsule(capsule, "backend-probe", "run-0000", {})
    cmd = wrap_command(backend, canary_read_command(canary), capsule, env)
    try:
        result = subprocess.run(
            cmd,
            cwd=capsule / "workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
    finally:
        shutil.rmtree(probe_root, ignore_errors=True)
        try:
            probe_root.parent.rmdir()
        except OSError:
            pass

    leaked = result.returncode == 0 and "IAR-SHOULD-NOT-BE-READABLE" in result.stdout
    passed = not leaked and (backend.strong or allow_degraded)
    return {
        "backend": backend.name,
        "strong": backend.strong,
        "passed": passed,
        "leaked": leaked,
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-500:],
        "stderr_tail": result.stderr[-500:],
    }


def format_worker_prompt(
    task: str, skills: list[str], run_id: str, runs: int, network: str, git_mode: str
) -> str:
    skill_line = ", ".join(skills) if skills else "none"
    network_text = "allowed" if network == "allow" else network
    git_text = "Local git is disabled in this capsule. " if git_mode == "block" else ""
    return (
        textwrap.dedent(
            f"""
        Use these skills if needed: {skill_line}.

        You are {run_id} of {runs} independent local runs of the same repeated task.
        Work only in the current workspace. {git_text}Network access is {network_text}. Cluster access,
        if used, is an external side effect and is not isolated by this harness.
        Do not inspect or depend on other runs.

        A per-run Python venv is active at $VIRTUAL_ENV. Install packages with
        `uv pip install <pkgs>` (fast; `uv` is on PATH) — they go into that venv.
        Plain `pip install` also works as a fallback. Do not create another venv.

        Task:
        {task.rstrip()}
        """
        ).strip()
        + "\n"
    )


def default_claude_command(workspace: Path, prompt: str) -> list[str]:
    return [
        "claude",
        "--add-dir",
        str(workspace),
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--no-session-persistence",
        "--dangerously-skip-permissions",
        "--",
        prompt,
    ]


def extract_last_message(events_path: Path, last_message_path: Path) -> None:
    """Pull the final assistant text from a Claude Code stream-json events file."""
    last_text = ""
    if events_path.is_file():
        for raw in events_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "result" and isinstance(event.get("result"), str):
                last_text = event["result"]
                continue
            if event.get("type") == "assistant":
                msg = event.get("message")
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list):
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "text"
                            and isinstance(block.get("text"), str)
                        ):
                            last_text = block["text"]
    write_text(last_message_path, last_text)


def rendered_agent_command(
    template: str, workspace: Path, output: Path, prompt_file: Path
) -> list[str]:
    rendered = template.format(
        workspace=shlex.quote(str(workspace)),
        output=shlex.quote(str(output)),
        prompt_file=shlex.quote(str(prompt_file)),
        last_message=shlex.quote(str(output / "last-message.md")),
        events=shlex.quote(str(output / "events.jsonl")),
    )
    if platform.system() == "Windows":
        return ["cmd", "/C", rendered]
    return ["/bin/sh", "-lc", rendered]


# --- iar run lifecycle email notifications (local patch, 2026-06-22) ----------
# Terminal-only (completed / failed / runner-error) email per run, sent through
# the Gautschi login node's sendmail (the Mac has no MTA). Each replication is
# identified by experiment + run_id so a batch of identical runs is
# distinguishable. Best-effort: never raises into the run path. Disable by
# setting IAR_NOTIFY_EMAIL="".
IAR_NOTIFY_EMAIL_DEFAULT = "your-username@example.edu"


def _notify_relay_ssh_target() -> str | None:
    """Reuse the cluster-slurm config to find a Gautschi ssh target for mail."""
    cfg_path = find_cluster_config()
    if not cfg_path:
        return None
    try:
        cfg = json.loads(Path(cfg_path).read_text())
    except Exception:
        return None
    profiles = cfg.get("profiles", {}) if isinstance(cfg.get("profiles"), dict) else {}
    for name in ("gautschi-cpu", "gautschi-gpu", "gautschi-pdebench-cpu"):
        target = str((profiles.get(name) or {}).get("ssh_target", "") or "").strip()
        if target:
            return target
    for prof in profiles.values():
        target = str((prof or {}).get("ssh_target", "") or "").strip()
        if "gautschi" in target:
            return target
    return None


def send_run_notification(
    *,
    paths: Paths,
    experiment: str,
    run_id: str,
    run_index: int,
    runs: int,
    status: dict[str, Any],
) -> None:
    """Email a terminal-status notification for one iar run. Best-effort."""
    email = os.environ.get("IAR_NOTIFY_EMAIL", IAR_NOTIFY_EMAIL_DEFAULT).strip()
    if not email:
        return
    state = str(status.get("status", "")).strip()
    if state not in {"completed", "failed", "runner-error"}:
        return
    target = _notify_relay_ssh_target()
    if not target:
        append_jsonl(
            paths.controller_dir / "runner.log.jsonl",
            {"event": "run_notify_skipped", "run_id": run_id, "at": now_utc(),
             "reason": "no Gautschi mail relay in cluster-slurm config"},
        )
        return
    tag = "OK" if state == "completed" else "FAIL"
    subject = f"[iar {tag}] {experiment} {run_id} ({run_index} of {runs}) -> {state}"
    fields = [
        ("experiment", experiment),
        ("run_id", f"{run_id} ({run_index} of {runs})"),
        ("status", state),
        ("returncode", status.get("returncode")),
        ("error", status.get("error")),
        ("started_at", status.get("started_at")),
        ("finished_at", status.get("finished_at")),
        ("capsule", status.get("capsule")),
        ("last_message", status.get("last_message")),
    ]
    body_lines = ["iar run terminal notification", ""]
    body_lines += [f"{k:12}: {v}" for k, v in fields if v is not None]
    body_lines += ["", "(sent by isolated-agent-runs via the Gautschi sendmail relay)"]
    message = (
        f"To: {email}\nFrom: {email}\nSubject: {subject}\n\n" + "\n".join(body_lines) + "\n"
    )
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
             target, "/usr/sbin/sendmail -t"],
            input=message, text=True, capture_output=True, timeout=45,
        )
        append_jsonl(
            paths.controller_dir / "runner.log.jsonl",
            {"event": "run_notified", "run_id": run_id, "at": now_utc(),
             "sent": proc.returncode == 0, "target": target, "subject": subject,
             "stderr": proc.stderr.strip()[:200]},
        )
    except Exception as exc:  # never let notification break the run
        append_jsonl(
            paths.controller_dir / "runner.log.jsonl",
            {"event": "run_notify_error", "run_id": run_id, "at": now_utc(),
             "error": str(exc)},
        )
# ------------------------------------------------------------------------------


def run_one(
    *,
    paths: Paths,
    experiment: str,
    run_index: int,
    runs: int,
    task_text: str,
    skills: list[SkillSource],
    args: argparse.Namespace,
    backend: Backend,
) -> dict[str, Any]:
    run_id = f"run-{run_index:04d}"
    capsule = paths.capsules_dir / run_id
    workspace = capsule / "workspace"
    output = capsule / "output"
    status_path = output / "status.json"
    for sub in ["home", "tmp", "cache", "output", "config"]:
        (capsule / sub).mkdir(parents=True, exist_ok=True)
    # Claude Code's Bash tool refuses to use a TMPDIR that isn't a directory
    # the current user controls. Pre-create with mode 700 so its validator
    # (which checks for group/other access) is satisfied.
    claude_scratch = capsule / "claude-scratch"
    claude_scratch.mkdir(parents=True, exist_ok=True)
    try:
        claude_scratch.chmod(0o700)
    except OSError:
        pass

    status: dict[str, Any] = {
        "run_id": run_id,
        "status": "preparing",
        "started_at": now_utc(),
        "capsule": str(capsule),
        "workspace": str(workspace),
        "backend": backend.name,
        "local_isolation": "enforced" if backend.strong else "degraded-folder-only",
        "network": "allowed" if args.network == "allow" else args.network,
        "cluster_isolation": CLUSTER_ISOLATION_STATUS,
    }
    if getattr(args, "detached_supervisor_pid", None):
        status["supervisor_pid"] = args.detached_supervisor_pid
    write_json(status_path, status)
    append_jsonl(
        paths.controller_dir / "runner.log.jsonl",
        {"event": "run_preparing", "run_id": run_id, "at": now_utc()},
    )

    try:
        copytree_safe(
            paths.project_dir,
            workspace,
            excludes=resolve_excludes(paths.project_dir, args.exclude),
        )
        claude_info = prepare_claude_home(capsule, skills)
        ssh_info = prepare_ssh_home(capsule / "home", args.ssh_mode)
        cluster_info = prepare_cluster_config(
            capsule, [skill.name for skill in skills], args.cluster_passthrough
        )
        git_info = prepare_git_mode(capsule, args.git_mode)
        bg_info = install_bg_wrapper(capsule)
        uv_info = install_uv(capsule)
        venv_info = create_venv(capsule, args.python, args.skip_venv)
        env = env_for_capsule(
            capsule, experiment, run_id, cluster_info, python_read_roots(args.python)
        )

        prompt = format_worker_prompt(
            task_text,
            [skill.name for skill in skills],
            run_id,
            runs,
            args.network,
            args.git_mode,
        )
        prompt_file = output / "worker-prompt.md"
        write_text(prompt_file, prompt)

        status.update(
            {
                "status": "running",
                "claude": claude_info,
                "ssh": ssh_info,
                "cluster_passthrough": cluster_info,
                "git": git_info,
                "bg_wrapper": bg_info,
                "venv": venv_info,
                "worker_prompt_sha256": sha256_file(prompt_file),
                "updated_at": now_utc(),
            }
        )
        write_json(status_path, status)

        if args.agent_command:
            base_cmd = rendered_agent_command(
                args.agent_command, workspace, output, prompt_file
            )
        else:
            base_cmd = default_claude_command(workspace, prompt)
        command = wrap_command(backend, base_cmd, capsule, env)
        status["command"] = command_for_record(command)
        status["updated_at"] = now_utc()
        write_json(status_path, status)

        events_path = output / "events.jsonl"
        stderr_path = output / "stderr.log"
        with (
            events_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            proc = subprocess.Popen(
                command,
                cwd=workspace,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                text=True,
            )
            returncode = proc.wait()

        stdout_log = output / "stdout.log"
        shutil.copy2(events_path, stdout_log)
        last_message_path = output / "last-message.md"
        if not args.agent_command and not last_message_path.is_file():
            extract_last_message(events_path, last_message_path)
        status.update(
            {
                "status": "completed" if returncode == 0 else "failed",
                "returncode": returncode,
                "finished_at": now_utc(),
                "events": str(events_path),
                "stdout": str(stdout_log),
                "stderr": str(stderr_path),
                "last_message": str(output / "last-message.md"),
            }
        )
        write_json(status_path, status)
        append_jsonl(
            paths.controller_dir / "runner.log.jsonl",
            {
                "event": "run_finished",
                "run_id": run_id,
                "at": now_utc(),
                "returncode": returncode,
                "status": status["status"],
            },
        )
        send_run_notification(
            paths=paths, experiment=experiment, run_id=run_id,
            run_index=run_index, runs=runs, status=status,
        )
        return status
    except Exception as exc:
        status.update(
            {"status": "runner-error", "error": str(exc), "finished_at": now_utc()}
        )
        write_json(status_path, status)
        append_jsonl(
            paths.controller_dir / "runner.log.jsonl",
            {
                "event": "run_error",
                "run_id": run_id,
                "at": now_utc(),
                "error": str(exc),
            },
        )
        send_run_notification(
            paths=paths, experiment=experiment, run_id=run_id,
            run_index=run_index, runs=runs, status=status,
        )
        return status


def command_for_record(command: list[str]) -> list[str]:
    redacted = []
    for item in command:
        if "OPENAI_API_KEY" in item or "api_key" in item.lower():
            redacted.append("<redacted>")
        else:
            redacted.append(item)
    return redacted


def run_args_for_config(args: argparse.Namespace) -> dict[str, Any]:
    return {field: getattr(args, field) for field in RUN_ARG_FIELDS}


def run_args_from_config(config: dict[str, Any]) -> argparse.Namespace:
    values = dict(config["args"])
    values["detach"] = False
    values["force"] = False
    values["backend"] = config["backend"]["name"]
    values["allow_degraded"] = not config["backend"].get("strong", True)
    values["experiment"] = config["experiment"]
    values["project_dir"] = config["project_dir"]
    values["task_file"] = str(
        Path(config["project_dir"])
        / ".iar"
        / "experiments"
        / config["experiment"]
        / "controller"
        / "task.md"
    )
    values["task"] = None
    values["detached_supervisor_pid"] = os.getpid()
    values.setdefault("exclude", [])
    values.setdefault("agent_command", None)
    return argparse.Namespace(**values)


def detached_config_for(ctx: RunContext, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "version": DETACHED_CONFIG_VERSION,
        "experiment": ctx.experiment,
        "project_dir": str(ctx.project),
        "task_sha256": ctx.task_hash,
        "backend": {
            "name": ctx.backend.name,
            "strong": ctx.backend.strong,
            "reason": ctx.backend.reason,
        },
        "backend_probe": ctx.probe,
        "skills": [
            {"name": s.name, "source": str(s.source), "origin": s.origin}
            for s in ctx.skills
        ],
        "args": run_args_for_config(args),
    }


def run_context_from_detached_config(
    config_path: Path,
) -> tuple[RunContext, argparse.Namespace]:
    config = read_json(config_path)
    if config.get("version") != DETACHED_CONFIG_VERSION:
        raise IARError(
            f"Unsupported detached config version in {config_path}: {config.get('version')}"
        )
    project = require_dir(Path(config["project_dir"]), "project directory")
    experiment = config["experiment"]
    paths = paths_for(project, experiment)
    task_path = require_file(paths.controller_dir / "task.md", "detached task file")
    task_text = read_text(task_path)
    task_hash = sha256_file(task_path)
    if task_hash != config.get("task_sha256"):
        raise IARError("Detached task file hash no longer matches the launch manifest.")
    backend_raw = config["backend"]
    backend = Backend(
        name=backend_raw["name"],
        strong=backend_raw["strong"],
        reason=backend_raw["reason"],
    )
    skills = [
        SkillSource(
            name=item["name"],
            source=require_dir(Path(item["source"]), f"skill {item['name']} source"),
            origin=item["origin"],
        )
        for item in config["skills"]
    ]
    ctx = RunContext(
        project=project,
        task_text=task_text,
        task_path=task_path,
        task_hash=task_hash,
        experiment=experiment,
        paths=paths,
        backend=backend,
        skills=skills,
        probe=config.get("backend_probe", {}),
    )
    return ctx, run_args_from_config(config)


def manifest_for(
    *,
    experiment: str,
    task_text: str,
    task_path: Path | None,
    task_hash: str,
    args: argparse.Namespace,
    backend: Backend,
    skills: list[SkillSource],
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "created_at": now_utc(),
        "runner": "isolated-agent-runs",
        "runs": args.runs,
        "parallel": args.parallel,
        "task_file": str(task_path) if task_path else None,
        "task_sha256": task_hash,
        "task_preview": task_text[:500],
        "skills": [
            {"name": s.name, "source": str(s.source), "origin": s.origin}
            for s in skills
        ],
        "backend": {
            "name": backend.name,
            "strong": backend.strong,
            "reason": backend.reason,
        },
        "network": "allowed" if args.network == "allow" else args.network,
        "cluster_passthrough": args.cluster_passthrough,
        "git_mode": args.git_mode,
        "cluster_isolation": CLUSTER_ISOLATION_STATUS,
        "local_isolation": "enforced" if backend.strong else "degraded-folder-only",
        "workspace_excludes": resolve_excludes(Path(args.project_dir), args.exclude),
        "python": args.python,
        "skip_venv": args.skip_venv,
        "detached": bool(getattr(args, "detach", False)),
    }


def ensure_new_or_existing_experiment(paths: Paths, force: bool) -> None:
    if paths.experiment_dir.exists():
        if not force:
            raise IARError(
                f"Experiment already exists: {paths.experiment_dir}. Use --force to overwrite."
            )
        shutil.rmtree(paths.experiment_dir)
    paths.controller_dir.mkdir(parents=True, exist_ok=True)
    paths.capsules_dir.mkdir(parents=True, exist_ok=True)


def cmd_plan(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    task_text, task_path, task_hash = load_task(args)
    experiment = args.experiment or auto_experiment_id(task_text)
    backend = detect_backend(args.backend, args.allow_degraded)
    skills = resolve_skills(args.skill, project)
    payload = {
        "experiment": experiment,
        "experiment_dir": str(paths_for(project, experiment).experiment_dir),
        "runs": args.runs,
        "parallel": args.parallel,
        "task_file": str(task_path) if task_path else None,
        "task_sha256": task_hash,
        "backend": {
            "name": backend.name,
            "strong": backend.strong,
            "reason": backend.reason,
        },
        "skills": [
            {"name": s.name, "source": str(s.source), "origin": s.origin}
            for s in skills
        ],
        "network": "allowed" if args.network == "allow" else args.network,
        "cluster_passthrough": args.cluster_passthrough,
        "git_mode": args.git_mode,
    }
    print_json(payload)
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    task_text, task_path, task_hash = load_task(args)
    backend = detect_backend(args.backend, args.allow_degraded)
    skills = resolve_skills(args.skill, project)
    claude = command_exists("claude")
    if args.agent_command is None and not claude:
        raise IARError("claude executable not found on PATH.")
    py = command_exists(args.python) or args.python
    venv_probe = preflight_venv_overlay(project, args.python, args.skip_venv)
    probe = probe_backend(backend, project, args.allow_degraded)
    if backend.strong and not probe["passed"]:
        raise IARError(f"Backend leakage probe failed: {json.dumps(probe, indent=2)}")
    if not backend.strong and not args.allow_degraded:
        raise IARError("Degraded backend requires --allow-degraded.")
    payload = {
        "ok": True,
        "task_file": str(task_path) if task_path else None,
        "task_sha256": task_hash,
        "task_bytes": len(task_text.encode("utf-8")),
        "backend": {
            "name": backend.name,
            "strong": backend.strong,
            "reason": backend.reason,
        },
        "probe": probe,
        "claude": claude,
        "python": py,
        "venv_overlay": venv_probe,
        "skills": [
            {"name": s.name, "source": str(s.source), "origin": s.origin}
            for s in skills
        ],
        "network": "allowed" if args.network == "allow" else args.network,
        "git_mode": args.git_mode,
        "ssh_auth_sock": os.environ.get("SSH_AUTH_SOCK"),
        "ssh_agent": check_ssh_agent_loaded(),
        "cluster_config": str(find_cluster_config()) if find_cluster_config() else None,
        "cluster_isolation": CLUSTER_ISOLATION_STATUS,
    }
    print_json(payload)
    return 0


def prepare_run_context(args: argparse.Namespace) -> RunContext:
    project = require_dir(Path(args.project_dir), "project directory")
    task_text, task_path, task_hash = load_task(args)
    experiment = args.experiment or auto_experiment_id(task_text)
    paths = paths_for(project, experiment)
    backend = detect_backend(args.backend, args.allow_degraded)
    skills = resolve_skills(args.skill, project)

    if args.agent_command is None and command_exists("claude") is None:
        raise IARError("claude executable not found on PATH.")
    probe = probe_backend(backend, project, args.allow_degraded)
    if backend.strong and not probe["passed"]:
        raise IARError(f"Backend leakage probe failed: {json.dumps(probe, indent=2)}")
    if not backend.strong and not args.allow_degraded:
        raise IARError("Degraded backend requires --allow-degraded.")

    cluster_active = args.cluster_passthrough == "on" or (
        args.cluster_passthrough == "auto"
        and any(s.name in CLUSTER_SKILL_NAMES for s in skills)
    )
    if cluster_active and args.ssh_mode == "agent":
        ssh_status = check_ssh_agent_loaded()
        if not ssh_status["loaded"]:
            sys.stderr.write(
                "isolated-agent-runs: WARNING — cluster passthrough is active but "
                f"the host ssh-agent has no usable identities ({ssh_status['detail']}). "
                "Workers will likely fail SSH auth. Fix on the host with e.g. "
                "`ssh-add ~/.ssh/id_ed25519` before launching, or pass "
                "`--cluster-passthrough off`.\n"
            )

    return RunContext(
        project=project,
        task_text=task_text,
        task_path=task_path,
        task_hash=task_hash,
        experiment=experiment,
        paths=paths,
        backend=backend,
        skills=skills,
        probe=probe,
    )


def initialize_experiment(ctx: RunContext, args: argparse.Namespace) -> None:
    ensure_new_or_existing_experiment(ctx.paths, args.force)
    task_dst = ctx.paths.controller_dir / "task.md"
    write_text(task_dst, ctx.task_text)
    manifest = manifest_for(
        experiment=ctx.experiment,
        task_text=ctx.task_text,
        task_path=ctx.task_path,
        task_hash=ctx.task_hash,
        args=args,
        backend=ctx.backend,
        skills=ctx.skills,
    )
    manifest["backend_probe"] = ctx.probe
    write_json(ctx.paths.controller_dir / "manifest.json", manifest)
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {
            "event": "experiment_started",
            "at": now_utc(),
            "experiment": ctx.experiment,
            "detached": bool(getattr(args, "detach", False)),
        },
    )


def run_experiment_workers(
    ctx: RunContext, args: argparse.Namespace, *, emit_summary: bool
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [
            pool.submit(
                run_one,
                paths=ctx.paths,
                experiment=ctx.experiment,
                run_index=i,
                runs=args.runs,
                task_text=ctx.task_text,
                skills=ctx.skills,
                args=args,
                backend=ctx.backend,
            )
            for i in range(1, args.runs + 1)
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda item: item["run_id"])
    summary = {
        "experiment": ctx.experiment,
        "experiment_dir": str(ctx.paths.experiment_dir),
        "finished_at": now_utc(),
        "runs": len(results),
        "completed": sum(1 for item in results if item.get("status") == "completed"),
        "failed": sum(1 for item in results if item.get("status") == "failed"),
        "runner_errors": sum(
            1 for item in results if item.get("status") == "runner-error"
        ),
        "statuses": [
            {
                "run_id": item.get("run_id"),
                "status": item.get("status"),
                "returncode": item.get("returncode"),
            }
            for item in results
        ],
        "local_isolation": "enforced" if ctx.backend.strong else "degraded-folder-only",
        "cluster_isolation": CLUSTER_ISOLATION_STATUS,
        "detached": bool(getattr(args, "detached_supervisor_pid", None)),
    }
    write_json(ctx.paths.controller_dir / "summary.json", summary)
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {"event": "experiment_finished", "at": now_utc(), **summary},
    )
    if emit_summary:
        print_json(summary)
    return summary


def supervisor_status_path(paths: Paths) -> Path:
    return paths.controller_dir / "supervisor.json"


def write_supervisor_status(paths: Paths, updates: dict[str, Any]) -> None:
    path = supervisor_status_path(paths)
    try:
        payload = read_json(path) if path.is_file() else {}
    except Exception:
        payload = {}
    payload.update(updates)
    payload["updated_at"] = now_utc()
    write_json(path, payload)


def detached_supervisor_command(ctx: RunContext, config_path: Path) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "_supervise",
        "--project-dir",
        str(ctx.project),
        "--experiment",
        ctx.experiment,
        "--config",
        str(config_path),
    ]


def popen_detached(
    command: list[str], *, cwd: Path, stdout: Any, stderr: Any
) -> subprocess.Popen[Any]:
    kwargs: dict[str, Any] = {}
    if platform.system() == "Windows":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        if flags:
            kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(
        command, cwd=cwd, stdout=stdout, stderr=stderr, text=True, **kwargs
    )


def wait_for_detached_start(
    *,
    paths: Paths,
    proc: subprocess.Popen[Any],
    runs: int,
    parallel: int,
    timeout_seconds: float,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    needed = min(runs, parallel)
    deadline = time.monotonic() + timeout_seconds
    statuses: list[dict[str, Any]] = []
    terminal_or_running = {"running", "completed", "failed", "runner-error"}
    while True:
        statuses = iter_statuses(paths)
        runner_errors = [
            item for item in statuses if item.get("status") == "runner-error"
        ]
        if runner_errors:
            return (
                False,
                statuses,
                "at least one run hit a runner-error during detached startup",
            )
        started = [
            item for item in statuses if item.get("status") in terminal_or_running
        ]
        if len(started) >= needed:
            return True, statuses, None
        returncode = proc.poll()
        if returncode is not None:
            return (
                False,
                statuses,
                f"detached supervisor exited early with return code {returncode}",
            )
        if time.monotonic() >= deadline:
            return (
                False,
                statuses,
                f"timed out waiting for {needed} worker(s) to reach running",
            )
        time.sleep(0.25)


def run_detached(ctx: RunContext, args: argparse.Namespace) -> int:
    config_path = ctx.paths.controller_dir / "detached-config.json"
    write_json(config_path, detached_config_for(ctx, args))
    command = detached_supervisor_command(ctx, config_path)
    stdout_path = ctx.paths.controller_dir / "supervisor.stdout.log"
    stderr_path = ctx.paths.controller_dir / "supervisor.stderr.log"
    write_supervisor_status(
        ctx.paths,
        {
            "status": "starting",
            "started_at": now_utc(),
            "command": command_for_record(command),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        },
    )
    with (
        stdout_path.open("a", encoding="utf-8") as stdout,
        stderr_path.open("a", encoding="utf-8") as stderr,
    ):
        proc = popen_detached(command, cwd=ctx.project, stdout=stdout, stderr=stderr)
    write_supervisor_status(
        ctx.paths,
        {"pid": proc.pid},
    )
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {
            "event": "detached_supervisor_spawned",
            "at": now_utc(),
            "pid": proc.pid,
            "experiment": ctx.experiment,
        },
    )
    ok, statuses, reason = wait_for_detached_start(
        paths=ctx.paths,
        proc=proc,
        runs=args.runs,
        parallel=args.parallel,
        timeout_seconds=args.detach_start_timeout,
    )
    payload = {
        "experiment": ctx.experiment,
        "experiment_dir": str(ctx.paths.experiment_dir),
        "mode": "detached",
        "supervisor_pid": proc.pid,
        "started": ok,
        "startup_error": reason,
        "runs": args.runs,
        "parallel": args.parallel,
        "observed_statuses": [
            {
                "run_id": item.get("run_id"),
                "status": item.get("status"),
                "returncode": item.get("returncode"),
            }
            for item in statuses
        ],
        "status_command": (
            f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} status "
            f"--project-dir {shlex.quote(str(ctx.project))} --experiment {shlex.quote(ctx.experiment)}"
        ),
        "tail_command": (
            f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} tail "
            f"--project-dir {shlex.quote(str(ctx.project))} --experiment {shlex.quote(ctx.experiment)} "
            "--run-id run-0001 --file last-message.md"
        ),
    }
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {"event": "experiment_detached", "at": now_utc(), **payload},
    )
    print_json(payload)
    return 0 if ok else 1


def cmd_run(args: argparse.Namespace) -> int:
    ctx = prepare_run_context(args)
    initialize_experiment(ctx, args)
    if args.detach:
        return run_detached(ctx, args)
    summary = run_experiment_workers(ctx, args, emit_summary=True)
    return 0 if summary["runner_errors"] == 0 else 1


def cmd_supervise(args: argparse.Namespace) -> int:
    config_path = require_file(Path(args.config), "detached config")
    ctx, run_args = run_context_from_detached_config(config_path)
    if args.experiment != ctx.experiment:
        raise IARError(f"Detached config experiment mismatch: {ctx.experiment}")
    write_supervisor_status(
        ctx.paths,
        {
            "status": "running",
            "pid": os.getpid(),
            "started_at": now_utc(),
            "config": str(config_path),
        },
    )
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {
            "event": "detached_supervisor_started",
            "at": now_utc(),
            "pid": os.getpid(),
            "experiment": ctx.experiment,
        },
    )
    try:
        summary = run_experiment_workers(ctx, run_args, emit_summary=True)
    except Exception as exc:
        write_supervisor_status(
            ctx.paths,
            {
                "status": "error",
                "pid": os.getpid(),
                "finished_at": now_utc(),
                "error": str(exc),
            },
        )
        append_jsonl(
            ctx.paths.controller_dir / "runner.log.jsonl",
            {
                "event": "detached_supervisor_error",
                "at": now_utc(),
                "pid": os.getpid(),
                "error": str(exc),
            },
        )
        print(f"ERROR: detached supervisor failed: {exc}", file=sys.stderr)
        return 2
    returncode = 0 if summary["runner_errors"] == 0 else 1
    write_supervisor_status(
        ctx.paths,
        {
            "status": "finished",
            "pid": os.getpid(),
            "finished_at": now_utc(),
            "returncode": returncode,
            "summary": str(ctx.paths.controller_dir / "summary.json"),
        },
    )
    append_jsonl(
        ctx.paths.controller_dir / "runner.log.jsonl",
        {
            "event": "detached_supervisor_finished",
            "at": now_utc(),
            "pid": os.getpid(),
            "returncode": returncode,
        },
    )
    return returncode


def load_experiment(
    project_dir: Path, experiment: str
) -> tuple[Paths, dict[str, Any] | None]:
    paths = paths_for(project_dir, experiment)
    manifest_path = paths.controller_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    return paths, manifest


def iter_statuses(paths: Paths) -> list[dict[str, Any]]:
    statuses = []
    for status_path in sorted(paths.capsules_dir.glob("run-*/output/status.json")):
        try:
            statuses.append(read_json(status_path))
        except Exception as exc:
            statuses.append(
                {
                    "run_id": status_path.parts[-3],
                    "status": "unreadable",
                    "error": str(exc),
                }
            )
    return statuses


def cmd_status(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    paths, manifest = load_experiment(project, args.experiment)
    if not paths.experiment_dir.exists():
        raise IARError(f"Experiment not found: {paths.experiment_dir}")
    statuses = iter_statuses(paths)
    supervisor = (
        read_json(supervisor_status_path(paths))
        if supervisor_status_path(paths).is_file()
        else None
    )
    summary_path = paths.controller_dir / "summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else None
    payload = {
        "experiment": args.experiment,
        "experiment_dir": str(paths.experiment_dir),
        "manifest": manifest,
        "supervisor": supervisor,
        "summary": summary,
        "runs": len(statuses),
        "completed": sum(1 for item in statuses if item.get("status") == "completed"),
        "failed": sum(1 for item in statuses if item.get("status") == "failed"),
        "runner_errors": sum(
            1 for item in statuses if item.get("status") == "runner-error"
        ),
        "statuses": [
            {
                "run_id": item.get("run_id"),
                "status": item.get("status"),
                "returncode": item.get("returncode"),
                "workspace": item.get("workspace"),
            }
            for item in statuses
        ],
    }
    print_json(payload)
    return 0


def cmd_tail(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    paths, _manifest = load_experiment(project, args.experiment)
    run_dir = paths.capsules_dir / args.run_id / "output"
    if not run_dir.is_dir():
        raise IARError(f"Run output not found: {run_dir}")
    target = run_dir / args.file
    if not target.is_file():
        raise IARError(f"Output file not found: {target}")
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[-args.lines :]:
        print(line)
    return 0


def copy_experiment(paths: Paths, dest: Path, include_env_cache: bool) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(paths.controller_dir, dest / "controller")
    capsules_dest = dest / "capsules"
    capsules_dest.mkdir()
    excludes = [] if include_env_cache else ["env", "cache"]
    for run in sorted(paths.capsules_dir.glob("run-*")):
        if run.is_dir():
            copytree_safe(run, capsules_dest / run.name, excludes=excludes)


def cmd_collect(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    paths, _manifest = load_experiment(project, args.experiment)
    if not paths.experiment_dir.exists():
        raise IARError(f"Experiment not found: {paths.experiment_dir}")
    dest = real(Path(args.dest))
    copy_experiment(paths, dest, args.include_env_cache)
    print_json(
        {
            "ok": True,
            "experiment": args.experiment,
            "dest": str(dest),
            "include_env_cache": args.include_env_cache,
        }
    )
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    project = require_dir(Path(args.project_dir), "project directory")
    paths, _manifest = load_experiment(project, args.experiment)
    if not paths.experiment_dir.exists():
        raise IARError(f"Experiment not found: {paths.experiment_dir}")
    if not args.yes:
        raise IARError("Pass --yes to remove an experiment.")
    shutil.rmtree(paths.experiment_dir)
    print_json({"ok": True, "removed": str(paths.experiment_dir)})
    return 0


def add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--project-dir", default=".", help="Project root to snapshot into each capsule."
    )
    parser.add_argument(
        "--experiment", default=None, help="Experiment id. Auto-generated when omitted."
    )
    parser.add_argument("--task-file", default=None, help="Task prompt file.")
    parser.add_argument("--task", default=None, help="Inline task prompt.")
    parser.add_argument(
        "--runs", type=int, default=1, help="Number of independent runs."
    )
    parser.add_argument("--parallel", type=int, default=1, help="Concurrent workers.")
    parser.add_argument(
        "--skill", action="append", default=[], help="Companion skill name. Repeatable."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "seatbelt", "bubblewrap", "folder-only"],
        default="auto",
    )
    parser.add_argument(
        "--allow-degraded", action="store_true", help="Allow folder-only/debug backend."
    )
    parser.add_argument(
        "--network",
        choices=["allow"],
        default="allow",
        help="Network policy. MVP supports allow.",
    )
    parser.add_argument(
        "--cluster-passthrough", choices=["auto", "on", "off"], default="auto"
    )
    parser.add_argument(
        "--git-mode",
        choices=["block", "host"],
        default="block",
        help="Block git in workers by default; use host to allow host git.",
    )
    parser.add_argument(
        "--ssh-mode", choices=["agent", "none", "files"], default="agent"
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to create per-run venvs.",
    )
    parser.add_argument(
        "--skip-venv",
        action="store_true",
        help="Do not create per-run Python overlay venvs.",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Additional workspace copy exclusion pattern.",
    )
    parser.add_argument(
        "--agent-command",
        default=None,
        help="Testing/debug command template. Supports {workspace}, {output}, {prompt_file}, {last_message}, {events}.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch repeated Claude Code workers in isolated local capsules."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser(
        "plan", help="Show intended experiment without creating capsules."
    )
    add_common_run_args(plan)
    plan.set_defaults(func=cmd_plan)

    preflight = sub.add_parser(
        "preflight", help="Check backend, task, skills, and leakage probe."
    )
    add_common_run_args(preflight)
    preflight.set_defaults(func=cmd_preflight)

    run = sub.add_parser("run", help="Create capsules and launch all runs.")
    add_common_run_args(run)
    run.add_argument(
        "--force", action="store_true", help="Overwrite existing experiment."
    )
    run.add_argument(
        "--detach",
        action="store_true",
        help="Return after a background supervisor confirms startup.",
    )
    run.add_argument(
        "--detach-start-timeout",
        type=float,
        default=DETACHED_START_TIMEOUT_SECONDS,
        help="Seconds to wait for the detached supervisor to start the first worker batch.",
    )
    run.set_defaults(func=cmd_run)

    supervise = sub.add_parser("_supervise", help=argparse.SUPPRESS)
    supervise.add_argument("--project-dir", required=True)
    supervise.add_argument("--experiment", required=True)
    supervise.add_argument("--config", required=True)
    supervise.set_defaults(func=cmd_supervise)

    status = sub.add_parser("status", help="Summarize raw run statuses.")
    status.add_argument("--project-dir", default=".")
    status.add_argument("--experiment", required=True)
    status.set_defaults(func=cmd_status)

    tail = sub.add_parser("tail", help="Tail a raw output file for one run.")
    tail.add_argument("--project-dir", default=".")
    tail.add_argument("--experiment", required=True)
    tail.add_argument("--run-id", required=True)
    tail.add_argument(
        "--file",
        default="stderr.log",
        choices=["stderr.log", "stdout.log", "events.jsonl", "last-message.md"],
    )
    tail.add_argument("--lines", type=int, default=80)
    tail.set_defaults(func=cmd_tail)

    collect = sub.add_parser(
        "collect", help="Copy raw experiment folders into a destination directory."
    )
    collect.add_argument("--project-dir", default=".")
    collect.add_argument("--experiment", required=True)
    collect.add_argument("--dest", required=True)
    collect.add_argument(
        "--include-env-cache",
        action="store_true",
        help="Include env/ and cache/ folders.",
    )
    collect.set_defaults(func=cmd_collect)

    clean = sub.add_parser("clean", help="Remove an experiment directory.")
    clean.add_argument("--project-dir", default=".")
    clean.add_argument("--experiment", required=True)
    clean.add_argument("--yes", action="store_true")
    clean.set_defaults(func=cmd_clean)

    return parser


def validate_args(args: argparse.Namespace) -> None:
    if hasattr(args, "runs") and args.runs < 1:
        raise IARError("--runs must be >= 1")
    if hasattr(args, "parallel") and args.parallel < 1:
        raise IARError("--parallel must be >= 1")
    if hasattr(args, "detach_start_timeout") and args.detach_start_timeout <= 0:
        raise IARError("--detach-start-timeout must be > 0")
    if hasattr(args, "experiment") and args.experiment:
        safe = slugify(args.experiment)
        if safe != args.experiment:
            raise IARError(
                f"--experiment must be lowercase/hyphen safe. Suggested: {safe}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
        return int(args.func(args))
    except IARError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
