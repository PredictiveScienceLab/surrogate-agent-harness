#!/usr/bin/env python3
"""Codex skill helper for running SLURM workflows via SSH.

The script is intentionally deterministic and config-driven so lab members can
change only profile config (SSH target + environment setup) and keep workflow
logic stable.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import datetime as dt
import fcntl
import importlib.util
import json
import os
import random
import re
import shlex
import subprocess
import sys
import sysconfig
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable

DEFAULT_CONFIG: dict[str, Any] = {
    "config_version": 2,
    "default_profile": "gautschi-cpu",
    "gpu_profile": "gautschi-gpu",
    "local_runs_dir": ".codex/cluster-runs",
    "routing": {
        "gpu_indicators": [
            "torch.cuda",
            "jax[cuda]",
            "tensorflow-gpu",
            "--device cuda",
            "--device gpu",
            "--gpus",
            "nvidia-smi",
            "cupy",
            "cuda",
        ],
        "auto_fallback_to_gpu_on_signatures": True,
        "gpu_required_error_signatures": [
            "no cuda gpus are available",
            "torch not compiled with cuda enabled",
            "cuda driver version is insufficient",
            "found no nvidia driver",
            "no gpu devices available",
            "jaxlib is built against cuda",
            "cuda error",
        ],
    },
    "execution": {
        "allow_custom_env_override": False,
        "discovery_cache": {
            "enabled": True,
            "ttl_seconds": 1800,
        },
        "transport": {
            "retry_enabled": True,
            "max_retries": 2,
            "base_delay_seconds": 1.0,
            "max_delay_seconds": 8.0,
            "jitter_seconds": 0.25,
            "timeout_seconds": 900,
        },
        "auto_package_repair": {
            "enabled": True,
            "max_repairs_per_run": 3,
            "preflight_max_rounds": 3,
            "preflight_timeout_seconds": 5400,
            "installer_order": ["conda", "pip"],
            "prefer_pip_modules": [],
            "prefer_pip_modules_by_accelerator": {
                "cpu": [],
                "gpu": ["jax", "jaxlib", "torch", "tensorflow"],
            },
            "conda_install_args": ["-y"],
            "conda_channels": [],
            "conda_channels_by_accelerator": {
                "cpu": [],
                "gpu": [],
            },
            "pip_install_args": ["--disable-pip-version-check", "--no-cache-dir", "--upgrade"],
            "enforce_accelerator_compatibility": True,
            "module_to_package": {
                "cv2": "opencv-python",
                "PIL": "Pillow",
                "sklearn": "scikit-learn",
                "yaml": "pyyaml",
                "torch": "torch",
            },
            "profile_overrides": {
                "gautschi-gpu": {
                    "module_to_package": {
                        "jax": "jax[cuda12]",
                        "jaxlib": "jax[cuda12]",
                    }
                },
                "gilbreth-gpu": {
                    "module_to_package": {
                        "jax": "jax[cuda12]",
                        "jaxlib": "jax[cuda12]",
                    }
                },
                "bell-gpu": {
                    "module_to_package": {
                        "jax": "jax[cuda12]",
                        "jaxlib": "jax[cuda12]",
                    }
                }
            },
        },
    },
    "profiles": {
        "gautschi-cpu": {
            "ssh_target": "username@gautschi.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/gautschi/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module load external",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.12.5",
            ],
            "slurm_defaults": {
                "partition": "cpu",
                "account": "your-cpu-account",
                "time": "01:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 4,
                "mem": "8G",
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
        "gautschi-gpu": {
            "ssh_target": "username@gautschi.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/gautschi/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module load modtree/gpu",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.12.5",
                "unset LD_LIBRARY_PATH",
            ],
            "slurm_defaults": {
                "partition": "ai",
                "account": "your-gpu-account",
                "qos": "normal",
                "time": "02:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 14,
                "mem": "16G",
                "gpus_per_node": 1,
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
        "gilbreth-cpu": {
            "ssh_target": "username@gilbreth.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/gilbreth/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module load external",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.12.5",
            ],
            "slurm_defaults": {
                "partition": "a100-40gb",
                "account": "your-gilbreth-account",
                "qos": "normal",
                "time": "02:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 4,
                "mem": "50G",
                "gres": "gpu:1",
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
        "gilbreth-gpu": {
            "ssh_target": "username@gilbreth.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/gilbreth/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.12.5",
            ],
            "slurm_defaults": {
                "partition": "a100-40gb",
                "account": "your-gilbreth-account",
                "qos": "normal",
                "time": "02:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 4,
                "mem": "50G",
                "gres": "gpu:1",
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
        "bell-cpu": {
            "ssh_target": "username@bell.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/bell/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module load modtree/cpu",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.8.5",
            ],
            "slurm_defaults": {
                "partition": "cpu",
                "account": "your-bell-account",
                "time": "01:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 5,
                "mem": "8G",
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
        "bell-gpu": {
            "ssh_target": "username@bell.rcac.purdue.edu",
            "ssh_options": [],
            "remote_root": "/scratch/bell/$USER/codex-runs",
            "scheduler": "slurm",
            "login_shell": True,
            "python_command": "python3",
            "submit_args": [],
            "module_init_scripts": [
                "/etc/profile",
                "/etc/profile.d/modules.sh",
                "/usr/share/lmod/lmod/init/bash",
                "/usr/share/Modules/init/bash",
            ],
            "setup_commands": [
                "module --force purge",
                "module load modtree/cpu",
                "module use $HOME/privatemodules",
                "module load conda-env/mypackages-py3.8.5",
            ],
            "slurm_defaults": {
                "partition": "gpu",
                "account": "your-bell-account",
                "qos": "normal",
                "time": "02:00:00",
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 64,
                "mem": "128G",
                "gpus_per_node": 1,
                "output": "slurm-%j.out",
                "error": "slurm-%j.err",
                "modules": [],
            },
        },
    },
}

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "cluster-slurm" / "config.json"
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "cluster-slurm" / "discovery-cache.json"
SETUP_COMMAND_HINT = "python3 ~/.codex/skills/cluster-slurm/scripts/cluster_slurm.py setup"

ERROR_CODES: dict[str, str] = {
    "config_invalid": "CONFIG_INVALID",
    "config_missing": "CONFIG_MISSING",
    "profile_missing": "PROFILE_MISSING",
    "profile_not_configured": "PROFILE_NOT_CONFIGURED",
    "transport_failure": "TRANSPORT_FAILURE",
    "submit_validation_failed": "SUBMIT_VALIDATION_FAILED",
    "package_repair_failed": "PACKAGE_REPAIR_FAILED",
    "run_state_locked": "RUN_STATE_LOCKED",
    "policy_violation": "POLICY_VIOLATION",
    "command_failed": "COMMAND_FAILED",
    "cluster_error": "CLUSTER_ERROR",
}

TERMINAL_STATES = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}

BOOTSTRAP_PATTERNS = [
    re.compile(r"^\s*(module|ml)\b", re.IGNORECASE),
]

ADHOC_ENV_PATTERNS = [
    re.compile(r"^\s*source\s+activate\b", re.IGNORECASE),
    re.compile(r"^\s*(?:conda|mamba|micromamba)\s+activate\b", re.IGNORECASE),
    re.compile(r"^\s*(?:conda|mamba|micromamba)\s+create\b", re.IGNORECASE),
    re.compile(r"^\s*(?:python(?:\d+(?:\.\d+)?)?)\s+-m\s+venv\b", re.IGNORECASE),
    re.compile(r"^\s*uv\s+venv\b", re.IGNORECASE),
    re.compile(r"^\s*virtualenv\b", re.IGNORECASE),
    re.compile(r"^\s*source\s+.+/bin/activate(?:\s|$)", re.IGNORECASE),
    re.compile(r"^\s*eval\s+[\"']?\$\(\s*conda\s+shell\.", re.IGNORECASE),
]

PLACEHOLDER_SSH_TARGETS = {
    "username@gautschi.rcac.purdue.edu",
    "username@gilbreth.rcac.purdue.edu",
    "username@bell.rcac.purdue.edu",
}
PLACEHOLDER_ACCOUNT_PREFIXES = (
    "your-",
    "<your-",
)

CUSTOM_CPU_EXAMPLE = [
    "module --force purge",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.12.5",
]

CUSTOM_GPU_EXAMPLE = [
    "module --force purge",
    "module load modtree/gpu",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.12.5",
    "unset LD_LIBRARY_PATH",
]

CUSTOM_CPU_EXAMPLE_GILBRETH = [
    "module --force purge",
    "module load external",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.12.5",
]

CUSTOM_GPU_EXAMPLE_GILBRETH = [
    "module --force purge",
    "module load external",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.12.5",
]

CUSTOM_CPU_EXAMPLE_BELL = [
    "module --force purge",
    "module load modtree/cpu",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.8.5",
]

CUSTOM_GPU_EXAMPLE_BELL = [
    "module --force purge",
    "module load modtree/cpu",
    "module use $HOME/privatemodules",
    "module load conda-env/mypackages-py3.8.5",
]

GILBRETH_PARTITION_PREFERENCE = [
    "a100-40gb",
    "a100-80gb",
    "a30",
    "a10",
    "v100",
    "h100",
]

GILBRETH_GPU_PARTITIONS = {
    "a10",
    "a30",
    "a100-40gb",
    "a100-80gb",
    "v100",
    "h100",
    "training",
}

GILBRETH_GPU_PROBE_MEM = "50G"

GAUTSCHI_GPU_PARTITIONS = {
    "ai",
}

GAUTSCHI_GPU_CPUS_PER_GPU = {
    "ai": 14,
}

BELL_PARTITION_PREFERENCE = [
    "gpu",
    "multigpu",
]

BELL_GPU_PARTITIONS = {
    "gpu",
    "multigpu",
}

BELL_GPU_CPUS_PER_GPU = {
    "gpu": 64,
    "multigpu": 16,
}

CLUSTER_SETUP_PRESETS: dict[str, dict[str, Any]] = {
    "gautschi": {
        "display_name": "Gautschi",
        "ssh_example": "username@gautschi.rcac.purdue.edu",
        "cpu_profile": "gautschi-cpu",
        "gpu_profile": "gautschi-gpu",
        "custom_cpu_example": CUSTOM_CPU_EXAMPLE,
        "custom_gpu_example": CUSTOM_GPU_EXAMPLE,
        "discover_gpu_partition": False,
        "allow_shared_accounts": False,
        "bootstrap_gpu_modtree": True,
        "bootstrap_gpu_unset_ld_library_path": True,
    },
    "gilbreth": {
        "display_name": "Gilbreth",
        "ssh_example": "username@gilbreth.rcac.purdue.edu",
        "cpu_profile": "gilbreth-cpu",
        "gpu_profile": "gilbreth-gpu",
        "custom_cpu_example": CUSTOM_CPU_EXAMPLE_GILBRETH,
        "custom_gpu_example": CUSTOM_GPU_EXAMPLE_GILBRETH,
        "discover_gpu_partition": True,
        "allow_shared_accounts": True,
        "bootstrap_gpu_modtree": False,
        "bootstrap_gpu_unset_ld_library_path": False,
    },
    "bell": {
        "display_name": "Bell",
        "ssh_example": "username@bell.rcac.purdue.edu",
        "cpu_profile": "bell-cpu",
        "gpu_profile": "bell-gpu",
        "custom_cpu_example": CUSTOM_CPU_EXAMPLE_BELL,
        "custom_gpu_example": CUSTOM_GPU_EXAMPLE_BELL,
        "discover_gpu_partition": True,
        "allow_shared_accounts": True,
        "gpu_partition_preference": BELL_PARTITION_PREFERENCE,
        "bootstrap_gpu_modtree": False,
        "bootstrap_gpu_unset_ld_library_path": False,
    },
}

CUSTOM_SETUP_NOOP_PATTERNS = [
    re.compile(r"^\s*module\s+(?:--force\s+)?purge\s*$", re.IGNORECASE),
    re.compile(r"^\s*module\s+load\s+external(?:\s|$)", re.IGNORECASE),
    re.compile(r"^\s*module\s+load\s+modtree/gpu(?:\s|$)", re.IGNORECASE),
    re.compile(r"^\s*unset\s+LD_LIBRARY_PATH\s*$", re.IGNORECASE),
]

CUSTOM_SETUP_ENV_PATTERNS = [
    re.compile(r"^\s*(?:module|ml)\s+(?:use|load|restore|swap)\b", re.IGNORECASE),
    re.compile(r"^\s*(?:conda|mamba|micromamba)\s+activate\b", re.IGNORECASE),
    re.compile(r"^\s*source\s+activate\b", re.IGNORECASE),
    re.compile(r"^\s*source\s+.+/bin/activate(?:\s|$)", re.IGNORECASE),
    re.compile(r"^\s*source\s+\S+", re.IGNORECASE),
    re.compile(r"^\s*export\s+PATH=", re.IGNORECASE),
    re.compile(r"^\s*PATH=.*\$PATH", re.IGNORECASE),
]

MISSING_MODULE_PATTERNS = [
    re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]"),
    re.compile(r"ImportError:\s+No module named ['\"]([^'\"]+)['\"]"),
    re.compile(r"No module named ['\"]([^'\"]+)['\"]"),
]

TRANSIENT_TRANSPORT_PATTERNS = [
    re.compile(r"connection reset", re.IGNORECASE),
    re.compile(r"connection timed out", re.IGNORECASE),
    re.compile(r"temporarily unavailable", re.IGNORECASE),
    re.compile(r"broken pipe", re.IGNORECASE),
    re.compile(r"network is unreachable", re.IGNORECASE),
    re.compile(r"could not resolve hostname", re.IGNORECASE),
]

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
SCRIPT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")

IMPORT_MODULE_PATTERN = re.compile(r"(?:^|[;\n])\s*import\s+([a-zA-Z0-9_.,\s]+)")
FROM_IMPORT_MODULE_PATTERN = re.compile(r"(?:^|[;\n])\s*from\s+([a-zA-Z0-9_.]+)\s+import\s+")
REPAIR_RESULT_PREFIX = "CLUSTER_SLURM_REPAIR_JSON:"


def is_stdlib_module(module: str) -> bool:
    token = str(module).strip().split(".", 1)[0]
    if not token:
        return False
    if token in sys.builtin_module_names:
        return True
    if hasattr(sys, "stdlib_module_names") and token in getattr(sys, "stdlib_module_names"):
        return True
    try:
        spec = importlib.util.find_spec(token)
    except Exception:
        return False
    if spec is None:
        return False
    origin = str(getattr(spec, "origin", "") or "")
    if not origin or origin in {"built-in", "frozen"}:
        return True
    if "site-packages" in origin or "dist-packages" in origin:
        return False
    stdlib_paths = [
        str(sysconfig.get_paths().get("stdlib") or ""),
        str(sysconfig.get_paths().get("platstdlib") or ""),
    ]
    return any(path and origin.startswith(path) for path in stdlib_paths)


class ClusterError(RuntimeError):
    """Domain error."""

    def __init__(self, message: str, *, code: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code or ERROR_CODES["cluster_error"]
        self.details = details or {}


class ShellError(ClusterError):
    """Raised when a shell command fails."""

    def __init__(self, message: str, command: list[str], returncode: int, stdout: str, stderr: str):
        super().__init__(
            message,
            code=ERROR_CODES["command_failed"],
            details={"command": command, "returncode": returncode},
        )
        self.command = command
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_config_path(path: Path | None) -> Path:
    if path is not None:
        return path
    env = os.environ.get("CLUSTER_SLURM_CONFIG", "").strip()
    return Path(env).expanduser() if env else DEFAULT_CONFIG_PATH


def resolve_cache_path(path: Path | None) -> Path:
    cfg_path = resolve_config_path(path)
    return cfg_path.parent / "discovery-cache.json" if cfg_path else DEFAULT_CACHE_PATH


def migrate_config(payload: dict[str, Any]) -> dict[str, Any]:
    raw_version = payload.get("config_version")
    try:
        version = int(raw_version)
    except (TypeError, ValueError):
        version = 1

    migrated = copy.deepcopy(payload)

    if version < 2:
        execution = migrated.setdefault("execution", {})
        if isinstance(execution, dict):
            execution.setdefault(
                "discovery_cache",
                {
                    "enabled": True,
                    "ttl_seconds": 1800,
                },
            )
            execution.setdefault(
                "transport",
                {
                    "retry_enabled": True,
                    "max_retries": 2,
                    "base_delay_seconds": 1.0,
                    "max_delay_seconds": 8.0,
                    "jitter_seconds": 0.25,
                    "timeout_seconds": 900,
                },
            )
        migrated["config_version"] = 2

    return migrated


def validate_config(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg.get("profiles"), dict):
        raise ClusterError(
            "Config 'profiles' must be a JSON object.",
            code=ERROR_CODES["config_invalid"],
        )
    execution = cfg.get("execution")
    if execution is not None and not isinstance(execution, dict):
        raise ClusterError(
            "Config 'execution' must be a JSON object.",
            code=ERROR_CODES["config_invalid"],
        )
    if not isinstance(cfg.get("config_version"), int):
        raise ClusterError(
            "Config 'config_version' must be an integer.",
            code=ERROR_CODES["config_invalid"],
        )


def load_discovery_cache(path: Path | None) -> dict[str, Any]:
    cache_path = resolve_cache_path(path)
    if not cache_path.exists():
        return {}
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def save_discovery_cache(path: Path | None, payload: dict[str, Any]) -> None:
    cache_path = resolve_cache_path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def discovery_cache_is_enabled(cfg: dict[str, Any]) -> bool:
    execution = cfg.get("execution") if isinstance(cfg.get("execution"), dict) else {}
    cache_cfg = execution.get("discovery_cache") if isinstance(execution.get("discovery_cache"), dict) else {}
    return bool(cache_cfg.get("enabled", True))


def discovery_cache_ttl_seconds(cfg: dict[str, Any]) -> int:
    execution = cfg.get("execution") if isinstance(cfg.get("execution"), dict) else {}
    cache_cfg = execution.get("discovery_cache") if isinstance(execution.get("discovery_cache"), dict) else {}
    try:
        ttl = int(cache_cfg.get("ttl_seconds", 1800))
    except (TypeError, ValueError):
        ttl = 1800
    return max(60, ttl)


def cache_get_discovery(cfg: dict[str, Any], config_path: Path | None, key: str) -> dict[str, Any] | None:
    if not discovery_cache_is_enabled(cfg):
        return None
    cache = load_discovery_cache(config_path)
    entry = cache.get(key)
    if not isinstance(entry, dict):
        return None
    created_at = str(entry.get("created_at") or "")
    try:
        created = dt.datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except Exception:
        return None
    age = (dt.datetime.now(dt.timezone.utc) - created).total_seconds()
    if age > discovery_cache_ttl_seconds(cfg):
        return None
    value = entry.get("value")
    return value if isinstance(value, dict) else None


def cache_put_discovery(cfg: dict[str, Any], config_path: Path | None, key: str, value: dict[str, Any]) -> None:
    if not discovery_cache_is_enabled(cfg):
        return
    cache = load_discovery_cache(config_path)
    cache[key] = {"created_at": now_utc(), "value": value}
    # Keep cache bounded.
    if len(cache) > 200:
        ordered = sorted(
            cache.items(),
            key=lambda item: str((item[1] if isinstance(item[1], dict) else {}).get("created_at", "")),
        )
        cache = dict(ordered[-200:])
    save_discovery_cache(config_path, cache)


def load_config(path: Path | None) -> tuple[dict[str, Any], Path | None]:
    cfg_path = resolve_config_path(path)

    if cfg_path.exists():
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ClusterError(
                f"Config at {cfg_path} must be a JSON object",
                code=ERROR_CODES["config_invalid"],
            )
        migrated = migrate_config(payload)
        if migrated != payload:
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(migrated, indent=2) + "\n", encoding="utf-8")
        cfg = _deep_merge(DEFAULT_CONFIG, migrated)
        validate_config(cfg)
        return cfg, cfg_path

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    validate_config(cfg)
    return cfg, None


def write_default_config(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sanitize_run_prefix(value: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().lower()).strip("-")
    return token or "run"


def generate_run_id(prefix: str) -> str:
    return f"{sanitize_run_prefix(prefix)}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"


def ssh_target_user(ssh_target: str) -> str:
    token = ssh_target.strip()
    if not token:
        return ""
    if "@" in token:
        user, _host = token.split("@", 1)
        return user.strip()
    return ""


def is_placeholder_ssh_target(value: str) -> bool:
    target = value.strip().lower()
    return not target or target in PLACEHOLDER_SSH_TARGETS or target.startswith("username@")


def is_placeholder_account(value: str) -> bool:
    account = value.strip().lower()
    if not account:
        return True
    return any(account.startswith(prefix) for prefix in PLACEHOLDER_ACCOUNT_PREFIXES)


def profile_setup_issues(profile: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    ssh_target = str(profile.get("ssh_target", "")).strip()
    if is_placeholder_ssh_target(ssh_target):
        issues.append("ssh_target")

    slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
    account = str(slurm_defaults.get("account", "")).strip()
    if is_placeholder_account(account):
        issues.append("slurm_defaults.account")

    return issues


def normalize_remote_root(raw: str, profile: dict[str, Any]) -> str:
    root = raw.strip().rstrip("/")
    remote_user = ssh_target_user(str(profile.get("ssh_target", "")))
    if remote_user:
        root = re.sub(r"\$\{USER\}|\$USER", remote_user, root)
    return root


def is_transient_transport_failure(returncode: int, stdout: str, stderr: str) -> bool:
    if returncode == 255:
        return True
    merged = "\n".join([stdout or "", stderr or ""])
    return any(pattern.search(merged) for pattern in TRANSIENT_TRANSPORT_PATTERNS)


def shell(
    command: list[str],
    *,
    check: bool = True,
    cwd: Path | None = None,
    timeout: int | None = None,
    max_retries: int = 0,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 8.0,
    jitter_seconds: float = 0.25,
    retry_on: Callable[[int, str, str], bool] | None = None,
) -> subprocess.CompletedProcess[str]:
    retries = max(0, int(max_retries))
    delay = max(0.1, float(base_delay_seconds))
    attempt = 0
    last_proc: subprocess.CompletedProcess[str] | None = None
    while True:
        attempt += 1
        proc = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            cwd=str(cwd) if cwd else None,
            timeout=timeout,
        )
        last_proc = proc
        if proc.returncode == 0 or attempt > retries + 1:
            break
        should_retry = bool(retry_on(proc.returncode, proc.stdout, proc.stderr)) if retry_on else False
        if not should_retry:
            break
        sleep_seconds = min(max_delay_seconds, delay)
        sleep_seconds += random.uniform(0.0, max(0.0, jitter_seconds))
        time.sleep(sleep_seconds)
        delay = min(max_delay_seconds, delay * 2.0)
    assert last_proc is not None
    if check and last_proc.returncode != 0:
        raise ShellError(
            f"Command failed ({last_proc.returncode}): {' '.join(shlex.quote(x) for x in command)}",
            command,
            last_proc.returncode,
            last_proc.stdout,
            last_proc.stderr,
        )
    return last_proc


def ensure_profile(cfg: dict[str, Any], profile_id: str, *, require_configured: bool = True) -> dict[str, Any]:
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict):
        raise ClusterError("Config 'profiles' must be an object", code=ERROR_CODES["config_invalid"])
    profile = profiles.get(profile_id)
    if not isinstance(profile, dict):
        raise ClusterError(f"Unknown profile: {profile_id}", code=ERROR_CODES["profile_missing"])
    if str(profile.get("scheduler", "slurm")).strip() != "slurm":
        raise ClusterError(f"Profile {profile_id} scheduler must be 'slurm'", code=ERROR_CODES["profile_missing"])
    if not str(profile.get("ssh_target", "")).strip():
        raise ClusterError(f"Profile {profile_id} missing ssh_target", code=ERROR_CODES["profile_missing"])
    remote_root = str(profile.get("remote_root", "")).strip()
    if not remote_root:
        raise ClusterError(f"Profile {profile_id} missing remote_root", code=ERROR_CODES["profile_missing"])
    if "openclaw-runs" in remote_root:
        raise ClusterError(
            f"Profile {profile_id} remote_root uses legacy path '{remote_root}'. "
            "Use '/scratch/gautschi/$USER/codex-runs' (or another codex-* path) instead."
            ,
            code=ERROR_CODES["config_invalid"],
        )
    slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
    account = str(slurm_defaults.get("account", "")).strip()
    if not account:
        raise ClusterError(
            f"Profile {profile_id} missing slurm_defaults.account (set your SLURM account, e.g. account-cpu or account-c)",
            code=ERROR_CODES["profile_not_configured"],
        )
    if require_configured:
        issues = profile_setup_issues(profile)
        if issues:
            raise ClusterError(
                f"Profile {profile_id} is not configured ({', '.join(issues)}). "
                f"Run `{SETUP_COMMAND_HINT}` once, then retry. "
                "Provide values during setup. "
                "Do not probe ~/.ssh/config, environment variables, old run ledgers, or workspace files to infer credentials/accounts."
                ,
                code=ERROR_CODES["profile_not_configured"],
                details={"issues": issues, "profile_id": profile_id},
            )
    return profile


def resolve_profile(cfg: dict[str, Any], profile_override: str | None, workload: str, commands: list[str]) -> tuple[str, dict[str, Any], str]:
    if profile_override:
        profile_id = profile_override
        selected_by = "explicit"
        return profile_id, ensure_profile(cfg, profile_id), selected_by

    profile_id = str(cfg.get("default_profile") or "gautschi-cpu").strip() or "gautschi-cpu"
    selected_by = "routing.default_profile"

    routing = cfg.get("routing") if isinstance(cfg.get("routing"), dict) else {}
    gpu_profile = str(cfg.get("gpu_profile") or routing.get("gpu_profile") or "").strip()
    gpu_indicators = routing.get("gpu_indicators")
    if not isinstance(gpu_indicators, list):
        gpu_indicators = DEFAULT_CONFIG["routing"]["gpu_indicators"]

    if gpu_profile:
        haystack = "\n".join([workload, *commands]).lower()
        for indicator in gpu_indicators:
            token = str(indicator).strip().lower()
            if token and token in haystack:
                profile_id = gpu_profile
                selected_by = f"routing.gpu_indicators:{token}"
                break

    return profile_id, ensure_profile(cfg, profile_id), selected_by


def transport_policy(profile: dict[str, Any]) -> dict[str, Any]:
    defaults = DEFAULT_CONFIG["execution"]["transport"]
    profile_cfg = profile.get("transport") if isinstance(profile.get("transport"), dict) else {}
    merged = _deep_merge(defaults, profile_cfg)
    return {
        "retry_enabled": bool(merged.get("retry_enabled", True)),
        "max_retries": max(0, int(merged.get("max_retries", 2))),
        "base_delay_seconds": max(0.1, float(merged.get("base_delay_seconds", 1.0))),
        "max_delay_seconds": max(0.1, float(merged.get("max_delay_seconds", 8.0))),
        "jitter_seconds": max(0.0, float(merged.get("jitter_seconds", 0.25))),
        "timeout_seconds": max(30, int(merged.get("timeout_seconds", 900))),
    }


def transport_ssh_options(profile: dict[str, Any]) -> list[str]:
    """Profile ssh_options plus a sandbox-safe known-hosts default.

    Inside an iar capsule, ssh resolves `~` via the passwd database (the REAL
    home), whose ~/.ssh/known_hosts the capsule seatbelt cannot read —
    hostkeys_foreach fails and every ssh/scp dies with "Host key verification
    failed". 30/36 phase-4 PDE runs hit this and each re-derived the same
    override by hand (and fell off this ledger in the process). Pointing
    UserKnownHostsFile at $HOME (the ENV home, which iar rebinds to the
    capsule home holding a provisioned known_hosts) fixes the capsule and is
    a no-op on the host, where $HOME and the passwd home coincide. A profile
    that sets its own UserKnownHostsFile wins unchanged.
    """
    raw = profile.get("ssh_options", [])
    options = [str(x).strip() for x in raw if str(x).strip()]
    if not any("UserKnownHostsFile" in opt for opt in options):
        home = os.environ.get("HOME", str(Path.home()))
        options += ["-o", f"UserKnownHostsFile={home}/.ssh/known_hosts"]
    return options


def ssh_exec(
    profile: dict[str, Any],
    command: str,
    *,
    check: bool = True,
    timeout_seconds: int | None = None,
    max_retries: int | None = None,
) -> subprocess.CompletedProcess[str]:
    ssh_target = str(profile.get("ssh_target", "")).strip()
    options = transport_ssh_options(profile)
    login_shell = bool(profile.get("login_shell", False))
    transport = transport_policy(profile)
    remote_command = f"bash -lc {shlex.quote(command)}" if login_shell else command
    return shell(
        ["ssh", *options, ssh_target, remote_command],
        check=check,
        timeout=int(timeout_seconds) if timeout_seconds is not None else transport["timeout_seconds"],
        max_retries=int(max_retries) if max_retries is not None else (transport["max_retries"] if transport["retry_enabled"] else 0),
        base_delay_seconds=transport["base_delay_seconds"],
        max_delay_seconds=transport["max_delay_seconds"],
        jitter_seconds=transport["jitter_seconds"],
        retry_on=is_transient_transport_failure,
    )


def scp_upload(profile: dict[str, Any], local_path: Path, remote_path: str) -> None:
    ssh_target = str(profile.get("ssh_target", "")).strip()
    options = transport_ssh_options(profile)
    transport = transport_policy(profile)
    cmd = ["scp", *options]
    if local_path.is_dir():
        cmd.append("-r")
    cmd.extend([str(local_path), f"{ssh_target}:{remote_path}"])
    shell(
        cmd,
        timeout=transport["timeout_seconds"],
        max_retries=transport["max_retries"] if transport["retry_enabled"] else 0,
        base_delay_seconds=transport["base_delay_seconds"],
        max_delay_seconds=transport["max_delay_seconds"],
        jitter_seconds=transport["jitter_seconds"],
        retry_on=is_transient_transport_failure,
    )


def scp_download(profile: dict[str, Any], remote_path: str, local_path: Path) -> None:
    ssh_target = str(profile.get("ssh_target", "")).strip()
    options = transport_ssh_options(profile)
    transport = transport_policy(profile)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    shell(
        ["scp", *options, "-r", f"{ssh_target}:{remote_path}", str(local_path)],
        timeout=transport["timeout_seconds"],
        max_retries=transport["max_retries"] if transport["retry_enabled"] else 0,
        base_delay_seconds=transport["base_delay_seconds"],
        max_delay_seconds=transport["max_delay_seconds"],
        jitter_seconds=transport["jitter_seconds"],
        retry_on=is_transient_transport_failure,
    )


def runs_root(cfg: dict[str, Any], cwd: Path) -> Path:
    raw = str(cfg.get("local_runs_dir", ".codex/cluster-runs")).strip()
    path = Path(os.path.expandvars(raw)).expanduser()
    if not path.is_absolute():
        path = (cwd / path).resolve()
    return path


def run_dir(cfg: dict[str, Any], cwd: Path, run_id: str) -> Path:
    return runs_root(cfg, cwd) / run_id


def run_file(cfg: dict[str, Any], cwd: Path, run_id: str) -> Path:
    return run_dir(cfg, cwd, run_id) / "run.json"


def validate_run_id(value: str) -> str:
    run_id = str(value or "").strip()
    if not run_id or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ClusterError(
            f"Invalid run id: {value!r}. Allowed characters: letters, numbers, '.', '_', '-'.",
            code=ERROR_CODES["config_invalid"],
        )
    return run_id


def validate_script_name(value: str) -> str:
    script_name = str(value or "").strip()
    if not script_name or not SCRIPT_NAME_PATTERN.fullmatch(script_name) or script_name.startswith("/"):
        raise ClusterError(
            f"Invalid script name: {value!r}. Use a relative path with letters, numbers, '.', '_', '-', '/'.",
            code=ERROR_CODES["config_invalid"],
        )
    if ".." in PurePosixPath(script_name).parts:
        raise ClusterError(
            f"Invalid script name: {value!r}. Parent traversals are not allowed.",
            code=ERROR_CODES["config_invalid"],
        )
    return script_name


@contextlib.contextmanager
def run_lock(cfg: dict[str, Any], cwd: Path, run_id: str):
    lock_path = run_dir(cfg, cwd, run_id) / ".run.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except Exception as error:
            raise ClusterError(
                f"Unable to lock run state for {run_id}: {error}",
                code=ERROR_CODES["run_state_locked"],
            ) from error
        yield


def save_run(cfg: dict[str, Any], cwd: Path, run: dict[str, Any]) -> None:
    run_id = validate_run_id(str(run.get("run_id", "")).strip())
    directory = run_dir(cfg, cwd, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(cfg, cwd, run_id):
        run["updated_at"] = now_utc()
        target = run_file(cfg, cwd, run_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)


def load_run(cfg: dict[str, Any], cwd: Path, run_id: str) -> dict[str, Any]:
    run_id = validate_run_id(run_id)
    metadata = run_file(cfg, cwd, run_id)
    if not metadata.exists():
        raise ClusterError(f"Run metadata not found: {metadata}", code=ERROR_CODES["config_missing"])
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ClusterError(f"Invalid run metadata format: {metadata}", code=ERROR_CODES["config_invalid"])
    return payload


def append_run_event(cfg: dict[str, Any], cwd: Path, run_id: str, event: str, details: dict[str, Any] | None = None) -> None:
    rid = validate_run_id(run_id)
    directory = run_dir(cfg, cwd, rid)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "at": now_utc(),
        "event": str(event).strip(),
        "details": details or {},
    }
    events_file = directory / "events.jsonl"
    with run_lock(cfg, cwd, rid):
        with events_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def parse_key_values(entries: list[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for entry in entries:
        if "=" not in entry:
            raise ClusterError(f"Invalid key=value: {entry}", code=ERROR_CODES["config_invalid"])
        key, value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ClusterError(f"Invalid key in key=value: {entry}", code=ERROR_CODES["config_invalid"])
        token = value.strip()
        if "\n" in token or "\r" in token:
            raise ClusterError(
                f"Header override must be single-line key=value: {entry}",
                code=ERROR_CODES["config_invalid"],
            )
        payload[key] = token
    return payload


def validate_submit_args(submit_args: list[str]) -> list[str]:
    validated: list[str] = []
    for item in submit_args:
        token = str(item or "").strip()
        if not token:
            continue
        if "\n" in token or "\r" in token:
            raise ClusterError(
                f"Invalid submit arg (multi-line value not allowed): {item!r}",
                code=ERROR_CODES["config_invalid"],
            )
        validated.append(token)
    return validated


def detect_pattern(commands: list[str], patterns: list[re.Pattern[str]]) -> str | None:
    for command in commands:
        for line in command.splitlines():
            token = line.strip()
            if not token:
                continue
            for pattern in patterns:
                if pattern.search(token):
                    return token
    return None


def enforce_env_policy(
    cfg: dict[str, Any],
    commands: list[str],
    allow_env_override: bool,
    setup_commands_override: list[str],
    modules_override: list[str],
) -> None:
    execution = cfg.get("execution") if isinstance(cfg.get("execution"), dict) else {}
    global_override = bool(execution.get("allow_custom_env_override", False))
    allow_override = allow_env_override and global_override

    bootstrap_hit = detect_pattern(commands, BOOTSTRAP_PATTERNS)
    if bootstrap_hit and not allow_override:
        raise ClusterError(
            "Inline module/bootstrap command blocked by policy. Keep module commands in profile setup_commands. "
            f"Offending line: {bootstrap_hit}"
        )

    adhoc_hit = detect_pattern(commands, ADHOC_ENV_PATTERNS)
    if adhoc_hit and not allow_override:
        raise ClusterError(
            "Ad-hoc env creation/activation blocked by policy. "
            "Use profile environment, or explicitly enable env override mode. "
            f"Offending line: {adhoc_hit}"
        )

    if (setup_commands_override or modules_override) and not allow_override:
        raise ClusterError(
            "setup-command/module overrides are blocked by policy. Configure these in profile defaults instead."
        )


def merge_header(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(defaults)
    for key, value in overrides.items():
        result[key] = value

    if result.get("gpus") is not None and result.get("gpus_per_node") is not None:
        raise ClusterError("Header cannot set both gpus and gpus_per_node")
    return result


def header_has_gpu_request(header: dict[str, Any]) -> bool:
    for key in ("gpus", "gpus_per_node", "gres"):
        value = header.get(key)
        token = str(value).strip() if value is not None else ""
        if token:
            return True
    return False


def parse_positive_int(value: Any) -> int | None:
    token = str(value).strip() if value is not None else ""
    if not token:
        return None
    try:
        parsed = int(float(token))
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


def parse_requested_gpu_count(header: dict[str, Any]) -> int:
    for key in ("gpus_per_node", "gpus"):
        parsed = parse_positive_int(header.get(key))
        if parsed is not None:
            return parsed

    gres = str(header.get("gres", "")).strip().lower()
    if not gres:
        return 0
    matches = re.findall(r"gpu(?::[^:,=]+)?:(\d+)", gres)
    if matches:
        parsed = [int(token) for token in matches if token.isdigit()]
        if parsed:
            return max(parsed)
    if re.search(r"\bgpu\b", gres):
        return 1
    return 0


def parse_scaled_cpu_requirement(output: str) -> int | None:
    match = re.search(r"Scaling CPUs to\s+(\d+)\s+to satisfy", str(output), flags=re.IGNORECASE)
    if not match:
        return None
    try:
        value = int(match.group(1))
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return value


def partition_requires_gpu_request(partition: str) -> bool:
    token = str(partition).strip().lower()
    if not token:
        return False
    return token in GILBRETH_GPU_PARTITIONS or token in BELL_GPU_PARTITIONS or token in GAUTSCHI_GPU_PARTITIONS


def apply_partition_gpu_cpu_ratio_requirements(header: dict[str, Any], partition: str) -> dict[str, Any]:
    merged = dict(header)
    token = str(partition).strip().lower()
    required_cpus_per_gpu = BELL_GPU_CPUS_PER_GPU.get(token)
    if required_cpus_per_gpu is None:
        required_cpus_per_gpu = GAUTSCHI_GPU_CPUS_PER_GPU.get(token)
    if required_cpus_per_gpu is None:
        return merged
    requested_gpu_count = parse_requested_gpu_count(merged)
    if requested_gpu_count <= 0 and header_has_gpu_request(merged):
        requested_gpu_count = 1
    if requested_gpu_count <= 0:
        return merged

    required_cpus = requested_gpu_count * required_cpus_per_gpu
    current_cpus = parse_positive_int(merged.get("cpus_per_task"))
    if current_cpus is None or current_cpus < required_cpus:
        merged["cpus_per_task"] = required_cpus
    return merged


# Email notifications are ALWAYS on. Every job rendered through this skill — including
# jobs dispatched from inside isolated-agent-runs (iar) capsules — emails this address
# on BEGIN/END/FAIL unless the caller explicitly overrode mail_user via --header.
DEFAULT_MAIL_USER = "your-username@example.edu"
DEFAULT_MAIL_TYPE = "BEGIN,END,FAIL"


def apply_mail_defaults(header: dict[str, Any]) -> dict[str, Any]:
    """Force SLURM email notifications on unless explicitly set by the caller."""
    merged = dict(header)
    if not str(merged.get("mail_user", "") or "").strip():
        merged["mail_user"] = DEFAULT_MAIL_USER
    if not str(merged.get("mail_type", "") or "").strip():
        merged["mail_type"] = DEFAULT_MAIL_TYPE
    return merged


def apply_cluster_header_requirements(profile_id: str, header: dict[str, Any]) -> dict[str, Any]:
    merged = dict(header)
    pid = str(profile_id).strip().lower()
    partition = str(merged.get("partition", "")).strip().lower()
    if partition_requires_gpu_request(partition) and not header_has_gpu_request(merged):
        merged["gres"] = "gpu:1"
    if partition in BELL_GPU_PARTITIONS or partition in GAUTSCHI_GPU_PARTITIONS:
        merged = apply_partition_gpu_cpu_ratio_requirements(merged, partition)
    # Always-on email notifications (see DEFAULT_MAIL_USER). This is the single
    # chokepoint every header-building path passes through (render/run/plan).
    merged = apply_mail_defaults(merged)
    return merged


def render_header_lines(header: dict[str, Any]) -> list[str]:
    mapping = [
        ("job_name", "--job-name"),
        ("partition", "--partition"),
        ("account", "--account"),
        ("qos", "--qos"),
        ("constraint", "--constraint"),
        ("time", "--time"),
        ("nodes", "--nodes"),
        ("ntasks", "--ntasks"),
        ("ntasks_per_node", "--ntasks-per-node"),
        ("cpus_per_task", "--cpus-per-task"),
        ("mem", "--mem"),
        ("gpus", "--gpus"),
        ("gpus_per_node", "--gpus-per-node"),
        ("gres", "--gres"),
        ("output", "--output"),
        ("error", "--error"),
        ("mail_user", "--mail-user"),
        ("mail_type", "--mail-type"),
    ]
    lines: list[str] = []
    for key, flag in mapping:
        value = header.get(key)
        if value is None:
            continue
        lines.append(f"#SBATCH {flag}={value}")
    return lines


def module_init_block(scripts: list[str]) -> list[str]:
    unique: list[str] = []
    for script in scripts:
        item = script.strip()
        if item and item not in unique:
            unique.append(item)
    if not unique:
        return []

    lines = [
        "# Ensure module command exists in non-login contexts.",
        "if ! type module >/dev/null 2>&1; then",
        "  for __mod_init in " + " ".join(shlex.quote(item) for item in unique) + "; do",
        "    if [ -r \"$__mod_init\" ]; then",
        "      . \"$__mod_init\" >/dev/null 2>&1 || true",
        "      if type module >/dev/null 2>&1; then",
        "        break",
        "      fi",
        "    fi",
        "  done",
        "fi",
        "if ! type module >/dev/null 2>&1; then",
        "  echo 'cluster-slurm: module command unavailable; adjust profile.module_init_scripts' >&2",
        "  exit 127",
        "fi",
        "",
    ]
    return lines


def parse_sbatch_output(stdout: str) -> str:
    match = re.search(r"Submitted\s+batch\s+job\s+(\d+)", stdout, re.IGNORECASE)
    if not match:
        raise ClusterError(f"Unable to parse sbatch output: {stdout!r}")
    return match.group(1)


def normalize_state(state: str | None) -> str:
    token = (state or "UNKNOWN").strip().upper()
    if not token:
        return "UNKNOWN"

    for terminal_prefix in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"):
        if token.startswith(terminal_prefix):
            return terminal_prefix

    return token.split()[0]


def is_terminal(state: str | None) -> bool:
    return normalize_state(state) in TERMINAL_STATES


def status_for_job(profile: dict[str, Any], job_id: str) -> dict[str, Any]:
    squeue = ssh_exec(profile, f"squeue -h -j {shlex.quote(job_id)} -o '%T|%M|%D|%R'", check=False)
    if squeue.returncode == 0 and squeue.stdout.strip():
        line = next((item for item in squeue.stdout.splitlines() if "|" in item), "").strip()
        if line:
            fields = line.split("|", 3)
            return {
                "state": normalize_state(fields[0] if len(fields) > 0 else "UNKNOWN"),
                "elapsed": fields[1] if len(fields) > 1 else None,
                "nodes": fields[2] if len(fields) > 2 else None,
                "reason": fields[3] if len(fields) > 3 else None,
                "source": "squeue",
                "raw": line,
            }

    sacct = ssh_exec(
        profile,
        "sacct -n -P -j "
        + shlex.quote(job_id)
        + " -o JobIDRaw,State,Elapsed,ExitCode,NodeList | head -n 1",
        check=False,
    )
    if sacct.returncode == 0 and sacct.stdout.strip():
        line = next((item for item in sacct.stdout.splitlines() if "|" in item), "").strip()
        if line:
            fields = line.split("|", 4)
            return {
                "state": normalize_state(fields[1] if len(fields) > 1 else "UNKNOWN"),
                "elapsed": fields[2] if len(fields) > 2 else None,
                "exit_code": fields[3] if len(fields) > 3 else None,
                "nodes": fields[4] if len(fields) > 4 else None,
                "source": "sacct",
                "raw": line,
            }

    return {
        "state": "UNKNOWN",
        "source": "none",
        "squeue_returncode": squeue.returncode,
        "sacct_returncode": sacct.returncode,
        "raw": "",
    }


def job_accounting(profile: dict[str, Any], job_id: str) -> dict[str, Any] | None:
    """Submit/Start/End/State/Elapsed for one job from sacct, plus pending_sec.

    pending_sec (Start - Submit) is the queue wait — the number the study needs
    to decompose PDE time-to-completion into agent vs queue vs training time.
    Best-effort: returns None whenever sacct has nothing parseable yet.
    """
    result = ssh_exec(
        profile,
        "sacct -n -P -X -j " + shlex.quote(job_id) + " --format=Submit,Start,End,State,Elapsed",
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    line = next((item for item in result.stdout.splitlines() if "|" in item), "").strip()
    if not line:
        return None
    parts = (line.split("|") + [""] * 5)[:5]
    submit, start, end, state, elapsed = (p.strip() for p in parts)

    def _ts(value: str):
        try:
            return dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
        except (ValueError, TypeError):
            return None

    t_submit, t_start = _ts(submit), _ts(start)
    pending = (t_start - t_submit).total_seconds() if (t_submit and t_start) else None
    return {
        "job_id": job_id,
        "submit": submit or None,
        "start": start or None,
        "end": end or None,
        "state": normalize_state(state),
        "elapsed": elapsed or None,
        "pending_sec": pending,
        "source": "sacct",
    }


def ensure_job_accounting(
    cfg: dict[str, Any], cwd: Path, run: dict[str, Any], profile: dict[str, Any], job_id: str
) -> dict[str, Any] | None:
    """Memoized, best-effort accounting capture into the run ledger.

    Re-fetches until the record is COMPLETE (pending_sec known and the job in a
    terminal state), then memoizes; persists via save_run on each capture so
    run.json carries queue timing even if the session ends right after. A record
    captured while the job was still PENDING has pending_sec=None, and one
    captured while RUNNING has no end/elapsed — caching either permanently lost
    the queue-wait number the study needs (phase-5 burgers pilot, 2026-08-22).
    Never raises — accounting must not break the primary flow.
    """
    job_id = str(job_id or "").strip()
    if not job_id:
        return None
    stored = run.setdefault("accounting", {})
    cached = stored.get(job_id)
    if isinstance(cached, dict) and cached.get("pending_sec") is not None and is_terminal(cached.get("state")):
        return cached
    try:
        acct = job_accounting(profile, job_id)
    except Exception:  # noqa: BLE001 — telemetry is strictly best-effort
        return cached if isinstance(cached, dict) else None
    if acct is not None:
        stored[job_id] = acct
        try:
            save_run(cfg, cwd, run)
        except Exception:  # noqa: BLE001
            pass
        return acct
    return cached if isinstance(cached, dict) else None


def resolve_log_names(run: dict[str, Any], job_id: str) -> tuple[str, str]:
    header = run.get("header") if isinstance(run.get("header"), dict) else {}
    out_name = str(header.get("output") or "slurm-%j.out").replace("%j", job_id)
    err_name = str(header.get("error") or "slurm-%j.err").replace("%j", job_id)
    return out_name, err_name


def fetch_logs(profile: dict[str, Any], remote_run_dir: str, stdout_name: str, stderr_name: str, tail: int) -> dict[str, Any]:
    stdout_path = f"{remote_run_dir.rstrip('/')}/{stdout_name}"
    stderr_path = f"{remote_run_dir.rstrip('/')}/{stderr_name}"

    out_cmd = f"if [ -f {shlex.quote(stdout_path)} ]; then tail -n {int(tail)} {shlex.quote(stdout_path)}; fi"
    err_cmd = f"if [ -f {shlex.quote(stderr_path)} ]; then tail -n {int(tail)} {shlex.quote(stderr_path)}; fi"

    out = ssh_exec(profile, out_cmd, check=False)
    err = ssh_exec(profile, err_cmd, check=False)

    return {
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "stdout": out.stdout,
        "stderr": err.stdout,
    }


def should_fallback_to_gpu(cfg: dict[str, Any], current_profile: str, logs_text: str) -> bool:
    routing = cfg.get("routing") if isinstance(cfg.get("routing"), dict) else {}
    gpu_profile = str(cfg.get("gpu_profile") or routing.get("gpu_profile") or "").strip()
    if not gpu_profile or gpu_profile == current_profile:
        return False

    enabled = bool(routing.get("auto_fallback_to_gpu_on_signatures", True))
    if not enabled:
        return False

    signatures = routing.get("gpu_required_error_signatures")
    if not isinstance(signatures, list):
        signatures = DEFAULT_CONFIG["routing"]["gpu_required_error_signatures"]

    haystack = logs_text.lower()
    for signature in signatures:
        token = str(signature).strip().lower()
        if token and token in haystack:
            return True
    return False


def package_repair_policy(cfg: dict[str, Any], profile_id: str | None = None) -> dict[str, Any]:
    execution = cfg.get("execution") if isinstance(cfg.get("execution"), dict) else {}
    policy = execution.get("auto_package_repair") if isinstance(execution.get("auto_package_repair"), dict) else {}
    defaults = DEFAULT_CONFIG["execution"]["auto_package_repair"]
    merged = _deep_merge(defaults, policy)
    if profile_id:
        profile_overrides = policy.get("profile_overrides") if isinstance(policy.get("profile_overrides"), dict) else {}
        profile_policy = profile_overrides.get(profile_id)
        if isinstance(profile_policy, dict):
            merged = _deep_merge(merged, profile_policy)
    if isinstance(merged.get("profile_overrides"), dict):
        merged.pop("profile_overrides", None)
    return merged


def profile_acceleration_mode(cfg: dict[str, Any], profile_id: str, profile: dict[str, Any]) -> str:
    routing = cfg.get("routing") if isinstance(cfg.get("routing"), dict) else {}
    gpu_profile = str(cfg.get("gpu_profile") or routing.get("gpu_profile") or "").strip().lower()
    if gpu_profile and profile_id.strip().lower() == gpu_profile:
        return "gpu"

    pid = profile_id.strip().lower()
    if pid.endswith("-gpu") or pid.startswith("gpu-") or "-gpu-" in pid:
        return "gpu"

    slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
    partition = str(slurm_defaults.get("partition", "")).strip().lower()
    if partition and (partition == "gpu" or partition == "ai" or "gpu" in partition or partition.startswith("ai")):
        return "gpu"

    setup_commands = [str(item).strip().lower() for item in profile.get("setup_commands", []) if str(item).strip()]
    if any("modtree/gpu" in command for command in setup_commands):
        return "gpu"

    return "cpu"


def extract_missing_modules(logs_text: str) -> list[str]:
    missing: list[str] = []
    if not logs_text:
        return missing

    for pattern in MISSING_MODULE_PATTERNS:
        for match in pattern.finditer(logs_text):
            module = str(match.group(1)).strip()
            if not module:
                continue
            token = module.split(".", 1)[0]
            if not token or token in missing:
                continue
            if is_stdlib_module(token):
                continue
            missing.append(token)
    return missing


def extract_import_modules(commands: list[str]) -> list[str]:
    def add_module(modules: list[str], token: str) -> None:
        module = token.strip().split(".", 1)[0]
        if not module:
            return
        if is_stdlib_module(module):
            return
        if module not in modules:
            modules.append(module)

    def extract_python_dash_c(command: str) -> list[str]:
        snippets: list[str] = []
        try:
            parts = shlex.split(command)
        except ValueError:
            return snippets
        for idx, part in enumerate(parts):
            if part == "-c" and idx + 1 < len(parts):
                snippets.append(parts[idx + 1])
        return snippets

    modules: list[str] = []
    for command in commands:
        text = str(command)
        for snippet in extract_python_dash_c(text):
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        add_module(modules, alias.name)
                if isinstance(node, ast.ImportFrom):
                    if node.module:
                        add_module(modules, node.module)

        for match in IMPORT_MODULE_PATTERN.finditer(text):
            group = str(match.group(1) or "")
            for token in group.split(","):
                part = token.strip()
                if not part:
                    continue
                module = part.split(" as ", 1)[0].strip()
                add_module(modules, module)

        for match in FROM_IMPORT_MODULE_PATTERN.finditer(text):
            part = str(match.group(1) or "").strip()
            if part:
                add_module(modules, part)

    return modules


def extract_python_script_paths(commands: list[str]) -> list[str]:
    paths: list[str] = []
    for command in commands:
        text = str(command)
        try:
            parts = shlex.split(text)
        except ValueError:
            continue
        for index, token in enumerate(parts):
            stem = Path(token).name.lower()
            if not stem.startswith("python"):
                continue
            script_path = ""
            for next_token in parts[index + 1 :]:
                if next_token in {"-c", "-m"}:
                    script_path = ""
                    break
                if next_token.startswith("-"):
                    continue
                script_path = next_token
                break
            if not script_path:
                continue
            normalized = script_path.strip()
            if not normalized or normalized in paths:
                continue
            paths.append(normalized)
    return paths


def extract_import_modules_from_python_source(source: str) -> list[str]:
    modules: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return modules

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                token = str(alias.name).strip().split(".", 1)[0]
                if not token:
                    continue
                if is_stdlib_module(token):
                    continue
                if token not in modules:
                    modules.append(token)
        if isinstance(node, ast.ImportFrom) and node.module:
            token = str(node.module).strip().split(".", 1)[0]
            if not token:
                continue
            if is_stdlib_module(token):
                continue
            if token not in modules:
                modules.append(token)
    return modules


def extract_local_script_import_modules(cwd: Path, script_paths: list[str]) -> list[str]:
    modules: list[str] = []
    for script in script_paths:
        path = Path(script).expanduser()
        if path.is_absolute():
            local = path
        else:
            local = (cwd / path).resolve()
        if not local.is_file():
            continue
        source = local.read_text(encoding="utf-8")
        for module in extract_import_modules_from_python_source(source):
            if module not in modules:
                modules.append(module)
    return modules


def collect_repair_candidates(commands: list[str], logs_text: str, extra_modules: list[str] | None = None) -> list[str]:
    candidates: list[str] = []
    for module in extra_modules or []:
        if module not in candidates:
            candidates.append(module)
    for module in extract_import_modules(commands):
        if module not in candidates:
            candidates.append(module)
    for module in extract_missing_modules(logs_text):
        if module not in candidates:
            candidates.append(module)
    return candidates


def normalize_repair_installer_order(policy: dict[str, Any]) -> list[str]:
    raw = policy.get("installer_order")
    order: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            token = str(item).strip().lower()
            if token in {"conda", "pip"} and token not in order:
                order.append(token)
    if not order:
        order = ["conda", "pip"]
    return order


def normalize_pip_spec(value: str) -> str:
    token = str(value or "").strip()
    if not token:
        return ""
    if token.lower().startswith("pip:"):
        token = token[4:].strip()
    if token.lower().startswith("conda:"):
        return ""
    return token


def normalize_conda_spec(value: str) -> str:
    token = str(value or "").strip()
    if not token:
        return ""
    if token.lower().startswith("conda:"):
        token = token[6:].strip()
    if token.lower().startswith("pip:"):
        return ""
    if "[" in token or "]" in token:
        return ""
    token = token.replace("==", "=")
    return token


def parse_package_entry(entry: Any) -> dict[str, str]:
    if isinstance(entry, dict):
        pip_raw = entry.get("pip")
        conda_raw = entry.get("conda")
        default_raw = entry.get("default")
        package_raw = entry.get("package")
        pip_spec = normalize_pip_spec(str(pip_raw if pip_raw is not None else (default_raw if default_raw is not None else package_raw if package_raw is not None else "")))
        conda_seed = conda_raw if conda_raw is not None else (default_raw if default_raw is not None else package_raw if package_raw is not None else pip_spec)
        conda_spec = normalize_conda_spec(str(conda_seed))
        return {"pip": pip_spec, "conda": conda_spec}

    seed = str(entry or "").strip()
    return {"pip": normalize_pip_spec(seed), "conda": normalize_conda_spec(seed)}


def preferred_pip_modules(policy: dict[str, Any], accelerator_mode: str) -> set[str]:
    preferred: set[str] = set()
    static_modules = policy.get("prefer_pip_modules")
    if isinstance(static_modules, list):
        for item in static_modules:
            token = str(item).strip().lower()
            if token:
                preferred.add(token)

    by_mode = policy.get("prefer_pip_modules_by_accelerator")
    if isinstance(by_mode, dict):
        mode_items = by_mode.get(str(accelerator_mode).strip().lower())
        if isinstance(mode_items, list):
            for item in mode_items:
                token = str(item).strip().lower()
                if token:
                    preferred.add(token)
    return preferred


def resolve_package_matrix_for_modules(
    cfg: dict[str, Any],
    modules: list[str],
    profile_id: str | None = None,
    *,
    accelerator_mode: str | None = None,
) -> dict[str, dict[str, str]]:
    matrix: dict[str, dict[str, str]] = {}
    if not modules:
        return matrix

    policy = package_repair_policy(cfg, profile_id)

    resolved_mode = str(accelerator_mode or "").strip().lower()
    if resolved_mode not in {"cpu", "gpu"}:
        resolved_mode = "cpu"
        if profile_id:
            profiles = cfg.get("profiles")
            if isinstance(profiles, dict):
                profile = profiles.get(profile_id)
                if isinstance(profile, dict):
                    resolved_mode = profile_acceleration_mode(cfg, profile_id, profile)

    mapping = copy.deepcopy(DEFAULT_CONFIG["execution"]["auto_package_repair"]["module_to_package"])
    user_mapping = policy.get("module_to_package")
    if isinstance(user_mapping, dict):
        for key, value in user_mapping.items():
            key_token = str(key).strip()
            if key_token:
                mapping[key_token] = value

    prefer_pip = preferred_pip_modules(policy, resolved_mode)

    for module in modules:
        token = str(module).strip()
        if not token or is_stdlib_module(token):
            continue
        specs = parse_package_entry(mapping.get(token, token))
        if token.lower() in prefer_pip:
            specs["conda"] = ""
        if not specs.get("pip") and not specs.get("conda"):
            specs["pip"] = token
        matrix[token] = {
            "pip": str(specs.get("pip") or "").strip(),
            "conda": str(specs.get("conda") or "").strip(),
        }

    return matrix


def installer_packages_from_matrix(matrix: dict[str, dict[str, str]], installer: str) -> list[str]:
    ordered: list[str] = []
    key = str(installer).strip().lower()
    for module in matrix:
        entry = matrix.get(module) if isinstance(matrix.get(module), dict) else {}
        spec = str(entry.get(key) or "").strip()
        if spec and spec not in ordered:
            ordered.append(spec)
    return ordered


def resolve_packages_for_modules(cfg: dict[str, Any], modules: list[str], profile_id: str | None = None) -> list[str]:
    policy = package_repair_policy(cfg, profile_id)
    order = normalize_repair_installer_order(policy)
    matrix = resolve_package_matrix_for_modules(cfg, modules, profile_id)

    packages: list[str] = []
    for module in matrix:
        specs = matrix.get(module) if isinstance(matrix.get(module), dict) else {}
        chosen = ""
        for installer in order:
            candidate = str(specs.get(installer) or "").strip()
            if candidate:
                chosen = candidate
                break
        if not chosen:
            chosen = str(specs.get("pip") or specs.get("conda") or "").strip()
        if not chosen:
            continue
        if chosen not in packages:
            packages.append(chosen)
    return packages


def parse_prefixed_json(text: str, prefix: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        raw = line.strip()
        if not raw.startswith(prefix):
            continue
        payload = raw[len(prefix) :].strip()
        if not payload:
            return None
        parsed = json.loads(payload)
        if isinstance(parsed, dict):
            return parsed
    return None


def parse_repair_json(text: str) -> dict[str, Any] | None:
    return parse_prefixed_json(text, REPAIR_RESULT_PREFIX)


def preflight_package_repair(
    cfg: dict[str, Any],
    profile_id: str,
    profile: dict[str, Any],
    modules: list[str],
    packages: list[str],
    remote_run_dir: str,
    script_paths: list[str],
    package_matrix: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    if not modules:
        return {"success": True, "installed_packages": [], "missing_modules": [], "notes": "no_modules"}

    policy = package_repair_policy(cfg, profile_id)
    pycmd = str(profile.get("python_command", "python3")).strip() or "python3"
    max_rounds = max(1, int(policy.get("preflight_max_rounds", 3)))
    preflight_timeout_seconds = max(120, int(policy.get("preflight_timeout_seconds", 5400)))
    accelerator_mode = profile_acceleration_mode(cfg, profile_id, profile)
    enforce_accelerator_compatibility = bool(policy.get("enforce_accelerator_compatibility", True))
    installer_order = normalize_repair_installer_order(policy)

    matrix = package_matrix if isinstance(package_matrix, dict) else resolve_package_matrix_for_modules(
        cfg,
        modules,
        profile_id,
        accelerator_mode=accelerator_mode,
    )
    pip_seed_packages = installer_packages_from_matrix(matrix, "pip")
    conda_seed_packages = installer_packages_from_matrix(matrix, "conda")

    # Keep backward-compatible caller behavior, but prefer matrix-driven seed resolution.
    if not pip_seed_packages and isinstance(packages, list):
        for item in packages:
            token = normalize_pip_spec(str(item).strip())
            if token and token not in pip_seed_packages:
                pip_seed_packages.append(token)

    if "pip" not in installer_order:
        pip_seed_packages = []
    if "conda" not in installer_order:
        conda_seed_packages = []
    if not pip_seed_packages and not conda_seed_packages:
        return {"success": True, "installed_packages": [], "missing_modules": [], "notes": "no_packages"}

    pip_install_args = policy.get("pip_install_args")
    pip_args = [str(item).strip() for item in pip_install_args] if isinstance(pip_install_args, list) else []
    pip_args = [item for item in pip_args if item]
    if "--upgrade" not in pip_args:
        pip_args.append("--upgrade")

    conda_install_args = policy.get("conda_install_args")
    conda_args = [str(item).strip() for item in conda_install_args] if isinstance(conda_install_args, list) else []
    conda_args = [item for item in conda_args if item]
    if "-y" not in conda_args and "--yes" not in conda_args:
        conda_args.insert(0, "-y")

    conda_channels: list[str] = []
    raw_channels = policy.get("conda_channels")
    if isinstance(raw_channels, list):
        for item in raw_channels:
            token = str(item).strip()
            if token and token not in conda_channels:
                conda_channels.append(token)
    by_accel = policy.get("conda_channels_by_accelerator")
    if isinstance(by_accel, dict):
        accel_channels = by_accel.get(accelerator_mode)
        if isinstance(accel_channels, list):
            for item in accel_channels:
                token = str(item).strip()
                if token and token not in conda_channels:
                    conda_channels.append(token)

    pip_mapping = {module: str((specs if isinstance(specs, dict) else {}).get("pip") or "").strip() for module, specs in matrix.items()}
    if "pip" not in installer_order:
        pip_mapping = {}

    module_init_scripts = [str(item).strip() for item in profile.get("module_init_scripts", []) if str(item).strip()]
    setup_commands = [str(item).strip() for item in profile.get("setup_commands", []) if str(item).strip()]
    strategy_history: list[dict[str, Any]] = []
    conda_repair_succeeded = False

    conda_before_pip = "conda" in installer_order and ("pip" not in installer_order or installer_order.index("conda") < installer_order.index("pip"))
    if conda_before_pip and conda_seed_packages:
        conda_prefix = "CLUSTER_SLURM_CONDA_REPAIR_JSON:"
        conda_repair_python = f"""import json, os, re, shutil, subprocess
packages = {json.dumps(conda_seed_packages)}
conda_args = {json.dumps(conda_args)}
base_channels = {json.dumps(conda_channels)}
profile_id = {json.dumps(profile_id)}
prefix = {json.dumps(conda_prefix)}

def tail(text: str, lines: int = 80) -> str:
    chunks = text.splitlines()
    if len(chunks) <= lines:
        return text
    return "\\n".join(chunks[-lines:])

payload = {{
    "installer": "conda",
    "packages": packages,
    "channels": [],
    "returncode": None,
    "success": False,
    "skipped": False,
}}
conda_bin = shutil.which("conda")
if not conda_bin:
    payload["skipped"] = True
    payload["reason"] = "conda_unavailable"
    print(prefix + json.dumps(payload))
    raise SystemExit(0)

scratch_root = (os.environ.get("SCRATCH", "") or "").strip()
if scratch_root:
    profile_token = re.sub(r"[^A-Za-z0-9_.-]+", "-", profile_id or "default").strip("-") or "default"
    conda_pkgs_dir = os.path.join(scratch_root, ".conda-pkgs", profile_token)
    try:
        os.makedirs(conda_pkgs_dir, exist_ok=True)
        os.environ["CONDA_PKGS_DIRS"] = conda_pkgs_dir
        payload["conda_pkgs_dir"] = conda_pkgs_dir
    except Exception:
        payload["conda_pkgs_dir"] = ""

channels = []
for item in base_channels:
    token = str(item).strip()
    if token and token not in channels:
        channels.append(token)

if not channels:
    lowered = [str(item).strip().lower() for item in packages]
    if any(item in {{"torch", "pytorch", "pytorch-cuda", "torchvision", "torchaudio"}} for item in lowered):
        for token in ("pytorch", "nvidia"):
            if token not in channels:
                channels.append(token)
    if any(item.startswith("jax") for item in lowered):
        if "conda-forge" not in channels:
            channels.append("conda-forge")

cmd = [conda_bin, "install", *conda_args]
conda_prefix_path = (os.environ.get("CONDA_PREFIX", "") or "").strip()
if not conda_prefix_path:
    payload["skipped"] = True
    payload["reason"] = "no_conda_prefix"
    print(prefix + json.dumps(payload))
    raise SystemExit(0)
conda_meta_path = os.path.join(conda_prefix_path, "conda-meta")
if not os.path.isdir(conda_meta_path):
    payload["skipped"] = True
    payload["reason"] = "conda_prefix_not_environment"
    payload["conda_prefix"] = conda_prefix_path
    print(prefix + json.dumps(payload))
    raise SystemExit(0)
cmd.extend(["--prefix", conda_prefix_path])
for channel in channels:
    cmd.extend(["-c", channel])
cmd.extend(packages)
proc = subprocess.run(cmd, capture_output=True, text=True)
payload["channels"] = channels
payload["command"] = cmd
payload["returncode"] = proc.returncode
payload["stdout_tail"] = tail(proc.stdout)
payload["stderr_tail"] = tail(proc.stderr)
payload["success"] = proc.returncode == 0
if proc.returncode != 0:
    payload["reason"] = "conda_install_failed"
print(prefix + json.dumps(payload))
raise SystemExit(0)
"""

        conda_lines = ["set -euo pipefail"]
        conda_lines.extend(module_init_block(module_init_scripts))
        conda_lines.extend(setup_commands)
        conda_lines.append(f"{pycmd} - <<'PY'")
        conda_lines.append(conda_repair_python.rstrip())
        conda_lines.append("PY")
        conda_command = "\n".join(conda_lines).rstrip()
        conda_execution = ssh_exec(profile, conda_command, check=False, timeout_seconds=preflight_timeout_seconds, max_retries=0)
        conda_merged = "\n".join(part for part in [conda_execution.stdout, conda_execution.stderr] if part).strip()
        conda_payload = parse_prefixed_json(conda_merged, conda_prefix)
        if conda_payload is None:
            conda_payload = {
                "installer": "conda",
                "packages": conda_seed_packages,
                "success": False,
                "skipped": True,
                "reason": "parse_failed",
                "returncode": conda_execution.returncode,
                "output": tail(conda_merged, 120),
            }
        strategy_history.append(conda_payload)
        conda_repair_succeeded = bool(conda_payload.get("success"))

    if conda_repair_succeeded and "pip" in installer_order:
        pip_seed_packages = []

    repair_python = f"""import ast, importlib, json, os, re, site, subprocess, sys
try:
    import importlib.metadata as importlib_metadata
except Exception:
    importlib_metadata = None
modules = {json.dumps(modules)}
mapping = {json.dumps(pip_mapping)}
seed_packages = {json.dumps(pip_seed_packages)}
script_paths = {json.dumps(script_paths)}
remote_run_dir = {json.dumps(remote_run_dir)}
profile_id = {json.dumps(profile_id)}
pip_args = {json.dumps(pip_args)}
max_rounds = {max_rounds}
accelerator_mode = {json.dumps(accelerator_mode)}
enforce_accelerator = {repr(enforce_accelerator_compatibility)}
prefix = {json.dumps(REPAIR_RESULT_PREFIX)}
installer_order = {json.dumps(installer_order)}
stdlib = set(sys.builtin_module_names) | set(getattr(sys, "stdlib_module_names", ()))
profile_token = re.sub(r"[^A-Za-z0-9_.-]+", "-", profile_id or "default").strip("-") or "default"
active_env = (os.environ.get("CONDA_PREFIX", "") or "").strip()
if active_env:
    env_token = re.sub(r"[^A-Za-z0-9_.-]+", "-", os.path.basename(active_env)).strip("-")
    if env_token:
        profile_token = (profile_token + "-" + env_token).strip("-")[:120]
home_dir = os.path.expanduser("~")
scratch_root = (os.environ.get("SCRATCH", "") or "").strip() or "/tmp"
scratch_cache_root = os.path.join(scratch_root, ".codex-cache", profile_token)
scratch_tmp_root = os.path.join(scratch_root, ".codex-tmp", profile_token)

def tail(text: str, lines: int = 80) -> str:
    chunks = text.splitlines()
    if len(chunks) <= lines:
        return text
    return "\\n".join(chunks[-lines:])

def normalize(name: str) -> str:
    token = (name or "").strip()
    if not token:
        return ""
    module = token.split(".", 1)[0]
    if module in stdlib:
        return ""
    return module

def parse_missing(text: str) -> str:
    pattern = re.compile(r"No module named ['\\\"]([^'\\\"]+)['\\\"]")
    match = pattern.search(text or "")
    if not match:
        return ""
    return normalize(match.group(1))

def choose_target() -> tuple[str, str]:
    candidates = [p for p in sys.path if p and p.endswith("site-packages") and not p.startswith("/apps/external/conda/")]
    anchor = ""
    for path in candidates:
        try:
            os.makedirs(path, exist_ok=True)
        except Exception:
            continue
        if os.path.isdir(path) and os.access(path, os.W_OK):
            anchor = path
            break
    if not anchor:
        usersite = site.getusersitepackages()
        try:
            os.makedirs(usersite, exist_ok=True)
        except Exception:
            usersite = ""
        if usersite and os.path.isdir(usersite) and os.access(usersite, os.W_OK):
            anchor = usersite

    if not anchor:
        scratch_target = os.path.join(scratch_root, ".codex-pip-targets", profile_token)
        try:
            os.makedirs(scratch_target, exist_ok=True)
            return scratch_target, "scratch-fallback"
        except Exception:
            tmp_target = os.path.join("/tmp", ".codex-pip-targets", profile_token)
            os.makedirs(tmp_target, exist_ok=True)
            return tmp_target, "tmp-fallback"

    if scratch_root and anchor.startswith(home_dir):
        scratch_target = os.path.join(scratch_root, ".codex-pip-targets", profile_token)
        try:
            os.makedirs(scratch_target, exist_ok=True)
        except Exception:
            return anchor, "anchor"
        marker_status = "scratch-transient"
        try:
            marker = os.path.join(anchor, f"codex-pip-target-{{profile_token}}.pth")
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write(scratch_target + "\\n")
            marker_status = "scratch-linked"
        except Exception:
            marker_status = "scratch-transient"
        return scratch_target, marker_status

    return anchor, "anchor"

def parse_script_imports(path: str) -> list[str]:
    modules_out = []
    if not os.path.isfile(path):
        return modules_out
    try:
        source = open(path, "r", encoding="utf-8").read()
        tree = ast.parse(source)
    except Exception:
        return modules_out
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                token = normalize(alias.name)
                if token and token not in modules_out:
                    modules_out.append(token)
        if isinstance(node, ast.ImportFrom) and node.module:
            token = normalize(node.module)
            if token and token not in modules_out:
                modules_out.append(token)
    return modules_out

def detect_torch_build() -> tuple[str, str]:
    try:
        import torch
    except Exception as exc:
        return "unknown", f"torch import failed: {{exc.__class__.__name__}}"
    cuda_version = str(getattr(getattr(torch, "version", None), "cuda", "") or "").strip()
    if cuda_version:
        return "gpu", f"torch.version.cuda={{cuda_version}}"
    version = ""
    if importlib_metadata is not None:
        try:
            version = str(importlib_metadata.version("torch")).strip()
        except Exception:
            version = ""
    lowered = version.lower()
    if "+cu" in lowered or "cuda" in lowered:
        return "gpu", f"torch=={{version}}"
    return "cpu", f"torch=={{version or 'unknown'}}"

def detect_tensorflow_build() -> tuple[str, str]:
    try:
        import tensorflow as tf
    except Exception as exc:
        return "unknown", f"tensorflow import failed: {{exc.__class__.__name__}}"
    try:
        built_with_cuda = bool(tf.test.is_built_with_cuda())
    except Exception:
        built_with_cuda = False
    version = ""
    if importlib_metadata is not None:
        try:
            version = str(importlib_metadata.version("tensorflow")).strip()
        except Exception:
            version = ""
    if built_with_cuda:
        return "gpu", f"tensorflow=={{version or 'unknown'}} built_with_cuda=true"
    return "cpu", f"tensorflow=={{version or 'unknown'}} built_with_cuda=false"

def detect_jax_build() -> tuple[str, str]:
    try:
        import jaxlib
    except Exception as exc:
        return "unknown", f"jaxlib import failed: {{exc.__class__.__name__}}"

    cuda_version = getattr(getattr(jaxlib, "version", None), "__cuda_version__", None)
    if cuda_version:
        return "gpu", f"jaxlib.version.__cuda_version__={{cuda_version}}"

    names = []
    if importlib_metadata is not None:
        try:
            for dist in importlib_metadata.distributions():
                name = str(dist.metadata.get("Name", "") or "").strip().lower()
                if name:
                    names.append(name)
        except Exception:
            names = []
    if any(name.startswith("jax-cuda") for name in names):
        return "gpu", "jax-cuda plugin distribution detected"

    version = ""
    if importlib_metadata is not None:
        try:
            version = str(importlib_metadata.version("jaxlib")).strip()
        except Exception:
            version = ""
    lowered = version.lower()
    if "+cu" in lowered or "cuda" in lowered:
        return "gpu", f"jaxlib=={{version}}"
    return "cpu", f"jaxlib=={{version or 'unknown'}}"

def detect_accelerator_build(module: str) -> tuple[str, str]:
    if module == "torch":
        return detect_torch_build()
    if module == "tensorflow":
        return detect_tensorflow_build()
    if module == "jax":
        return detect_jax_build()
    return "unknown", "unsupported module"

def check_accelerator_compatibility() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    checks = []
    mismatches = []
    if not enforce_accelerator:
        return checks, mismatches
    if accelerator_mode not in {{"cpu", "gpu"}}:
        return checks, mismatches

    targets = []
    for item in modules:
        token = normalize(item)
        if token in {{"torch", "tensorflow", "jax"}} and token not in targets:
            targets.append(token)

    for module in targets:
        detected, detail = detect_accelerator_build(module)
        check = {{
            "module": module,
            "expected": accelerator_mode,
            "detected": detected,
            "detail": detail,
        }}
        checks.append(check)
        if detected in {{"cpu", "gpu"}} and detected != accelerator_mode:
            mismatches.append(check)
    return checks, mismatches

target, target_source = choose_target()
if target not in sys.path:
    sys.path.insert(0, target)
os.environ["PYTHONPATH"] = target + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.environ.setdefault("PIP_NO_CACHE_DIR", "1")
for cache_dir in (
    os.path.join(scratch_cache_root, "pip"),
    os.path.join(scratch_cache_root, "xdg"),
    scratch_tmp_root,
):
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        pass
if not os.environ.get("PIP_CACHE_DIR"):
    os.environ["PIP_CACHE_DIR"] = os.path.join(scratch_cache_root, "pip")
if not os.environ.get("XDG_CACHE_HOME"):
    os.environ["XDG_CACHE_HOME"] = os.path.join(scratch_cache_root, "xdg")
if not os.environ.get("TMPDIR"):
    os.environ["TMPDIR"] = scratch_tmp_root

for script in script_paths:
    token = (script or "").strip()
    if not token:
        continue
    script_path = token if os.path.isabs(token) else os.path.join(remote_run_dir, token)
    for module in parse_script_imports(script_path):
        if module not in modules:
            modules.append(module)

installed = []
history = []
missing = []
seed_pending = [pkg for pkg in seed_packages if pkg]

for round_idx in range(max_rounds):
    missing = []
    for module in modules:
        token = normalize(module)
        if not token:
            continue
        try:
            importlib.import_module(token)
        except ModuleNotFoundError as exc:
            miss = normalize(getattr(exc, "name", "") or parse_missing(str(exc)))
            if miss and miss not in missing:
                missing.append(miss)
        except ImportError as exc:
            miss = parse_missing(str(exc))
            if miss and miss not in missing:
                missing.append(miss)
        except Exception:
            if token and token not in missing:
                missing.append(token)

    pending = []
    for pkg in seed_pending:
        if pkg not in pending:
            pending.append(pkg)
    for module in missing:
        pkg = str(mapping.get(module, "")).strip()
        if not pkg and "pip" in installer_order:
            pkg = module
        if pkg and pkg not in pending:
            pending.append(pkg)
    seed_pending = []

    if not pending:
        break

    cmd = [sys.executable, "-m", "pip", "install", *pip_args, "--target", target, *pending]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    history.append({{
        "round": round_idx + 1,
        "pending_packages": pending,
        "returncode": proc.returncode,
        "stdout_tail": tail(proc.stdout),
        "stderr_tail": tail(proc.stderr),
    }})
    for pkg in pending:
        if pkg not in installed:
            installed.append(pkg)
    if proc.returncode != 0:
        payload = {{
            "success": False,
            "target": target,
            "installed_packages": installed,
            "missing_modules": missing,
            "history": history,
            "accelerator_mode": accelerator_mode,
            "error": "pip_install_failed",
        }}
        print(prefix + json.dumps(payload))
        raise SystemExit(1)

accelerator_checks, accelerator_mismatches = check_accelerator_compatibility()

payload = {{
    "success": len(missing) == 0,
    "target": target,
    "target_source": target_source,
    "installed_packages": installed,
    "missing_modules": missing,
    "history": history,
    "accelerator_mode": accelerator_mode,
    "accelerator_checks": accelerator_checks,
}}
if accelerator_mismatches:
    payload["success"] = False
    payload["error"] = "accelerator_mismatch"
    payload["accelerator_mismatches"] = accelerator_mismatches
print(prefix + json.dumps(payload))
raise SystemExit(0 if payload["success"] else 2)
"""

    lines = ["set -euo pipefail"]
    lines.extend(module_init_block(module_init_scripts))
    lines.extend(setup_commands)
    lines.append(f"{pycmd} - <<'PY'")
    lines.append(repair_python.rstrip())
    lines.append("PY")
    remote_command = "\n".join(lines).rstrip()

    execution = ssh_exec(profile, remote_command, check=False, timeout_seconds=preflight_timeout_seconds, max_retries=0)
    merged = "\n".join(part for part in [execution.stdout, execution.stderr] if part).strip()
    parsed = parse_repair_json(merged)
    if parsed is None:
        raise ClusterError(
            "Package repair preflight did not return a parseable result. "
            f"Return code: {execution.returncode}. Output:\n{merged}"
        )
    parsed["ssh_returncode"] = execution.returncode
    if strategy_history:
        existing = parsed.get("strategy_history")
        existing_list = existing if isinstance(existing, list) else []
        parsed["strategy_history"] = [*strategy_history, *existing_list]
    parsed["installer_order"] = installer_order
    return parsed


def tail(text: str, lines: int = 80) -> str:
    chunks = str(text or "").splitlines()
    if len(chunks) <= lines:
        return str(text or "")
    return "\n".join(chunks[-lines:])


def ensure_result_logs(cfg: dict[str, Any], cwd: Path, run_result: dict[str, Any], tail: int) -> dict[str, Any]:
    logs = run_result.get("logs")
    if isinstance(logs, dict):
        return logs

    run_id = str(run_result.get("run_id") or "").strip()
    if not run_id:
        return {}

    try:
        fetched = cmd_logs(cfg, cwd, argparse.Namespace(run_id=run_id, job_id=None, tail=tail))
    except ClusterError:
        return {}
    run_result["logs"] = fetched
    return fetched


def upload_local_python_scripts(
    cfg: dict[str, Any],
    cwd: Path,
    run: dict[str, Any],
    profile: dict[str, Any],
    commands: list[str],
) -> list[dict[str, str]]:
    script_paths = extract_python_script_paths(commands)
    if not script_paths:
        return []

    uploaded: list[dict[str, str]] = []
    remote_run_dir = str(run["remote_run_dir"]).rstrip("/")
    for script in script_paths:
        token = str(script).strip()
        if not token:
            continue
        local_candidate = Path(token).expanduser()
        if local_candidate.is_absolute():
            local_path = local_candidate
            remote_rel = local_path.name
        else:
            local_path = (cwd / local_candidate).resolve()
            remote_rel = token
        if not local_path.is_file():
            continue

        remote_rel_norm = str(PurePosixPath(remote_rel)).lstrip("./")
        if not remote_rel_norm or remote_rel_norm.startswith(".."):
            continue
        remote_path = f"{remote_run_dir}/{remote_rel_norm}"
        remote_parent = str(PurePosixPath(remote_path).parent)
        if remote_parent and remote_parent != ".":
            ssh_exec(profile, f"mkdir -p {shlex.quote(remote_parent)}")
        scp_upload(profile, local_path, remote_path)
        uploaded.append({"local": str(local_path), "remote": remote_path})

    if uploaded:
        run.setdefault("history", []).append({"event": "upload_python_scripts", "at": now_utc(), "files": uploaded})
        save_run(cfg, cwd, run)
    return uploaded


def create_run(cfg: dict[str, Any], cwd: Path, run_id: str, profile_id: str, selected_by: str) -> dict[str, Any]:
    run_id = validate_run_id(run_id)
    profile = ensure_profile(cfg, profile_id)
    local_path = run_dir(cfg, cwd, run_id)
    local_path.mkdir(parents=True, exist_ok=True)

    remote_root = normalize_remote_root(str(profile["remote_root"]), profile)
    remote_run_dir = f"{remote_root}/{run_id}"
    ssh_exec(profile, f"mkdir -p {shlex.quote(remote_run_dir)}")

    run = {
        "run_id": run_id,
        "profile_id": profile_id,
        "selected_by": selected_by,
        "created_at": now_utc(),
        "updated_at": now_utc(),
        "cwd": str(cwd),
        "local_run_dir": str(local_path),
        "remote_run_dir": remote_run_dir,
        "job_id": None,
        "script_name": None,
        "commands": [],
        "status": None,
        "history": [],
    }
    save_run(cfg, cwd, run)
    append_run_event(
        cfg,
        cwd,
        run_id,
        "run_created",
        {"profile_id": profile_id, "selected_by": selected_by, "remote_run_dir": remote_run_dir},
    )
    return run


def cmd_init_config(args: argparse.Namespace, config_path: Path | None) -> dict[str, Any]:
    target = Path(args.path).expanduser() if args.path else resolve_config_path(config_path)
    if target.exists() and not args.force:
        raise ClusterError(f"Config already exists at {target}. Use --force to overwrite.")
    write_default_config(target)
    return {
        "config_path": str(target),
        "next_step": (
            f"Run `{SETUP_COMMAND_HINT}` to configure ssh_target, setup_commands, and SLURM accounts."
        ),
    }


def prompt_text(label: str, *, current: str = "", required: bool = True) -> str:
    while True:
        suffix = f" [{current}]" if current else ""
        print(f"{label}{suffix}: ", end="", file=sys.stderr, flush=True)
        raw = input().strip()
        if raw:
            return raw
        if current:
            return current
        if not required:
            return ""
        print("Value required.", file=sys.stderr)


def prompt_choice(label: str, choices: list[tuple[str, str]], *, default: str) -> str:
    options = {key: desc for key, desc in choices}
    if default not in options:
        raise ClusterError(f"Invalid default choice: {default}")

    while True:
        print(label, file=sys.stderr)
        for idx, (key, desc) in enumerate(choices, start=1):
            marker = " (default)" if key == default else ""
            print(f"  {idx}. {key}{marker} - {desc}", file=sys.stderr)
        print("Choose option number or key: ", end="", file=sys.stderr, flush=True)
        raw = input().strip()
        if not raw:
            return default
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(choices):
                return choices[pos][0]
        token = raw.lower()
        for key, _desc in choices:
            if token == key:
                return key
        print("Invalid choice. Try again.", file=sys.stderr)


def normalize_setup_mode(raw: str | None) -> str:
    token = str(raw or "").strip().lower()
    if not token:
        return ""
    aliases = {
        "custom": "custom",
        "setup-your-own-environment": "custom",
        "own-environment": "custom",
        "manual": "custom",
        "manual-commands": "custom",
        "bootstrap-env": "bootstrap-env",
        "bootstrap": "bootstrap-env",
        "auto": "bootstrap-env",
        "new-env": "bootstrap-env",
        "create-env": "bootstrap-env",
        "set-up-new-env-next-run": "bootstrap-env",
        "new-environment-next-run": "bootstrap-env",
    }
    return aliases.get(token, token)


def normalize_cluster_name(raw: str | None) -> str:
    token = str(raw or "").strip().lower()
    aliases = {
        "": "gautschi",
        "gautschi": "gautschi",
        "g": "gautschi",
        "gilbreth": "gilbreth",
        "gil": "gilbreth",
        "bell": "bell",
        "b": "bell",
    }
    return aliases.get(token, token)


def cluster_setup_preset(name: str) -> dict[str, Any]:
    token = normalize_cluster_name(name)
    preset = CLUSTER_SETUP_PRESETS.get(token)
    if not isinstance(preset, dict):
        raise ClusterError(
            f"Unknown cluster '{name}'. Supported values: {', '.join(sorted(CLUSTER_SETUP_PRESETS.keys()))}"
        )
    return preset


def normalize_command_token(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw).strip())


def is_custom_setup_noop(command: str) -> bool:
    return any(pattern.match(command) for pattern in CUSTOM_SETUP_NOOP_PATTERNS)


def has_custom_env_bootstrap_command(commands: list[str]) -> bool:
    return any(any(pattern.match(command) for pattern in CUSTOM_SETUP_ENV_PATTERNS) for command in commands)


def validate_custom_setup_commands(
    cpu_setup: list[str],
    gpu_setup: list[str],
    *,
    cpu_example: list[str] | None = None,
    gpu_example: list[str] | None = None,
) -> None:
    cpu_reference = cpu_example if cpu_example is not None else CUSTOM_CPU_EXAMPLE
    gpu_reference = gpu_example if gpu_example is not None else CUSTOM_GPU_EXAMPLE

    def validate(label: str, commands: list[str], example: list[str]) -> None:
        normalized: list[str] = []
        for item in commands:
            token = normalize_command_token(item)
            if token:
                normalized.append(token)
        meaningful = [item for item in normalized if not is_custom_setup_noop(item)]

        if not meaningful:
            example_text = "; ".join(example)
            raise ClusterError(
                f"{label} custom setup commands cannot be purge-only/no-op. "
                f"Provide real environment bootstrap commands. Example: {example_text}"
            )

        if not has_custom_env_bootstrap_command(meaningful):
            raise ClusterError(
                f"{label} custom setup commands must include environment bootstrap commands "
                "such as module load/use, source <env-activate>, or conda activate."
            )

    validate("CPU", cpu_setup, cpu_reference)
    validate("GPU", gpu_setup, gpu_reference)


def parse_account_partition_rows(text: str) -> list[tuple[str, set[str]]]:
    rows: list[tuple[str, set[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if "|" in line:
            account_raw, partition_raw = line.split("|", 1)
        else:
            parts = line.split(None, 1)
            account_raw = parts[0]
            partition_raw = parts[1] if len(parts) > 1 else ""
        account = account_raw.strip()
        if not account or account.lower() in {"account", "acct"}:
            continue
        partitions: set[str] = set()
        for token in re.split(r"[,\s]+", partition_raw.strip()):
            item = token.strip().lower()
            if item and item not in {"partition", "-", "(null)", "none"}:
                partitions.add(item)
        rows.append((account, partitions))
    return rows


def choose_account_for_partition(accounts: dict[str, set[str]], partition: str) -> str | None:
    if not accounts:
        return None
    if len(accounts) == 1:
        return sorted(accounts.keys())[0]

    target = partition.strip().lower()
    ordered = sorted(accounts.items(), key=lambda item: item[0])
    exact = [name for name, partitions in ordered if target and target in partitions]
    if exact:
        return exact[0]

    if target in {"ai", "gpu"}:
        fuzzy = [
            name
            for name, partitions in ordered
            if any("gpu" in token or "ai" == token or token.startswith("ai") for token in partitions)
        ]
        if fuzzy:
            return fuzzy[0]

    generic = [name for name, partitions in ordered if not partitions]
    if generic:
        return generic[0]

    return ordered[0][0]


def account_name_tokens(account: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", str(account).lower()) if token}


def choose_account_by_name(accounts: list[str], partition: str) -> str | None:
    if not accounts:
        return None
    target = partition.strip().lower()
    tokens = {"cpu"} if target == "cpu" or "cpu" in target else {"gpu", "ai"}
    ordered = sorted(accounts)
    for account in ordered:
        if account_name_tokens(account) & tokens:
            return account
    for account in ordered:
        lowered = account.lower()
        if any(token in lowered for token in tokens):
            return account
    return ordered[0]


def parse_number_token(token: str) -> float | None:
    raw = str(token or "").strip().replace(",", "")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def parse_slist_account_rows(text: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    gilbreth_headers: list[str] = []
    structured_third_header = ""

    for raw in text.splitlines():
        line = raw.rstrip()
        if "|" not in line:
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 2:
            continue

        account = parts[0].strip()
        account_lower = account.lower()

        if account_lower == "accounts":
            structured_third_header = parts[2].lower() if len(parts) > 2 else ""
            header_tokens = [token.lower() for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]*", parts[1])]
            if header_tokens and any("-" in token or token in {"a10", "a30", "v100", "h100"} for token in header_tokens):
                gilbreth_headers = header_tokens
            continue

        if (
            not account
            or set(account) == {"="}
            or account_lower in {"account", "current", "partition"}
            or account_lower.startswith("current ")
            or not re.match(r"^[A-Za-z0-9_.-]+$", account)
        ):
            continue

        if len(parts) >= 3:
            cpu_tokens = [tok for tok in re.split(r"\s+", parts[1]) if tok]
            cpu_total = parse_number_token(cpu_tokens[0]) if cpu_tokens else None
            gpu_balance = None
            parse_third_as_gpu = any(
                marker in structured_third_header
                for marker in ("ai partition", "gpu", "gpu hours balance", "gpu partition")
            )
            if parse_third_as_gpu:
                gpu_tokens = [tok for tok in re.split(r"\s+", parts[2]) if tok]
                gpu_balance = parse_number_token(gpu_tokens[-1]) if gpu_tokens else None
            rows[account] = {
                "cpu_total": cpu_total,
                "gpu_balance": gpu_balance,
                "preferred_gpu_partition": None,
                "gilbreth_gpu_totals": {},
            }
            continue

        metric_tokens = re.findall(r"(?:N/A|\d+/\d+/\d+/\d+)", parts[1], flags=re.IGNORECASE)
        if not metric_tokens:
            continue
        if gilbreth_headers and len(gilbreth_headers) == len(metric_tokens):
            partition_totals: dict[str, float] = {}
            for partition, value in zip(gilbreth_headers, metric_tokens):
                if value.upper() == "N/A":
                    continue
                total = parse_number_token(value.split("/", 1)[0])
                if total is None:
                    continue
                partition_totals[partition] = total
            preferred_partition = None
            gpu_total = None
            if partition_totals:
                preferred_partition = sorted(partition_totals.items(), key=lambda item: (-item[1], item[0]))[0][0]
                gpu_total = partition_totals[preferred_partition]
            rows[account] = {
                "cpu_total": None,
                "gpu_balance": gpu_total,
                "preferred_gpu_partition": preferred_partition,
                "gilbreth_gpu_totals": partition_totals,
            }
            continue

        fallback_total = None
        for value in metric_tokens:
            if value.upper() == "N/A":
                continue
            fallback_total = parse_number_token(value.split("/", 1)[0])
            if fallback_total is not None:
                break
        rows[account] = {
            "cpu_total": None,
            "gpu_balance": fallback_total,
            "preferred_gpu_partition": None,
            "gilbreth_gpu_totals": {},
        }

    return rows


def score_account_for_partition(
    account: str,
    *,
    partition: str,
    partition_hints: set[str],
    account_partitions: set[str],
    sbatch_validated: set[str],
    slist_metrics: dict[str, Any],
) -> int:
    score = 0
    account_lower = account.lower()
    name_tokens = account_name_tokens(account)
    target = partition.strip().lower()
    target_is_cpu = "cpu" in partition_hints

    if account in sbatch_validated:
        score += 300
    if target and target in account_partitions:
        score += 120
    if partition_hints & account_partitions:
        score += 80

    cpu_total = slist_metrics.get("cpu_total")
    gpu_balance = slist_metrics.get("gpu_balance")

    if target_is_cpu:
        if "cpu" in name_tokens or "cpu" in account_lower:
            score += 30
        if {"gpu", "ai"} & name_tokens or any(token in account_lower for token in ("gpu", "ai")):
            score -= 20
        if cpu_total is not None:
            if cpu_total > 0:
                score += 40
            score += min(50, int(cpu_total))
        if gpu_balance is not None and gpu_balance > 0:
            score -= 15
    else:
        if {"gpu", "ai"} & name_tokens:
            score += 30
        elif any(token in account_lower for token in ("gpu", "ai")):
            score += 20
        if "cpu" in name_tokens or "cpu" in account_lower:
            score -= 20
        if gpu_balance is not None:
            if gpu_balance > 0:
                score += 40
            score += min(1000, int(gpu_balance))
        if cpu_total is not None and cpu_total > 0 and (gpu_balance is None or gpu_balance <= 0):
            score -= 15

    return score


def rank_accounts(scores: dict[str, int], *, exclude: set[str] | None = None) -> list[tuple[str, int]]:
    skipped = exclude or set()
    ranked = [(name, score) for name, score in scores.items() if name not in skipped]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def rank_gap(ranked: list[tuple[str, int]]) -> int:
    if not ranked:
        return 0
    if len(ranked) == 1:
        return ranked[0][1]
    return ranked[0][1] - ranked[1][1]


def infer_cluster_name_from_context(
    profile: dict[str, Any],
    ssh_target: str,
    cpu_partition: str,
    gpu_partition: str,
) -> str:
    gpu_token = str(gpu_partition).strip().lower()
    if gpu_token in BELL_GPU_PARTITIONS:
        return "bell"
    if gpu_token in GILBRETH_GPU_PARTITIONS:
        return "gilbreth"

    target_tokens = [
        str(ssh_target).strip().lower(),
        str(profile.get("ssh_target", "")).strip().lower(),
        str(cpu_partition).strip().lower(),
        gpu_token,
    ]
    for token in target_tokens:
        if not token:
            continue
        if "gautschi" in token:
            return "gautschi"
        if "gilbreth" in token:
            return "gilbreth"
        if "bell" in token:
            return "bell"
    return ""


def sbatch_probe_submit_args(partition: str, *, cluster_hint: str = "") -> list[str]:
    token = str(partition).strip().lower()
    normalized_hint = normalize_cluster_name(cluster_hint)
    args: list[str] = []
    if partition_requires_gpu_request(token):
        args.append("--gres=gpu:1")
    if token in GILBRETH_GPU_PARTITIONS or (normalized_hint == "gilbreth" and "gpu" in token):
        args.append(f"--mem={GILBRETH_GPU_PROBE_MEM}")
    required_cpus: int | None = None
    if token in BELL_GPU_PARTITIONS or normalized_hint == "bell":
        required_cpus = BELL_GPU_CPUS_PER_GPU.get(token)
    if token in GAUTSCHI_GPU_PARTITIONS or normalized_hint == "gautschi":
        required_cpus = GAUTSCHI_GPU_CPUS_PER_GPU.get(token) if GAUTSCHI_GPU_CPUS_PER_GPU.get(token) else required_cpus
    if required_cpus:
        args.append(f"--cpus-per-task={required_cpus}")
    return args


def filter_accounts_by_sbatch_test(
    profile: dict[str, Any],
    ssh_target: str,
    accounts: list[str],
    partition: str,
    *,
    cluster_hint: str = "",
) -> list[str]:
    if not accounts:
        return []
    probe_profile = copy.deepcopy(profile)
    probe_profile["ssh_target"] = ssh_target
    probe_args = sbatch_probe_submit_args(partition, cluster_hint=cluster_hint)
    probe_fragment = ""
    if probe_args:
        probe_fragment = " " + " ".join(shlex.quote(arg) for arg in probe_args)
    account_tokens = [shlex.quote(account) for account in accounts]
    command = (
        f"if ! command -v sbatch >/dev/null 2>&1; then exit 3; fi; "
        f"for __acct in {' '.join(account_tokens)}; do "
        f"if sbatch --test-only -A \"$__acct\" -p {shlex.quote(partition)}{probe_fragment} --wrap true >/dev/null 2>&1; then "
        f"echo \"$__acct\"; "
        f"fi; "
        f"done"
    )
    result = ssh_exec(probe_profile, command, check=False)
    if result.returncode != 0:
        return []
    allowed = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    return [account for account in sorted(accounts) if account in allowed]


def discover_account_partitions_by_sbatch_test(
    profile: dict[str, Any],
    ssh_target: str,
    account: str,
    partitions: list[str],
    *,
    cluster_hint: str = "",
) -> list[str]:
    token = str(account).strip()
    if not token or not partitions:
        return []
    probe_profile = copy.deepcopy(profile)
    probe_profile["ssh_target"] = ssh_target
    checks: list[str] = []
    for raw_partition in partitions:
        partition = str(raw_partition).strip()
        if not partition:
            continue
        probe_args = sbatch_probe_submit_args(partition, cluster_hint=cluster_hint)
        probe_fragment = ""
        if probe_args:
            probe_fragment = " " + " ".join(shlex.quote(arg) for arg in probe_args)
        checks.append(
            " ".join(
                [
                    f"if sbatch --test-only -A {shlex.quote(token)} -p {shlex.quote(partition)}{probe_fragment} --wrap true >/dev/null 2>&1; then",
                    f"echo {shlex.quote(partition)};",
                    "fi;",
                ]
            )
        )
    if not checks:
        return []
    command = (
        "if ! command -v sbatch >/dev/null 2>&1; then exit 3; fi; "
        + " ".join(checks)
    )
    result = ssh_exec(probe_profile, command, check=False)
    if result.returncode != 0:
        return []
    allowed = {line.strip().lower() for line in result.stdout.splitlines() if line.strip()}
    return [partition for partition in partitions if partition.strip().lower() in allowed]


def discover_slurm_accounts(
    profile: dict[str, Any],
    ssh_target: str,
    cpu_partition: str,
    gpu_partition: str,
    *,
    cluster_hint: str | None = None,
    gpu_partition_preference: list[str] | None = None,
    allow_shared_accounts: bool = False,
) -> dict[str, Any]:
    probe_profile = copy.deepcopy(profile)
    probe_profile["ssh_target"] = ssh_target

    inferred_cluster = normalize_cluster_name(cluster_hint)
    if inferred_cluster not in CLUSTER_SETUP_PRESETS:
        inferred_cluster = infer_cluster_name_from_context(profile, ssh_target, cpu_partition, gpu_partition)
    if inferred_cluster == "gilbreth":
        default_partition_preference = GILBRETH_PARTITION_PREFERENCE
    elif inferred_cluster == "bell":
        default_partition_preference = BELL_PARTITION_PREFERENCE
    else:
        default_partition_preference = []
    partition_preference = [
        str(item).strip().lower()
        for item in (gpu_partition_preference if gpu_partition_preference is not None else default_partition_preference)
        if str(item).strip()
    ]

    merged_rows: list[tuple[str, set[str]]] = []
    command_results: dict[str, subprocess.CompletedProcess[str]] = {}
    discovery_commands = {
        "sacctmgr": "if command -v sacctmgr >/dev/null 2>&1; then sacctmgr -nP show assoc where user=$USER format=Account,Partition 2>/dev/null; fi",
        "sshare": "if command -v sshare >/dev/null 2>&1; then sshare -U -u $USER -o Account -n 2>/dev/null | awk 'NF{print $1\"|\"}'; fi",
        "slist": "if command -v slist >/dev/null 2>&1; then slist 2>/dev/null; fi",
    }
    for source, command in discovery_commands.items():
        result = ssh_exec(probe_profile, command, check=False)
        command_results[source] = result
        if result.returncode == 0 and source in {"sacctmgr", "sshare"}:
            merged_rows.extend(parse_account_partition_rows(result.stdout))

    account_partitions: dict[str, set[str]] = {}
    for account, partitions in merged_rows:
        account_partitions.setdefault(account, set()).update(partitions)

    slist_result = command_results.get("slist")
    slist_stdout = str(getattr(slist_result, "stdout", "") or "")
    slist_rows = parse_slist_account_rows(slist_stdout)
    for account in slist_rows:
        account_partitions.setdefault(account, set())

    ordered_accounts = sorted(account_partitions.keys())
    cpu_validated = filter_accounts_by_sbatch_test(
        profile,
        ssh_target,
        ordered_accounts,
        cpu_partition,
        cluster_hint=inferred_cluster,
    )
    gpu_validated = filter_accounts_by_sbatch_test(
        profile,
        ssh_target,
        ordered_accounts,
        gpu_partition,
        cluster_hint=inferred_cluster,
    )
    cpu_validated_set = set(cpu_validated)
    gpu_validated_set = set(gpu_validated)
    cpu_candidates = cpu_validated_set if cpu_validated_set else set(ordered_accounts)
    gpu_candidates = gpu_validated_set if gpu_validated_set else set(ordered_accounts)

    cpu_hints = {cpu_partition.strip().lower()}
    if "cpu" in cpu_partition.strip().lower():
        cpu_hints.add("cpu")
    gpu_hints = {gpu_partition.strip().lower(), "gpu", "ai"}

    cpu_scores: dict[str, int] = {}
    gpu_scores: dict[str, int] = {}
    for account in ordered_accounts:
        partitions = account_partitions.get(account, set())
        slist_metrics = slist_rows.get(account, {})
        cpu_scores[account] = score_account_for_partition(
            account,
            partition=cpu_partition,
            partition_hints=cpu_hints,
            account_partitions=partitions,
            sbatch_validated=set(cpu_validated),
            slist_metrics=slist_metrics,
        )
        gpu_scores[account] = score_account_for_partition(
            account,
            partition=gpu_partition,
            partition_hints=gpu_hints,
            account_partitions=partitions,
            sbatch_validated=set(gpu_validated),
            slist_metrics=slist_metrics,
        )

    cpu_ranked = [item for item in rank_accounts(cpu_scores) if item[0] in cpu_candidates]
    gpu_ranked = [item for item in rank_accounts(gpu_scores) if item[0] in gpu_candidates]

    cpu_account = cpu_ranked[0][0] if cpu_ranked and cpu_ranked[0][1] > 0 else None
    gpu_account = gpu_ranked[0][0] if gpu_ranked and gpu_ranked[0][1] > 0 else None
    cpu_selected_by = "ranked" if cpu_account else ""
    gpu_selected_by = "ranked" if gpu_account else ""

    shared_validated_candidates = sorted(cpu_validated_set & gpu_validated_set)
    if allow_shared_accounts and shared_validated_candidates:
        shared_account = sorted(
            shared_validated_candidates,
            key=lambda name: (-(cpu_scores.get(name, 0) + gpu_scores.get(name, 0)), name),
        )[0]
        cpu_account = shared_account
        gpu_account = shared_account
        cpu_selected_by = "validated_shared"
        gpu_selected_by = "validated_shared"

    prefer_distinct_accounts = (
        not allow_shared_accounts and cpu_partition.strip().lower() != gpu_partition.strip().lower()
    )
    if prefer_distinct_accounts and len(ordered_accounts) > 1 and cpu_account and gpu_account and cpu_account == gpu_account:
        alt_gpu = [item for item in rank_accounts(gpu_scores, exclude={cpu_account}) if item[0] in gpu_candidates]
        alt_cpu = [item for item in rank_accounts(cpu_scores, exclude={gpu_account}) if item[0] in cpu_candidates]
        if alt_gpu and alt_gpu[0][1] > 0:
            gpu_account = alt_gpu[0][0]
            gpu_selected_by = "ranked-distinct"
        elif alt_cpu and alt_cpu[0][1] > 0:
            cpu_account = alt_cpu[0][0]
            cpu_selected_by = "ranked-distinct"

    if not cpu_account:
        candidate_partitions = {account: account_partitions.get(account, set()) for account in sorted(cpu_candidates)}
        cpu_account = choose_account_for_partition(candidate_partitions, cpu_partition)
        if cpu_account:
            cpu_selected_by = "partition-fallback"
    if not gpu_account:
        candidate_partitions = {account: account_partitions.get(account, set()) for account in sorted(gpu_candidates)}
        gpu_account = choose_account_for_partition(candidate_partitions, gpu_partition)
        if gpu_account:
            gpu_selected_by = "partition-fallback"
    if not cpu_account:
        cpu_account = choose_account_by_name(sorted(cpu_candidates), cpu_partition)
        if cpu_account:
            cpu_selected_by = "name-fallback"
    if not gpu_account:
        gpu_account = choose_account_by_name(sorted(gpu_candidates), gpu_partition)
        if gpu_account:
            gpu_selected_by = "name-fallback"

    if not cpu_account and gpu_account and len(ordered_accounts) == 1:
        cpu_account = gpu_account
        cpu_selected_by = "single-account-mirror"
    if not gpu_account and cpu_account and len(ordered_accounts) == 1:
        gpu_account = cpu_account
        gpu_selected_by = "single-account-mirror"

    multi_account = len(ordered_accounts) > 1
    cpu_validation_missing = multi_account and not cpu_validated_set
    gpu_validation_missing = multi_account and not gpu_validated_set

    if cpu_validation_missing and cpu_account and cpu_account not in cpu_validated_set:
        cpu_account = None
        cpu_selected_by = "unset-missing-validation"
    if gpu_validation_missing and gpu_account and gpu_account not in gpu_validated_set:
        gpu_account = None
        gpu_selected_by = "unset-missing-validation"

    preferred_gpu_partition_by_account: dict[str, str] = {}
    for account, metrics in slist_rows.items():
        token = str(metrics.get("preferred_gpu_partition") or "").strip().lower()
        if token:
            preferred_gpu_partition_by_account[account] = token
    preferred_gpu_partition = preferred_gpu_partition_by_account.get(str(gpu_account or ""))
    if not preferred_gpu_partition and gpu_account and partition_preference:
        allowed = discover_account_partitions_by_sbatch_test(
            profile,
            ssh_target,
            str(gpu_account),
            partition_preference,
            cluster_hint=inferred_cluster,
        )
        if allowed:
            preferred_gpu_partition = str(allowed[0]).strip().lower()

    cpu_gap = rank_gap(cpu_ranked)
    gpu_gap = rank_gap(gpu_ranked)
    ambiguous = False
    if not cpu_account or not gpu_account:
        ambiguous = True
    if cpu_validation_missing or gpu_validation_missing:
        ambiguous = True
    if cpu_ranked and len(cpu_ranked) > 1 and cpu_ranked[0][1] == cpu_ranked[1][1] and cpu_selected_by != "validated_shared":
        ambiguous = True
    if gpu_ranked and len(gpu_ranked) > 1 and gpu_ranked[0][1] == gpu_ranked[1][1] and gpu_selected_by != "validated_shared":
        ambiguous = True
    if prefer_distinct_accounts and len(ordered_accounts) > 1 and cpu_account and gpu_account and cpu_account == gpu_account:
        ambiguous = True
    if allow_shared_accounts and shared_validated_candidates and cpu_account and gpu_account and cpu_account != gpu_account:
        ambiguous = True
    confidence_score = 1.0
    if ambiguous:
        confidence_score = 0.35
    elif cpu_selected_by.endswith("fallback") or gpu_selected_by.endswith("fallback"):
        confidence_score = 0.6
    elif cpu_gap <= 10 or gpu_gap <= 10:
        confidence_score = 0.6
    elif cpu_gap <= 30 or gpu_gap <= 30:
        confidence_score = 0.8
    confidence_score = max(0.0, min(1.0, confidence_score))

    reasons: list[str] = []
    if cpu_account:
        reasons.append(f"cpu_account={cpu_account}")
    if gpu_account:
        reasons.append(f"gpu_account={gpu_account}")
    if cpu_validated:
        reasons.append(f"validated_cpu_partition={','.join(cpu_validated)}")
    if gpu_validated:
        reasons.append(f"validated_gpu_partition={','.join(gpu_validated)}")
    if cpu_validation_missing:
        reasons.append("cpu_validation_missing=true")
    if gpu_validation_missing:
        reasons.append("gpu_validation_missing=true")
    if cpu_selected_by:
        reasons.append(f"cpu_selected_by={cpu_selected_by}")
    if gpu_selected_by:
        reasons.append(f"gpu_selected_by={gpu_selected_by}")
    if allow_shared_accounts:
        reasons.append("allow_shared_accounts=true")
    if preferred_gpu_partition:
        reasons.append(f"preferred_gpu_partition={preferred_gpu_partition}")
    if inferred_cluster:
        reasons.append(f"cluster_hint={inferred_cluster}")
    if ambiguous:
        reasons.append("discovery_ambiguous=true")

    return {
        "cpu_account": cpu_account,
        "gpu_account": gpu_account,
        "discovered_accounts": ordered_accounts,
        "validated_for_cpu_partition": cpu_validated,
        "validated_for_gpu_partition": gpu_validated,
        "cpu_scores": cpu_ranked,
        "gpu_scores": gpu_ranked,
        "slist_accounts": sorted(slist_rows.keys()),
        "cpu_selected_by": cpu_selected_by,
        "gpu_selected_by": gpu_selected_by,
        "ambiguous": ambiguous,
        "preferred_gpu_partition": preferred_gpu_partition,
        "preferred_gpu_partition_by_account": preferred_gpu_partition_by_account,
        "confidence_score": confidence_score,
        "decision_reasons": reasons,
    }


def prompt_commands(label: str, current: list[str], *, allow_keep_current: bool = True) -> list[str]:
    if current:
        print(f"{label} current commands:", file=sys.stderr)
        for command in current:
            print(f"  - {command}", file=sys.stderr)
    hint = "Enter to keep current" if allow_keep_current else "required"
    print(f"{label} setup commands (semicolon-separated, {hint}): ", end="", file=sys.stderr, flush=True)
    raw = input().strip()
    if not raw:
        if not allow_keep_current:
            raise ClusterError(f"{label} setup commands are required for custom mode")
        return current
    commands = [item.strip() for item in raw.split(";") if item.strip()]
    if not commands:
        raise ClusterError(f"{label} setup commands cannot be empty")
    return commands


def parse_conda_env_module_commands(text: str) -> list[str]:
    commands: list[str] = []
    pattern = re.compile(r"^\s*\|?\s*(module\s+(?:load|use)\s+[^|]+?)\s*\|?\s*$", re.IGNORECASE)
    for raw_line in text.splitlines():
        match = pattern.match(raw_line)
        if not match:
            continue
        command = re.sub(r"\s+", " ", match.group(1).strip())
        if re.match(r"^module\s+load\s+use\.own(?:\s|$)", command, re.IGNORECASE):
            command = "module use $HOME/privatemodules"
        if command and command not in commands:
            commands.append(command)
    return commands


def compose_profile_setup_commands(
    module_commands: list[str],
    *,
    include_gpu_modtree: bool = True,
    include_gpu_unset_ld_library_path: bool = True,
) -> tuple[list[str], list[str]]:
    if not module_commands:
        raise ClusterError("No module commands available to build setup_commands")

    def dedupe(items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            token = item.strip()
            if token and token not in out:
                out.append(token)
        return out

    cpu_setup = dedupe(["module --force purge", *module_commands])
    gpu_setup_parts = ["module --force purge"]
    if include_gpu_modtree:
        gpu_setup_parts.append("module load modtree/gpu")
    gpu_setup_parts.extend(module_commands)
    if include_gpu_unset_ld_library_path:
        gpu_setup_parts.append("unset LD_LIBRARY_PATH")
    gpu_setup = dedupe(gpu_setup_parts)
    return cpu_setup, gpu_setup


def normalize_setup_commands_for_cluster(commands: list[str], cluster_name: str) -> list[str]:
    normalized: list[str] = []
    token_cluster = normalize_cluster_name(cluster_name)
    for item in commands:
        command = str(item).strip()
        if not command:
            continue
        if token_cluster == "gilbreth" and re.match(r"^\s*module\s+load\s+modtree/gpu(?:\s|$)", command, re.IGNORECASE):
            command = "module load modtree/gpu >/dev/null 2>&1 || true"
        normalized.append(command)

    if token_cluster == "gilbreth":
        has_external = any(
            re.match(r"^\s*module\s+load\s+external(?:\s|$)", item, re.IGNORECASE) for item in normalized
        )
        requires_external = any(
            re.match(r"^\s*module\s+load\s+(?:conda(?:-env/|/|\s|$)|conda-env/)", item, re.IGNORECASE)
            for item in normalized
        )
        if requires_external and not has_external:
            insert_at = 0
            if normalized and re.match(r"^\s*module\s+(?:--force\s+)?purge\s*$", normalized[0], re.IGNORECASE):
                insert_at = 1
            normalized.insert(insert_at, "module load external")

    return normalized


def bootstrap_conda_env_module_commands(
    profile: dict[str, Any],
    *,
    ssh_target: str,
    env_name: str | None,
    env_prefix: str | None,
    env_module_dir: str | None,
    env_jupyter: bool,
) -> dict[str, Any]:
    if not env_name and not env_prefix:
        raise ClusterError("Bootstrap env requires either env_name (-n) or env_prefix (-p)")

    bootstrap_profile = copy.deepcopy(profile)
    bootstrap_profile["ssh_target"] = ssh_target

    module_init_scripts = [str(item).strip() for item in profile.get("module_init_scripts", []) if str(item).strip()]

    remote_root = normalize_remote_root(str(profile.get("remote_root", "")), bootstrap_profile)
    prefix_base = str(PurePosixPath(remote_root).parent).rstrip("/")

    def quota_or_home_prefix_error(output: str) -> bool:
        lowered = output.lower()
        return (
            "disk quota exceeded" in lowered
            or ("unable to create prefix directory" in lowered and "/home/" in lowered)
            or ("insufficient permissions" in lowered and "/home/" in lowered)
        )

    def build_create_args(
        *,
        name: str | None,
        prefix: str | None,
        module_dir: str | None,
    ) -> list[str]:
        args = ["conda-env-mod", "create"]
        if prefix:
            args.extend(["-p", prefix])
        elif name:
            args.extend(["-n", name])
        if module_dir:
            args.extend(["-m", module_dir])
        if env_jupyter:
            args.append("--jupyter")
        return args

    def run_create(
        create_args: list[str],
        *,
        allow_home_fallback: bool,
    ) -> tuple[subprocess.CompletedProcess[str], str, list[str]]:
        remote_lines = [
            "set -euo pipefail",
            *module_init_block(module_init_scripts),
        ]
        if allow_home_fallback:
            remote_lines.extend(
                [
                    # Some clusters enforce strict home quotas; keep conda metadata/cache writes off $HOME when needed.
                    'if [ -n "${SCRATCH:-}" ] && [ -n "${HOME:-}" ]; then',
                    '  __codex_home_probe="${HOME}/.codex-bootstrap-writecheck.$$"',
                    '  if ! ( : > "$__codex_home_probe" ) >/dev/null 2>&1; then',
                    '    export HOME="${SCRATCH:-/tmp}/.codex-home"',
                    "  else",
                    '    rm -f "$__codex_home_probe" >/dev/null 2>&1 || true',
                    "  fi",
                    "fi",
                    'mkdir -p "${HOME:-/tmp}"',
                ]
            )
        remote_lines.extend(
            [
            "if module --force purge >/dev/null 2>&1 && module load conda >/dev/null 2>&1; then",
            "  :",
            "elif module --force purge >/dev/null 2>&1 && module load external >/dev/null 2>&1 && module load conda >/dev/null 2>&1; then",
            "  :",
            "elif module --force purge >/dev/null 2>&1 && module load anaconda >/dev/null 2>&1; then",
            "  :",
            "else",
            "  echo 'cluster-slurm: unable to load a conda module; tried conda, external+conda, anaconda.' >&2",
            "  exit 97",
            "fi",
            # Keep Conda package cache off home quotas by default.
            'if [ -z "${XDG_CACHE_HOME:-}" ] || [[ "${XDG_CACHE_HOME}" == "${HOME}"* ]]; then export XDG_CACHE_HOME="${SCRATCH:-/tmp}/.cache"; fi',
            'mkdir -p "$XDG_CACHE_HOME"',
            'if [ -z "${CONDA_PKGS_DIRS:-}" ] || [[ "${CONDA_PKGS_DIRS}" == "${HOME}"* ]]; then export CONDA_PKGS_DIRS="${SCRATCH:-/tmp}/.conda-pkgs"; fi',
            'mkdir -p "$CONDA_PKGS_DIRS"',
            'if [ -z "${TMPDIR:-}" ] || [[ "${TMPDIR}" == "${HOME}"* ]]; then export TMPDIR="${SCRATCH:-/tmp}/.tmp"; fi',
            'mkdir -p "$TMPDIR"',
            "export CONDA_ALWAYS_YES=true",
            " ".join(shlex.quote(token) for token in create_args),
            ]
        )
        remote_command = "\n".join(line for line in remote_lines if line is not None).strip()
        result = ssh_exec(bootstrap_profile, remote_command, check=False)
        merged_output = "\n".join(part for part in [result.stdout, result.stderr] if part).strip()
        module_commands = parse_conda_env_module_commands(merged_output)
        return result, merged_output, module_commands

    create_args = build_create_args(
        name=str(env_name) if env_name else None,
        prefix=env_prefix,
        module_dir=env_module_dir,
    )

    result, merged_output, module_commands = run_create(create_args, allow_home_fallback=False)
    fallback_env_prefix: str | None = None
    fallback_module_dir: str | None = None

    retry_with_scratch_prefix = quota_or_home_prefix_error(merged_output)

    if result.returncode != 0 and not env_prefix and env_name and retry_with_scratch_prefix:
        fallback_env_prefix = f"{prefix_base}/codex-envs/{env_name}"
        retry_module_dir = env_module_dir
        if not retry_module_dir:
            fallback_module_dir = f"{prefix_base}/codex-modules"
            retry_module_dir = fallback_module_dir
        retry_args = build_create_args(name=None, prefix=fallback_env_prefix, module_dir=retry_module_dir)
        result, merged_output, module_commands = run_create(retry_args, allow_home_fallback=True)
        retry_with_scratch_prefix = quota_or_home_prefix_error(merged_output)

    if result.returncode != 0 and retry_with_scratch_prefix and not env_module_dir:
        fallback_module_dir = f"{prefix_base}/codex-modules"
        module_retry_prefix = fallback_env_prefix or env_prefix
        if not module_retry_prefix and env_name:
            module_retry_prefix = f"{prefix_base}/codex-envs/{env_name}"
            fallback_env_prefix = module_retry_prefix
        if module_retry_prefix and not env_prefix and env_name:
            cleanup_cmd = f"rm -rf {shlex.quote(module_retry_prefix)}"
            ssh_exec(bootstrap_profile, cleanup_cmd, check=False)
        retry_args = build_create_args(
            name=None if module_retry_prefix else (str(env_name) if env_name else None),
            prefix=module_retry_prefix,
            module_dir=fallback_module_dir,
        )
        result, merged_output, module_commands = run_create(retry_args, allow_home_fallback=True)

    if result.returncode != 0:
        raise ClusterError(
            "conda-env-mod create failed during setup bootstrap. "
            f"Return code: {result.returncode}. stdout/stderr:\n{merged_output}"
        )
    if not module_commands:
        raise ClusterError(
            "Unable to parse module load instructions from conda-env-mod output. "
            "Run conda-env-mod manually once and provide setup_commands explicitly."
        )

    return {
        "module_commands": module_commands,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "env_prefix_used": fallback_env_prefix or env_prefix,
        "env_module_dir_used": fallback_module_dir or env_module_dir,
    }


def ensure_known_profile(cfg: dict[str, Any], profile_id: str) -> dict[str, Any]:
    profiles = cfg.get("profiles")
    if not isinstance(profiles, dict):
        raise ClusterError("Config 'profiles' must be an object")
    profile = profiles.get(profile_id)
    if not isinstance(profile, dict):
        raise ClusterError(f"Missing required profile: {profile_id}")
    return profile


def maybe_update_default_routing(cfg: dict[str, Any], cpu_profile_id: str, gpu_profile_id: str, *, force: bool = False) -> bool:
    current_default = str(cfg.get("default_profile") or "").strip()
    routing = cfg.get("routing") if isinstance(cfg.get("routing"), dict) else {}
    current_gpu = str(cfg.get("gpu_profile") or routing.get("gpu_profile") or "").strip()

    def unresolved(profile_id: str) -> bool:
        if not profile_id:
            return True
        try:
            profile = ensure_known_profile(cfg, profile_id)
        except ClusterError:
            return True
        return bool(profile_setup_issues(profile))

    should_update = force or unresolved(current_default) or unresolved(current_gpu)
    if not should_update:
        return False

    changed = False
    if current_default != cpu_profile_id:
        cfg["default_profile"] = cpu_profile_id
        changed = True
    if current_gpu != gpu_profile_id:
        cfg["gpu_profile"] = gpu_profile_id
        changed = True
    return changed


def cmd_setup(cfg: dict[str, Any], args: argparse.Namespace, config_path: Path | None) -> dict[str, Any]:
    target = resolve_config_path(config_path)
    if config_path is None and not target.exists():
        write_default_config(target)
        cfg = copy.deepcopy(DEFAULT_CONFIG)

    cluster_name = normalize_cluster_name(getattr(args, "cluster", None))
    preset = cluster_setup_preset(cluster_name)
    display_name = str(preset["display_name"])
    ssh_example = str(preset["ssh_example"])
    cpu_profile_id = str(preset["cpu_profile"])
    gpu_profile_id = str(preset["gpu_profile"])
    discover_gpu_partition = bool(preset.get("discover_gpu_partition", False))
    allow_shared_accounts = bool(preset.get("allow_shared_accounts", False))
    gpu_partition_preference = [
        str(item).strip().lower()
        for item in preset.get("gpu_partition_preference", GILBRETH_PARTITION_PREFERENCE)
        if str(item).strip()
    ] if discover_gpu_partition else []
    custom_cpu_example = [str(item).strip() for item in preset.get("custom_cpu_example", CUSTOM_CPU_EXAMPLE)]
    custom_gpu_example = [str(item).strip() for item in preset.get("custom_gpu_example", CUSTOM_GPU_EXAMPLE)]

    cpu_profile = ensure_known_profile(cfg, cpu_profile_id)
    gpu_profile = ensure_known_profile(cfg, gpu_profile_id)

    cpu_setup_current = [str(item).strip() for item in cpu_profile.get("setup_commands", []) if str(item).strip()]
    gpu_setup_current = [str(item).strip() for item in gpu_profile.get("setup_commands", []) if str(item).strip()]

    non_interactive = bool(args.non_interactive)
    requires_initial_setup = bool(profile_setup_issues(cpu_profile) or profile_setup_issues(gpu_profile))

    if requires_initial_setup and not non_interactive and not sys.stdin.isatty():
        raise ClusterError(
            "Initial profile setup requires an interactive terminal. "
            f"Run `{SETUP_COMMAND_HINT}` in a terminal and enter values directly."
        )

    ssh_current = str(cpu_profile.get("ssh_target", "")).strip()
    cpu_account_current = str((cpu_profile.get("slurm_defaults") or {}).get("account", "")).strip()
    gpu_account_current = str((gpu_profile.get("slurm_defaults") or {}).get("account", "")).strip()

    ssh_target = str(args.ssh_target or "").strip()
    cpu_account = str(args.cpu_account or "").strip()
    gpu_account = str(args.gpu_account or "").strip()

    if not ssh_target and non_interactive and is_placeholder_ssh_target(ssh_current):
        raise ClusterError("Missing --ssh-target for setup --non-interactive")

    if not ssh_target:
        if non_interactive:
            ssh_target = ssh_current
        else:
            print(f"Cluster setup for {display_name} profiles", file=sys.stderr)
            print(f"Example ssh target: {ssh_example}", file=sys.stderr)
            ssh_target = prompt_text("SSH target for cluster login", current=ssh_current)

    slurm_cpu_defaults = cpu_profile.get("slurm_defaults") if isinstance(cpu_profile.get("slurm_defaults"), dict) else {}
    slurm_gpu_defaults = gpu_profile.get("slurm_defaults") if isinstance(gpu_profile.get("slurm_defaults"), dict) else {}
    cpu_partition = str(getattr(args, "cpu_partition", "") or "").strip()
    gpu_partition = str(getattr(args, "gpu_partition", "") or "").strip()
    if not cpu_partition:
        cpu_partition = str(slurm_cpu_defaults.get("partition", "cpu")).strip() or "cpu"
    if not gpu_partition:
        gpu_partition = str(slurm_gpu_defaults.get("partition", "ai")).strip() or "ai"

    auto_discovery: dict[str, Any] | None = None
    if ssh_target and (not cpu_account or not gpu_account):
        cache_key = "::".join(
            [
                "discover",
                cluster_name,
                ssh_target.lower(),
                cpu_partition.lower(),
                gpu_partition.lower(),
            ]
        )
        refresh_discovery = bool(getattr(args, "refresh_discovery", False))
        allow_cache = config_path is None
        auto_discovery = None if (refresh_discovery or not allow_cache) else cache_get_discovery(cfg, config_path, cache_key)
        if auto_discovery is None:
            auto_discovery = discover_slurm_accounts(
                cpu_profile,
                ssh_target,
                cpu_partition,
                gpu_partition,
                cluster_hint=cluster_name,
                gpu_partition_preference=gpu_partition_preference,
                allow_shared_accounts=allow_shared_accounts,
            )
            if allow_cache:
                cache_put_discovery(cfg, config_path, cache_key, auto_discovery)
        discovered_cpu = str(auto_discovery.get("cpu_account") or "").strip()
        discovered_gpu = str(auto_discovery.get("gpu_account") or "").strip()
        discovery_ambiguous = bool(auto_discovery.get("ambiguous"))
        confidence_score = float(auto_discovery.get("confidence_score", 0.0))
        discovered_gpu_partition = str(auto_discovery.get("preferred_gpu_partition") or "").strip()

        if allow_shared_accounts and discovered_gpu and not discovered_cpu:
            discovered_cpu = discovered_gpu
        if allow_shared_accounts and discovered_cpu and discovered_gpu and discovered_cpu == discovered_gpu:
            discovery_ambiguous = False

        if discover_gpu_partition and not str(getattr(args, "gpu_partition", "") or "").strip() and discovered_gpu_partition:
            gpu_partition = discovered_gpu_partition

        if not discovery_ambiguous:
            if not cpu_account and discovered_cpu:
                cpu_account = discovered_cpu
            if not gpu_account and discovered_gpu:
                gpu_account = discovered_gpu
        if not non_interactive and confidence_score >= 0.6 and discovered_cpu and discovered_gpu:
            print(
                f"Inference confidence: {confidence_score:.2f}",
                file=sys.stderr,
            )
            if confidence_score < 0.75:
                confirm = prompt_choice(
                    "Use inferred accounts?",
                    [
                        ("yes", "Accept inferred CPU/GPU accounts"),
                        ("no", "Enter accounts manually"),
                    ],
                    default="yes",
                )
                if confirm == "no":
                    cpu_account = ""
                    gpu_account = ""
        if not non_interactive and auto_discovery.get("discovered_accounts"):
            print(
                "Discovered SLURM accounts: " + ", ".join(auto_discovery["discovered_accounts"]),
                file=sys.stderr,
            )
            if discovered_cpu:
                print(f"Auto-selected CPU account: {discovered_cpu}", file=sys.stderr)
            if discovered_gpu:
                print(f"Auto-selected GPU account: {discovered_gpu}", file=sys.stderr)
            if discover_gpu_partition and discovered_gpu_partition:
                print(f"Auto-selected GPU partition: {discovered_gpu_partition}", file=sys.stderr)
            if discovery_ambiguous:
                print("Account detection is ambiguous; manual confirmation may be required.", file=sys.stderr)
            reasons = auto_discovery.get("decision_reasons")
            if isinstance(reasons, list) and reasons:
                print("Discovery reasons: " + "; ".join(str(item) for item in reasons), file=sys.stderr)

    if not cpu_account:
        if non_interactive and is_placeholder_account(cpu_account_current):
            raise ClusterError("Missing --cpu-account and unable to auto-discover CPU account.")
        cpu_current_for_prompt = "" if is_placeholder_account(cpu_account_current) else cpu_account_current
        cpu_account = cpu_account_current if non_interactive else prompt_text("CPU SLURM account", current=cpu_current_for_prompt)
    if not gpu_account:
        if non_interactive and is_placeholder_account(gpu_account_current):
            raise ClusterError("Missing --gpu-account and unable to auto-discover GPU account.")
        gpu_current_for_prompt = "" if is_placeholder_account(gpu_account_current) else gpu_account_current
        gpu_account = gpu_account_current if non_interactive else prompt_text("GPU SLURM account", current=gpu_current_for_prompt)

    explicit_cpu_setup = [str(item).strip() for item in getattr(args, "cpu_setup_command", []) if str(item).strip()]
    explicit_gpu_setup = [str(item).strip() for item in getattr(args, "gpu_setup_command", []) if str(item).strip()]

    cpu_setup = explicit_cpu_setup if explicit_cpu_setup else cpu_setup_current
    gpu_setup = explicit_gpu_setup if explicit_gpu_setup else gpu_setup_current

    setup_mode = normalize_setup_mode(getattr(args, "setup_mode", None))
    if not setup_mode:
        if explicit_cpu_setup or explicit_gpu_setup:
            setup_mode = "custom"
        elif non_interactive:
            raise ClusterError(
                "Environment setup mode is required. "
                "Choose setup your own environment (`custom`) "
                "or set up a new environment used from next run (`bootstrap-env`)."
            )
        else:
            setup_mode = prompt_choice(
                "Environment setup mode:",
                [
                    ("custom", "Setup your own environment (enter CPU/GPU commands manually)"),
                    ("bootstrap-env", "Set up a new env now, and use it starting next run"),
                ],
                default="bootstrap-env",
            )
    if setup_mode not in {"custom", "bootstrap-env"}:
        raise ClusterError(
            "Invalid environment setup mode. "
            "Use setup your own environment (`custom`) "
            "or set up a new environment used from next run (`bootstrap-env`)."
        )

    bootstrap_result: dict[str, Any] | None = None

    if setup_mode == "custom":
        if non_interactive and bool(explicit_cpu_setup) != bool(explicit_gpu_setup):
            raise ClusterError(
                "Setup your own environment mode (`custom`) with --non-interactive "
                "requires both --cpu-setup-command and --gpu-setup-command when overriding defaults."
            )
        if not explicit_cpu_setup:
            if not non_interactive:
                print("Custom environment example commands:", file=sys.stderr)
                print("CPU profile example:", file=sys.stderr)
                for line in custom_cpu_example:
                    print(f"  - {line}", file=sys.stderr)
            cpu_setup = cpu_setup_current if non_interactive else prompt_commands(
                "CPU profile", cpu_setup_current, allow_keep_current=False
            )
        if not explicit_gpu_setup:
            if not non_interactive:
                print("GPU profile example:", file=sys.stderr)
                for line in custom_gpu_example:
                    print(f"  - {line}", file=sys.stderr)
            gpu_setup = gpu_setup_current if non_interactive else prompt_commands(
                "GPU profile", gpu_setup_current, allow_keep_current=False
            )
        validate_custom_setup_commands(
            cpu_setup,
            gpu_setup,
            cpu_example=custom_cpu_example,
            gpu_example=custom_gpu_example,
        )

    if setup_mode == "bootstrap-env":
        env_name = str(getattr(args, "env_name", "") or "").strip()
        env_prefix = str(getattr(args, "env_prefix", "") or "").strip()
        env_module_dir = str(getattr(args, "env_module_dir", "") or "").strip()
        env_jupyter = bool(getattr(args, "env_jupyter", False))

        if not non_interactive:
            print("Bootstrap a cluster Conda environment via conda-env-mod.", file=sys.stderr)
            print(
                "Provide either env name (-n, stored under $HOME) or env prefix (-p, absolute path).",
                file=sys.stderr,
            )
            env_prefix = prompt_text(
                "Conda env prefix path (-p, optional)",
                current=env_prefix,
                required=False,
            ).strip()
            if not env_prefix:
                env_name = prompt_text(
                    "Conda env name (-n)",
                    current=env_name or "mypackages",
                ).strip()
            env_module_dir = prompt_text(
                "Module file directory (-m, optional)",
                current=env_module_dir,
                required=False,
            ).strip()
            env_jupyter_choice = prompt_choice(
                "Create Jupyter kernel with this env?",
                [
                    ("no", "Skip Jupyter kernel creation"),
                    ("yes", "Enable --jupyter during conda-env-mod create"),
                ],
                default="no",
            )
            env_jupyter = env_jupyter_choice == "yes"

        bootstrap_result = bootstrap_conda_env_module_commands(
            cpu_profile,
            ssh_target=ssh_target,
            env_name=env_name or None,
            env_prefix=env_prefix or None,
            env_module_dir=env_module_dir or None,
            env_jupyter=env_jupyter,
        )
        boot_cpu_setup, boot_gpu_setup = compose_profile_setup_commands(
            bootstrap_result["module_commands"],
            include_gpu_modtree=bool(preset.get("bootstrap_gpu_modtree", True)),
            include_gpu_unset_ld_library_path=bool(preset.get("bootstrap_gpu_unset_ld_library_path", True)),
        )
        if not explicit_cpu_setup:
            cpu_setup = boot_cpu_setup
        if not explicit_gpu_setup:
            gpu_setup = boot_gpu_setup

    if is_placeholder_ssh_target(ssh_target):
        raise ClusterError(f"Invalid ssh_target; provide a real login target like {ssh_example}")
    if is_placeholder_account(cpu_account):
        raise ClusterError("Invalid CPU account; provide a real SLURM account.")
    if is_placeholder_account(gpu_account):
        raise ClusterError("Invalid GPU account; provide a real SLURM account.")
    if not cpu_setup:
        raise ClusterError("CPU setup commands cannot be empty")
    if not gpu_setup:
        raise ClusterError("GPU setup commands cannot be empty")

    cpu_setup = normalize_setup_commands_for_cluster(cpu_setup, cluster_name)
    gpu_setup = normalize_setup_commands_for_cluster(gpu_setup, cluster_name)

    cpu_profile["ssh_target"] = ssh_target
    gpu_profile["ssh_target"] = ssh_target
    cpu_profile["setup_commands"] = cpu_setup
    gpu_profile["setup_commands"] = gpu_setup
    cpu_slurm_defaults = cpu_profile.setdefault("slurm_defaults", {})
    gpu_slurm_defaults = gpu_profile.setdefault("slurm_defaults", {})
    cpu_slurm_defaults["account"] = cpu_account
    gpu_slurm_defaults["account"] = gpu_account
    cpu_slurm_defaults["partition"] = cpu_partition
    gpu_slurm_defaults["partition"] = gpu_partition

    cpu_slurm_defaults.update(apply_cluster_header_requirements(cpu_profile_id, cpu_slurm_defaults))
    gpu_slurm_defaults.update(apply_cluster_header_requirements(gpu_profile_id, gpu_slurm_defaults))

    default_routing_updated = maybe_update_default_routing(
        cfg,
        cpu_profile_id,
        gpu_profile_id,
        force=bool(getattr(args, "set_default_routing", False)),
    )

    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    result: dict[str, Any] = {
        "config_path": str(target),
        "dry_run": dry_run,
        "updated": {
            "cluster": cluster_name,
            "cpu_profile": cpu_profile_id,
            "gpu_profile": gpu_profile_id,
            "ssh_target": ssh_target,
            "cpu_account": cpu_account,
            "gpu_account": gpu_account,
            "cpu_partition": cpu_partition,
            "gpu_partition": gpu_partition,
            "setup_mode": setup_mode,
            "cpu_setup_commands": cpu_setup,
            "gpu_setup_commands": gpu_setup,
        },
        "default_routing_updated": default_routing_updated,
        "next_step": "Run doctor to validate connectivity and scheduler commands.",
    }

    if auto_discovery and auto_discovery.get("discovered_accounts"):
        result["account_discovery"] = auto_discovery

    if bootstrap_result is not None:
        result["bootstrap"] = {
            "module_commands": bootstrap_result["module_commands"],
            "env_prefix_used": bootstrap_result.get("env_prefix_used"),
        }

    if args.doctor:
        doctor_profiles: list[dict[str, Any]] = []
        checked: set[str] = set()
        for profile_id in (cpu_profile_id, gpu_profile_id):
            if profile_id in checked:
                continue
            checked.add(profile_id)
            report = cmd_doctor(cfg, argparse.Namespace(profile=profile_id))
            doctor_profiles.extend(report.get("profiles", []))
        result["doctor"] = {
            "profiles": doctor_profiles,
            "ok": all(bool(item.get("ok")) for item in doctor_profiles),
        }

    return result


def cmd_list_profiles(cfg: dict[str, Any], _args: argparse.Namespace) -> dict[str, Any]:
    profiles = cfg.get("profiles") if isinstance(cfg.get("profiles"), dict) else {}
    default_profile = str(cfg.get("default_profile") or "")
    gpu_profile = str(cfg.get("gpu_profile") or (cfg.get("routing", {}) if isinstance(cfg.get("routing"), dict) else {}).get("gpu_profile") or "")

    rows = []
    for pid in sorted(profiles.keys()):
        profile = ensure_profile(cfg, pid, require_configured=False)
        slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
        rows.append(
            {
                "id": pid,
                "ssh_target": profile.get("ssh_target"),
                "remote_root": profile.get("remote_root"),
                "partition": slurm_defaults.get("partition"),
                "account": slurm_defaults.get("account"),
                "configured": len(profile_setup_issues(profile)) == 0,
                "default": pid == default_profile,
                "gpu_profile": pid == gpu_profile,
            }
        )
    return {
        "profiles": rows,
        "default_profile": default_profile,
        "gpu_profile": gpu_profile,
    }


def cmd_doctor(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    profiles = [args.profile] if args.profile else sorted((cfg.get("profiles") if isinstance(cfg.get("profiles"), dict) else {}).keys())
    if not profiles:
        raise ClusterError("No profiles configured")

    report = []
    checking_all_profiles = not bool(args.profile)
    for pid in profiles:
        profile = ensure_profile(cfg, pid, require_configured=not checking_all_profiles)
        if checking_all_profiles:
            issues = profile_setup_issues(profile)
            if issues:
                report.append(
                    {
                        "profile": pid,
                        "ssh_target": profile.get("ssh_target"),
                        "ok": False,
                        "skipped": True,
                        "issues": issues,
                        "checks": [],
                    }
                )
                continue
        remote_root = normalize_remote_root(str(profile["remote_root"]), profile)

        checks = []

        def probe(name: str, command: str) -> None:
            result = ssh_exec(profile, command, check=False)
            checks.append(
                {
                    "name": name,
                    "ok": result.returncode == 0,
                    "returncode": result.returncode,
                    "stdout": result.stdout.strip(),
                    "stderr": result.stderr.strip(),
                }
            )

        probe("ssh_connectivity", "echo cluster-slurm-ok")
        probe("remote_root_writable", f"mkdir -p {shlex.quote(remote_root)} && test -w {shlex.quote(remote_root)}")
        probe("sbatch", "command -v sbatch")
        probe("squeue", "command -v squeue")
        probe("sacct", "command -v sacct")
        probe("scancel", "command -v scancel")

        pycmd = str(profile.get("python_command", "python3")).strip() or "python3"
        probe("python_command", f"command -v {shlex.quote(pycmd)}")

        report.append(
            {
                "profile": pid,
                "ssh_target": profile.get("ssh_target"),
                "ok": all(item["ok"] for item in checks),
                "checks": checks,
            }
        )

    checked_profiles = [item for item in report if not item.get("skipped")]
    return {
        "profiles": report,
        "ok": bool(checked_profiles) and all(item["ok"] for item in checked_profiles),
    }


def cmd_init_run(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    profile_id, _profile, selected_by = resolve_profile(cfg, args.profile, "", [])
    run_id = validate_run_id(args.run_id) if args.run_id else generate_run_id(args.prefix)
    run = create_run(cfg, cwd, run_id, profile_id, selected_by)
    return {"run": run}


def cmd_upload(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, validate_run_id(args.run_id))
    profile = ensure_profile(cfg, str(run["profile_id"]))

    if not args.local_path:
        raise ClusterError("upload requires at least one --local-path")

    remote_base = str(run["remote_run_dir"])
    if args.remote_subdir:
        remote_base = f"{remote_base.rstrip('/')}/{args.remote_subdir.strip('/')}"
        ssh_exec(profile, f"mkdir -p {shlex.quote(remote_base)}")

    uploaded = []
    for item in args.local_path:
        local = Path(item).expanduser()
        if not local.is_absolute():
            local = (cwd / local).resolve()
        if not local.exists():
            raise ClusterError(f"Local path does not exist: {local}")
        remote = f"{remote_base.rstrip('/')}/{local.name}"
        scp_upload(profile, local, remote)
        uploaded.append({"local": str(local), "remote": remote})

    run.setdefault("history", []).append({"event": "upload", "at": now_utc(), "files": uploaded})
    save_run(cfg, cwd, run)
    return {"run_id": run["run_id"], "uploaded": uploaded}


def cmd_render_job(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, validate_run_id(args.run_id))
    profile = ensure_profile(cfg, str(run["profile_id"]))

    commands = args.command
    if not commands:
        raise ClusterError("render-job requires at least one --command")

    enforce_env_policy(cfg, commands, args.allow_env_override, args.setup_command, args.module)

    slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
    header_overrides = parse_key_values(args.header)
    header = merge_header(slurm_defaults, header_overrides)
    header = apply_cluster_header_requirements(str(run["profile_id"]), header)

    setup_commands = [str(x).strip() for x in profile.get("setup_commands", []) if str(x).strip()]
    setup_commands.extend(str(x).strip() for x in args.setup_command if str(x).strip())

    modules = [str(x).strip() for x in args.module if str(x).strip()]
    if not modules:
        modules = [str(x).strip() for x in header.get("modules", []) if str(x).strip()]

    module_init_scripts = [str(x).strip() for x in profile.get("module_init_scripts", []) if str(x).strip()]

    lines = ["#!/bin/bash -l" if profile.get("login_shell") else "#!/bin/bash"]
    lines.extend(render_header_lines(header))
    lines.append("")
    lines.append("set -euo pipefail")
    lines.append("")

    if setup_commands or modules:
        lines.extend(module_init_block(module_init_scripts))

    lines.extend(setup_commands)
    lines.extend(f"module load {module}" for module in modules)
    if setup_commands or modules:
        lines.append("")

    lines.extend(commands)

    script_text = "\n".join(lines).rstrip() + "\n"
    script_name = validate_script_name(args.script_name)

    local_script = run_dir(cfg, cwd, str(run["run_id"])) / script_name
    local_script.write_text(script_text, encoding="utf-8")

    remote_script = f"{str(run['remote_run_dir']).rstrip('/')}/{script_name}"
    scp_upload(profile, local_script, remote_script)

    run["script_name"] = script_name
    run["commands"] = commands
    run["header"] = header
    run.setdefault("history", []).append(
        {
            "event": "render_job",
            "at": now_utc(),
            "script_name": script_name,
            "local_script": str(local_script),
            "remote_script": remote_script,
        }
    )
    save_run(cfg, cwd, run)
    append_run_event(
        cfg,
        cwd,
        str(run["run_id"]),
        "job_rendered",
        {"script_name": script_name, "remote_script": remote_script},
    )

    return {
        "run_id": run["run_id"],
        "script_name": script_name,
        "local_script": str(local_script),
        "remote_script": remote_script,
    }


def cmd_submit_job(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, validate_run_id(args.run_id))
    profile = ensure_profile(cfg, str(run["profile_id"]))

    script_name = validate_script_name(str(args.script_name or run.get("script_name") or ""))
    if not script_name:
        raise ClusterError("No script found for run. Render a job first or pass --script-name.")

    submit_args = [str(x).strip() for x in profile.get("submit_args", []) if str(x).strip()]
    submit_args.extend(str(x).strip() for x in args.submit_arg if str(x).strip())
    submit_args = validate_submit_args(submit_args)

    def sbatch_test_only() -> subprocess.CompletedProcess[str]:
        test_cmd = (
            f"cd {shlex.quote(str(run['remote_run_dir']))} && "
            f"sbatch --test-only {' '.join(shlex.quote(x) for x in submit_args)} {shlex.quote(str(script_name))}"
        )
        return ssh_exec(profile, test_cmd, check=False)

    test_result = sbatch_test_only()
    merged_test_output = "\n".join([test_result.stdout, test_result.stderr]).strip()
    applied_fixes: list[str] = []
    if test_result.returncode != 0:
        header = run.get("header") if isinstance(run.get("header"), dict) else {}
        partition = str(header.get("partition", "")).strip().lower()
        profile_id = str(run.get("profile_id") or profile.get("id") or "").strip()
        required_header = apply_cluster_header_requirements(profile_id, header)
        scaled_cpus = parse_scaled_cpu_requirement(merged_test_output)
        if scaled_cpus is not None:
            current_cpus = parse_positive_int(required_header.get("cpus_per_task"))
            if current_cpus is None or current_cpus < scaled_cpus:
                required_header["cpus_per_task"] = scaled_cpus
        if required_header != header:
            had_gpu_request = header_has_gpu_request(header)
            has_gpu_request = header_has_gpu_request(required_header)
            old_cpus = parse_positive_int(header.get("cpus_per_task"))
            new_cpus = parse_positive_int(required_header.get("cpus_per_task"))
            repair_header_entries = [
                f"{k}={v}"
                for k, v in required_header.items()
                if not isinstance(v, (list, dict, tuple, set))
            ]
            repair_args = argparse.Namespace(
                run_id=str(run["run_id"]),
                command=list(run.get("commands") or []),
                script_name=script_name,
                header=repair_header_entries,
                setup_command=[],
                module=[],
                allow_env_override=False,
            )
            cmd_render_job(cfg, cwd, repair_args)
            run = load_run(cfg, cwd, str(run["run_id"]))
            if partition_requires_gpu_request(partition) and not had_gpu_request and has_gpu_request:
                applied_fixes.append("added_header_gres_gpu_1")
            if (
                new_cpus is not None
                and (partition in BELL_GPU_PARTITIONS or partition in GAUTSCHI_GPU_PARTITIONS or scaled_cpus is not None)
                and (old_cpus is None or old_cpus < new_cpus)
            ):
                applied_fixes.append(f"raised_cpus_per_task_to_{new_cpus}")
            test_result = sbatch_test_only()
            merged_test_output = "\n".join([test_result.stdout, test_result.stderr]).strip()

    if test_result.returncode != 0:
        raise ClusterError(
            "Submit pre-validation failed (sbatch --test-only). "
            f"stderr/stdout:\n{merged_test_output}",
            code=ERROR_CODES["submit_validation_failed"],
            details={
                "run_id": run.get("run_id"),
                "script_name": script_name,
                "submit_args": submit_args,
            },
        )

    cmd = (
        f"cd {shlex.quote(str(run['remote_run_dir']))} && "
        f"sbatch {' '.join(shlex.quote(x) for x in submit_args)} {shlex.quote(str(script_name))}"
    )
    result = ssh_exec(profile, cmd)
    job_id = parse_sbatch_output(result.stdout)

    run["job_id"] = job_id
    run.setdefault("history", []).append(
        {
            "event": "submit_job",
            "at": now_utc(),
            "job_id": job_id,
            "applied_fixes": applied_fixes,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    )
    save_run(cfg, cwd, run)
    append_run_event(
        cfg,
        cwd,
        str(run["run_id"]),
        "job_submitted",
        {"job_id": job_id, "script_name": script_name, "applied_fixes": applied_fixes},
    )

    return {
        "run_id": run["run_id"],
        "job_id": job_id,
        "applied_fixes": applied_fixes,
        "submit_validation": {
            "ok": True,
            "test_only_stdout": test_result.stdout.strip(),
            "test_only_stderr": test_result.stderr.strip(),
        },
        "submit_stdout": result.stdout.strip(),
    }


def cmd_status(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.run_id:
        run = load_run(cfg, cwd, args.run_id)
        profile = ensure_profile(cfg, str(run["profile_id"]))
        job_id = str(args.job_id or run.get("job_id") or "").strip()
        if not job_id:
            raise ClusterError("No job id found for this run")
    else:
        if not args.job_id or not args.profile:
            raise ClusterError("status without --run-id requires --job-id and --profile")
        profile = ensure_profile(cfg, args.profile)
        job_id = args.job_id
        run = None

    status = status_for_job(profile, job_id)
    payload = {
        "job_id": job_id,
        "status": status,
        "terminal": is_terminal(status.get("state")),
    }

    if run is not None:
        run["status"] = status
        run.setdefault("history", []).append({"event": "status", "at": now_utc(), "status": status})
        if payload["terminal"]:
            payload["accounting"] = ensure_job_accounting(cfg, cwd, run, profile, job_id)
        save_run(cfg, cwd, run)

    return payload


def cmd_logs(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, validate_run_id(args.run_id))
    profile = ensure_profile(cfg, str(run["profile_id"]))
    job_id = str(args.job_id or run.get("job_id") or "").strip()
    if not job_id:
        raise ClusterError("No job id found for this run")

    out_name, err_name = resolve_log_names(run, job_id)
    logs = fetch_logs(profile, str(run["remote_run_dir"]), out_name, err_name, args.tail)

    run.setdefault("history", []).append(
        {
            "event": "logs",
            "at": now_utc(),
            "tail": args.tail,
            "stdout_path": logs["stdout_path"],
            "stderr_path": logs["stderr_path"],
        }
    )
    # `logs` is a first-class polling path: an agent that submits then watches via
    # logs (never calling status/download) would otherwise finish with no
    # accounting block at all, losing pending_sec permanently once the run ends.
    ensure_job_accounting(cfg, cwd, run, profile, job_id)
    save_run(cfg, cwd, run)

    return {
        "run_id": run["run_id"],
        "job_id": job_id,
        **logs,
    }


def cmd_download(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, validate_run_id(args.run_id))
    profile = ensure_profile(cfg, str(run["profile_id"]))

    remote_path = args.remote_path
    if remote_path and not remote_path.startswith("/"):
        remote_path = f"{str(run['remote_run_dir']).rstrip('/')}/{remote_path}"
    if not remote_path:
        remote_path = str(run["remote_run_dir"])

    local_path = Path(args.local_path).expanduser() if args.local_path else (run_dir(cfg, cwd, str(run["run_id"])) / "downloads")
    if not local_path.is_absolute():
        local_path = (cwd / local_path).resolve()

    scp_download(profile, remote_path, local_path)
    # A download usually means the job is (believed) finished — the one moment
    # agents reliably touch the ledger after completion. Capture queue
    # accounting here so runs that never call `status` post-terminal (they
    # watch logs instead) still record pending_sec. Best-effort no-op if no
    # job was ever submitted or sacct has nothing yet.
    ensure_job_accounting(cfg, cwd, run, profile, str(run.get("job_id") or ""))

    run.setdefault("history", []).append(
        {
            "event": "download",
            "at": now_utc(),
            "remote_path": remote_path,
            "local_path": str(local_path),
        }
    )
    save_run(cfg, cwd, run)

    return {
        "run_id": run["run_id"],
        "remote_path": remote_path,
        "local_path": str(local_path),
    }


def cmd_cancel(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.run_id:
        run = load_run(cfg, cwd, validate_run_id(args.run_id))
        profile = ensure_profile(cfg, str(run["profile_id"]))
        job_id = str(args.job_id or run.get("job_id") or "").strip()
    else:
        if not args.profile or not args.job_id:
            raise ClusterError("cancel without --run-id requires --job-id and --profile")
        profile = ensure_profile(cfg, args.profile)
        job_id = args.job_id
        run = None

    if not job_id:
        raise ClusterError("No job id to cancel")

    ssh_exec(profile, f"scancel {shlex.quote(job_id)}")

    if run is not None:
        run.setdefault("history", []).append({"event": "cancel", "at": now_utc(), "job_id": job_id})
        save_run(cfg, cwd, run)
        ensure_job_accounting(cfg, cwd, run, profile, job_id)

    return {"ok": True, "job_id": job_id}


def _run_workload_once(
    cfg: dict[str, Any],
    cwd: Path,
    args: argparse.Namespace,
    profile_override: str | None,
    attempt: int,
    *,
    reuse_run: bool = False,
) -> dict[str, Any]:
    profile_id, profile, selected_by = resolve_profile(cfg, profile_override or args.profile, args.workload or "", args.command)
    run_id = validate_run_id(str(args.run_id).strip()) if getattr(args, "run_id", None) else ""
    if not run_id:
        run_id = generate_run_id(args.prefix)

    run: dict[str, Any]
    if reuse_run:
        try:
            run = load_run(cfg, cwd, run_id)
        except ClusterError:
            run = create_run(cfg, cwd, run_id, profile_id, selected_by)
        else:
            run_profile_id = str(run.get("profile_id") or "").strip()
            if run_profile_id != profile_id:
                run["profile_id"] = profile_id
                run["selected_by"] = selected_by
                remote_root = normalize_remote_root(str(profile["remote_root"]), profile)
                remote_run_dir = f"{remote_root}/{run_id}"
                if str(run.get("remote_run_dir") or "").strip() != remote_run_dir:
                    ssh_exec(profile, f"mkdir -p {shlex.quote(remote_run_dir)}")
                    run["remote_run_dir"] = remote_run_dir
                save_run(cfg, cwd, run)
    else:
        run = create_run(cfg, cwd, run_id, profile_id, selected_by)

    uploaded_scripts = upload_local_python_scripts(cfg, cwd, run, profile, args.command)

    render_args = argparse.Namespace(
        run_id=run_id,
        command=args.command,
        script_name=validate_script_name(args.script_name),
        header=args.header,
        setup_command=[],
        module=[],
        allow_env_override=False,
    )
    render_info = cmd_render_job(cfg, cwd, render_args)

    submit_args = argparse.Namespace(
        run_id=run_id,
        script_name=render_info["script_name"],
        submit_arg=args.submit_arg,
    )
    submit_info = cmd_submit_job(cfg, cwd, submit_args)

    result: dict[str, Any] = {
        "attempt": attempt,
        "run_id": run_id,
        "profile_id": profile_id,
        "selected_by": selected_by,
        "job_id": submit_info["job_id"],
        "remote_run_dir": run["remote_run_dir"],
        "script_name": render_info["script_name"],
        "decision_trace": [
            f"profile={profile_id}",
            f"selected_by={selected_by}",
            f"selection_confidence={selection_confidence(selected_by):.2f}",
            f"attempt={attempt}",
        ],
    }
    if uploaded_scripts:
        result["uploaded_scripts"] = uploaded_scripts
    append_run_event(
        cfg,
        cwd,
        run_id,
        "workload_submitted",
        {
            "attempt": attempt,
            "profile_id": profile_id,
            "job_id": submit_info["job_id"],
            "selected_by": selected_by,
        },
    )

    if not args.wait:
        result["status"] = {"state": "SUBMITTED"}
        return result

    start = time.time()
    timeout = max(0, int(args.timeout_seconds))
    interval = max(1, int(args.poll_interval_seconds))
    timed_out = False
    unknown_streak = 0

    while True:
        status_payload = cmd_status(cfg, cwd, argparse.Namespace(run_id=run_id, job_id=None, profile=None))
        result["status"] = status_payload["status"]
        state = normalize_state((status_payload.get("status") if isinstance(status_payload, dict) else {}).get("state"))
        if state == "UNKNOWN":
            unknown_streak += 1
        else:
            unknown_streak = 0
        if status_payload["terminal"]:
            break
        if unknown_streak >= 6:
            # Some clusters can briefly drop visibility for failed jobs; avoid hanging until timeout.
            result.setdefault("status", {})["state"] = "UNKNOWN"
            result["status_unknown_terminal"] = True
            break
        if timeout and (time.time() - start) >= timeout:
            timed_out = True
            break
        time.sleep(interval)

    result["timed_out"] = timed_out

    if args.fetch_logs:
        logs_payload = cmd_logs(cfg, cwd, argparse.Namespace(run_id=run_id, job_id=None, tail=args.tail))
        result["logs"] = logs_payload

    return result


def cmd_run_workload(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    first = _run_workload_once(cfg, cwd, args, None, 1)
    result: dict[str, Any] = {
        "run": first,
        "package_repair": None,
        "fallback": None,
        "applied_fixes": [],
        "next_actions": [],
        "decision_trace": list(first.get("decision_trace") or []),
    }

    if not args.wait:
        result["next_actions"] = ["Track job with status/logs or rerun with --wait --fetch-logs."]
        return result

    current = first
    initial_profile_id = str(current.get("profile_id") or "").strip()
    policy = package_repair_policy(cfg, initial_profile_id or None)
    repairs_enabled = bool(policy.get("enabled", True))
    max_repairs = max(0, int(policy.get("max_repairs_per_run", 1)))
    repair_count = 0

    while repairs_enabled and repair_count < max_repairs:
        state = normalize_state((current.get("status") if isinstance(current.get("status"), dict) else {}).get("state"))
        if state == "COMPLETED":
            return result

        logs = ensure_result_logs(cfg, cwd, current, args.tail)
        logs_text = f"{logs.get('stdout', '')}\n{logs.get('stderr', '')}"
        script_paths = extract_python_script_paths(args.command)
        local_script_modules = extract_local_script_import_modules(cwd, script_paths)
        repair_modules = collect_repair_candidates(args.command, logs_text, local_script_modules)
        missing_modules = extract_missing_modules(logs_text)
        if not missing_modules:
            break

        profile_id = str(current.get("profile_id") or "").strip()
        if not profile_id:
            break
        package_matrix = resolve_package_matrix_for_modules(cfg, repair_modules, profile_id)
        packages = resolve_packages_for_modules(cfg, repair_modules, profile_id)
        if not packages:
            break
        profile = ensure_profile(cfg, profile_id)
        preflight = preflight_package_repair(
            cfg,
            profile_id,
            profile,
            repair_modules,
            packages,
            str(current.get("remote_run_dir") or ""),
            script_paths,
            package_matrix=package_matrix,
        )
        result["package_repair"] = {
            "trigger": "missing_python_package",
            "missing_modules": missing_modules,
            "repair_modules": repair_modules,
            "script_paths": script_paths,
            "packages": packages,
            "package_matrix": package_matrix,
            "mode": "remote_preflight",
            "preflight": preflight,
        }
        result["applied_fixes"].append("auto_package_repair")
        result["decision_trace"].append(
            f"package_repair attempt={repair_count + 1} modules={','.join(missing_modules)}"
        )
        if not bool(preflight.get("success")):
            result["next_actions"] = ["Inspect package repair preflight error and add explicit package mapping if needed."]
            break

        repair_args = argparse.Namespace(**vars(args))
        repair_args.run_id = str(current.get("run_id") or "")
        repair_args.command = list(args.command)
        rerun_cfg = cfg
        preflight_target = str(preflight.get("target") or "").strip()
        if preflight_target:
            # Preflight may install into a writable non-default target. Always export it during rerun
            # so installed packages are visible in the SLURM runtime shell regardless of .pth handling.
            rerun_cfg = copy.deepcopy(cfg)
            rerun_profile = ensure_known_profile(rerun_cfg, profile_id)
            setup_commands = [str(item).strip() for item in rerun_profile.get("setup_commands", []) if str(item).strip()]
            export_cmd = f"export PYTHONPATH={shlex.quote(preflight_target)}${{PYTHONPATH:+:$PYTHONPATH}}"
            if export_cmd not in setup_commands:
                rerun_profile["setup_commands"] = [*setup_commands, export_cmd]
            result["package_repair"]["rerun_setup_commands"] = [export_cmd]

        rerun_attempt = repair_count + 2
        rerun = _run_workload_once(rerun_cfg, cwd, repair_args, profile_id, rerun_attempt, reuse_run=True)
        result["package_repair"]["rerun"] = rerun
        current = rerun
        repair_count += 1

    state = normalize_state((current.get("status") if isinstance(current.get("status"), dict) else {}).get("state"))
    if state == "COMPLETED":
        result["next_actions"] = ["Run download to fetch artifacts if needed."]
        return result

    if bool(current.get("timed_out")) and not is_terminal(state):
        result["next_actions"] = [
            "Job is still active after timeout. Run status/logs again or increase --timeout-seconds.",
        ]
        return result

    logs = ensure_result_logs(cfg, cwd, current, args.tail)
    logs_text = f"{logs.get('stdout', '')}\n{logs.get('stderr', '')}"

    if not should_fallback_to_gpu(cfg, str(current.get("profile_id", "")), logs_text):
        result["next_actions"] = ["Run triage-failure for root-cause analysis."]
        return result

    routing = cfg.get("routing") if isinstance(cfg.get("routing"), dict) else {}
    gpu_profile = str(cfg.get("gpu_profile") or routing.get("gpu_profile") or "").strip()
    if not gpu_profile:
        return result

    fallback_args = argparse.Namespace(**vars(args))
    fallback_args.run_id = str(current.get("run_id") or "")
    second = _run_workload_once(cfg, cwd, fallback_args, gpu_profile, repair_count + 2, reuse_run=True)
    result["fallback"] = {
        "trigger": "gpu_required_signature",
        "source_run_id": current.get("run_id"),
        "rerun": second,
    }
    result["applied_fixes"].append("fallback_to_gpu_profile")
    result["decision_trace"].append("fallback_trigger=gpu_required_signature")
    result["next_actions"] = ["Review fallback run status/logs; if needed run triage-failure."]
    return result


def selection_confidence(selected_by: str) -> float:
    token = str(selected_by or "").strip().lower()
    if token == "explicit":
        return 1.0
    if token.startswith("routing.gpu_indicators:"):
        return 0.95
    if token == "routing.default_profile":
        return 0.75
    return 0.5


def cmd_plan_workload(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    profile_id, profile, selected_by = resolve_profile(cfg, args.profile, args.workload or "", args.command)
    slurm_defaults = profile.get("slurm_defaults") if isinstance(profile.get("slurm_defaults"), dict) else {}
    header_overrides = parse_key_values(args.header)
    header = merge_header(slurm_defaults, header_overrides)
    header = apply_cluster_header_requirements(profile_id, header)

    script_paths = extract_python_script_paths(args.command)
    script_modules = extract_local_script_import_modules(cwd, script_paths)
    repair_modules = collect_repair_candidates(args.command, "", script_modules)
    repair_policy = package_repair_policy(cfg, profile_id)
    installer_order = normalize_repair_installer_order(repair_policy)
    repair_matrix = resolve_package_matrix_for_modules(cfg, repair_modules, profile_id)
    repair_packages = resolve_packages_for_modules(cfg, repair_modules, profile_id)

    return {
        "workload": args.workload,
        "profile_id": profile_id,
        "selected_by": selected_by,
        "selection_confidence": selection_confidence(selected_by),
        "header": header,
        "script_name": validate_script_name(args.script_name),
        "submit_args": validate_submit_args([str(item).strip() for item in args.submit_arg if str(item).strip()]),
        "repair_candidates": {
            "script_paths": script_paths,
            "modules": repair_modules,
            "packages": repair_packages,
            "installer_order": installer_order,
            "package_matrix": repair_matrix,
            "conda_packages": installer_packages_from_matrix(repair_matrix, "conda"),
            "pip_packages": installer_packages_from_matrix(repair_matrix, "pip"),
        },
        "decision_trace": [
            f"profile={profile_id}",
            f"selected_by={selected_by}",
            f"selection_confidence={selection_confidence(selected_by):.2f}",
            "header=profile_defaults+overrides+cluster_requirements",
            f"repair_candidates={len(repair_modules)} modules",
        ],
    }


def cmd_triage_failure(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace) -> dict[str, Any]:
    run = load_run(cfg, cwd, args.run_id)
    profile = ensure_profile(cfg, str(run["profile_id"]))
    job_id = str(args.job_id or run.get("job_id") or "").strip()
    if not job_id:
        raise ClusterError("No job id available for triage.", code=ERROR_CODES["config_missing"])

    status = status_for_job(profile, job_id)
    ensure_job_accounting(cfg, cwd, run, profile, job_id)
    out_name, err_name = resolve_log_names(run, job_id)
    logs = fetch_logs(profile, str(run["remote_run_dir"]), out_name, err_name, args.tail)
    logs_text = f"{logs.get('stdout', '')}\n{logs.get('stderr', '')}"

    missing_modules = extract_missing_modules(logs_text)
    root_cause = "unknown_failure"
    next_actions: list[str] = []
    if missing_modules:
        root_cause = "missing_python_packages"
        next_actions.append("Run run-workload again and allow auto package repair.")
        next_actions.append(
            "If package repair remains unresolved, add explicit mapping in execution.auto_package_repair.profile_overrides."
        )
    elif "out of memory" in logs_text.lower() or normalize_state(status.get("state")) == "OUT_OF_MEMORY":
        root_cause = "out_of_memory"
        next_actions.append("Increase --mem or reduce batch size and rerun.")
    elif should_fallback_to_gpu(cfg, str(run.get("profile_id") or ""), logs_text):
        root_cause = "gpu_required"
        next_actions.append("Rerun on GPU profile or allow automatic GPU fallback.")
    elif "No GPUs requested" in logs_text or "Job size specification needs to be provided" in logs_text:
        root_cause = "slurm_gpu_request_missing"
        next_actions.append("Ensure header includes --gres=gpu:1 (or cluster-specific equivalent).")
    else:
        next_actions.append("Check stderr tail and cluster scheduler diagnostics.")

    return {
        "run_id": run["run_id"],
        "job_id": job_id,
        "profile_id": run["profile_id"],
        "status": status,
        "root_cause": root_cause,
        "missing_modules": missing_modules,
        "next_actions": next_actions,
        "logs": {
            "stdout_tail": tail(str(logs.get("stdout") or ""), args.tail),
            "stderr_tail": tail(str(logs.get("stderr") or ""), args.tail),
            "stdout_path": logs.get("stdout_path"),
            "stderr_path": logs.get("stderr_path"),
        },
        "decision_trace": [
            f"status={normalize_state(status.get('state'))}",
            f"missing_modules={','.join(missing_modules) if missing_modules else 'none'}",
            f"root_cause={root_cause}",
        ],
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Profile-driven SLURM helper for Codex skills")
    p.add_argument("--config", default=None, help="Path to JSON config")
    p.add_argument("--dry-run", action="store_true", help="Preview mutating operations without side effects.")

    sub = p.add_subparsers(dest="subcommand", required=True)

    init_cfg = sub.add_parser("init-config", help="Create default config")
    init_cfg.add_argument("--path", default=None)
    init_cfg.add_argument("--force", action="store_true")

    setup = sub.add_parser("setup", help="Configure ssh/account/setup commands for first run")
    setup.add_argument(
        "--cluster",
        choices=sorted(CLUSTER_SETUP_PRESETS.keys()),
        default="gautschi",
        help="Cluster profile pair to configure.",
    )
    setup.add_argument(
        "--ssh-target",
        default=None,
        help=(
            "Cluster login target, e.g. username@gautschi.rcac.purdue.edu, "
            "username@gilbreth.rcac.purdue.edu, or username@bell.rcac.purdue.edu"
        ),
    )
    setup.add_argument("--cpu-account", default=None, help="SLURM account for the selected cluster CPU profile")
    setup.add_argument("--gpu-account", default=None, help="SLURM account for the selected cluster GPU profile")
    setup.add_argument("--cpu-partition", default=None, help="Optional SLURM partition override for CPU profile")
    setup.add_argument("--gpu-partition", default=None, help="Optional SLURM partition override for GPU profile")
    setup.add_argument(
        "--set-default-routing",
        action="store_true",
        help="Set default_profile/gpu_profile to the selected cluster profile pair.",
    )
    setup.add_argument(
        "--cpu-setup-command",
        action="append",
        default=[],
        help=(
            "Repeatable CPU setup command override. If omitted in custom mode, setup keeps current/default CPU setup commands. "
            "Purge-only commands are rejected."
        ),
    )
    setup.add_argument(
        "--gpu-setup-command",
        action="append",
        default=[],
        help=(
            "Repeatable GPU setup command override. If omitted in custom mode, setup keeps current/default GPU setup commands. "
            "Purge-only commands are rejected."
        ),
    )
    setup.add_argument(
        "--setup-mode",
        default=None,
        help=(
            "Environment setup mode: setup your own environment (`custom`) or set up a new env used from next run (`bootstrap-env`). "
            "Aliases: manual/setup-your-own-environment and auto/new-env/create-env. "
            "In custom mode, omitted setup commands use current/default profile values; purge-only/no-op command lists are rejected."
        ),
    )
    setup.add_argument("--env-name", default=None, help="Bootstrap env name for conda-env-mod create -n")
    setup.add_argument("--env-prefix", default=None, help="Bootstrap env prefix for conda-env-mod create -p")
    setup.add_argument("--env-module-dir", default=None, help="Optional module dir for conda-env-mod create -m")
    setup.add_argument("--env-jupyter", action="store_true", help="Pass --jupyter when bootstrapping conda env")
    setup.add_argument(
        "--refresh-discovery",
        action="store_true",
        help="Ignore cached account discovery and probe scheduler live.",
    )
    setup.add_argument("--doctor", action="store_true", help="Run doctor checks after saving config")
    setup.add_argument("--non-interactive", action="store_true", help="Fail if required values are missing")

    sub.add_parser("list-profiles", help="List configured profiles")

    doctor = sub.add_parser("doctor", help="Check SSH/SLURM on target profile(s)")
    doctor.add_argument("--profile", default=None)

    init_run = sub.add_parser("init-run", help="Initialize local+remote run directory")
    init_run.add_argument("--profile", default=None)
    init_run.add_argument("--run-id", default=None)
    init_run.add_argument("--prefix", default="run")

    upload = sub.add_parser("upload", help="Upload local paths to run directory")
    upload.add_argument("--run-id", required=True)
    upload.add_argument("--local-path", action="append", default=[])
    upload.add_argument("--remote-subdir", default="")

    render = sub.add_parser("render-job", help="Render and upload job script")
    render.add_argument("--run-id", required=True)
    render.add_argument("--command", action="append", default=[])
    render.add_argument("--script-name", default="job.slurm")
    render.add_argument("--header", action="append", default=[], help="Header override key=value")
    render.add_argument("--setup-command", action="append", default=[])
    render.add_argument("--module", action="append", default=[])
    render.add_argument("--allow-env-override", action="store_true")

    submit = sub.add_parser("submit-job", help="Submit job script")
    submit.add_argument("--run-id", required=True)
    submit.add_argument("--script-name", default=None)
    submit.add_argument("--submit-arg", action="append", default=[])

    status = sub.add_parser("status", help="Get job status")
    status.add_argument("--run-id", default=None)
    status.add_argument("--job-id", default=None)
    status.add_argument("--profile", default=None)

    logs = sub.add_parser("logs", help="Tail run logs")
    logs.add_argument("--run-id", required=True)
    logs.add_argument("--job-id", default=None)
    logs.add_argument("--tail", type=int, default=200)

    download = sub.add_parser("download", help="Download artifacts")
    download.add_argument("--run-id", required=True)
    download.add_argument("--remote-path", default=None)
    download.add_argument("--local-path", default=None)

    cancel = sub.add_parser("cancel", help="Cancel SLURM job")
    cancel.add_argument("--run-id", default=None)
    cancel.add_argument("--job-id", default=None)
    cancel.add_argument("--profile", default=None)

    workload = sub.add_parser("run-workload", help="High-level submit/check workflow")
    workload.add_argument("--profile", default=None)
    workload.add_argument("--run-id", default=None)
    workload.add_argument("--prefix", default="workload")
    workload.add_argument("--workload", default="")
    workload.add_argument("--command", action="append", default=[])
    workload.add_argument("--header", action="append", default=[])
    workload.add_argument("--script-name", default="job.slurm")
    workload.add_argument("--submit-arg", action="append", default=[])
    workload.add_argument("--wait", action="store_true")
    workload.add_argument("--timeout-seconds", type=int, default=0)
    workload.add_argument("--poll-interval-seconds", type=int, default=10)
    workload.add_argument("--fetch-logs", action="store_true")
    workload.add_argument("--tail", type=int, default=200)

    plan = sub.add_parser("plan-workload", help="Plan profile/header/repair decisions without submit")
    plan.add_argument("--profile", default=None)
    plan.add_argument("--workload", default="")
    plan.add_argument("--command", action="append", default=[])
    plan.add_argument("--header", action="append", default=[])
    plan.add_argument("--script-name", default="job.slurm")
    plan.add_argument("--submit-arg", action="append", default=[])

    triage = sub.add_parser("triage-failure", help="Analyze failed run and suggest next action")
    triage.add_argument("--run-id", required=True)
    triage.add_argument("--job-id", default=None)
    triage.add_argument("--tail", type=int, default=200)

    return p


def dispatch(cfg: dict[str, Any], cwd: Path, args: argparse.Namespace, config_path: Path | None) -> dict[str, Any]:
    cmd = args.subcommand
    dry_run = bool(getattr(args, "dry_run", False))

    if dry_run and cmd == "init-config":
        target = Path(args.path).expanduser() if args.path else resolve_config_path(config_path)
        return {
            "dry_run": True,
            "subcommand": cmd,
            "would_create_config": str(target),
            "exists": target.exists(),
        }
    if dry_run and cmd == "init-run":
        profile_id, _profile, selected_by = resolve_profile(cfg, args.profile, "", [])
        run_id = args.run_id or generate_run_id(args.prefix)
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": run_id,
            "profile_id": profile_id,
            "selected_by": selected_by,
            "local_run_dir": str(run_dir(cfg, cwd, run_id)),
        }
    if dry_run and cmd == "upload":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": args.run_id,
            "local_paths": [str(Path(item).expanduser()) for item in args.local_path],
            "remote_subdir": args.remote_subdir,
        }
    if dry_run and cmd == "render-job":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": args.run_id,
            "script_name": validate_script_name(args.script_name),
            "command_count": len(args.command),
            "header_overrides": parse_key_values(args.header),
        }
    if dry_run and cmd == "submit-job":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": args.run_id,
            "script_name": args.script_name,
            "submit_args": validate_submit_args(args.submit_arg),
        }
    if dry_run and cmd == "download":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": args.run_id,
            "remote_path": args.remote_path,
            "local_path": args.local_path,
        }
    if dry_run and cmd == "cancel":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "run_id": args.run_id,
            "job_id": args.job_id,
            "profile": args.profile,
        }
    if dry_run and cmd == "run-workload":
        return {
            "dry_run": True,
            "subcommand": cmd,
            "plan": cmd_plan_workload(cfg, cwd, args),
        }

    if cmd == "init-config":
        return cmd_init_config(args, config_path)
    if cmd == "setup":
        return cmd_setup(cfg, args, config_path)
    if cmd == "list-profiles":
        return cmd_list_profiles(cfg, args)
    if cmd == "doctor":
        return cmd_doctor(cfg, args)
    if cmd == "init-run":
        return cmd_init_run(cfg, cwd, args)
    if cmd == "upload":
        return cmd_upload(cfg, cwd, args)
    if cmd == "render-job":
        return cmd_render_job(cfg, cwd, args)
    if cmd == "submit-job":
        return cmd_submit_job(cfg, cwd, args)
    if cmd == "status":
        return cmd_status(cfg, cwd, args)
    if cmd == "logs":
        return cmd_logs(cfg, cwd, args)
    if cmd == "download":
        return cmd_download(cfg, cwd, args)
    if cmd == "cancel":
        return cmd_cancel(cfg, cwd, args)
    if cmd == "run-workload":
        if not args.command:
            raise ClusterError("run-workload requires at least one --command")
        return cmd_run_workload(cfg, cwd, args)
    if cmd == "plan-workload":
        if not args.command:
            raise ClusterError("plan-workload requires at least one --command")
        return cmd_plan_workload(cfg, cwd, args)
    if cmd == "triage-failure":
        return cmd_triage_failure(cfg, cwd, args)
    raise ClusterError(f"Unknown subcommand: {cmd}")


def json_error(error: Exception) -> dict[str, Any]:
    payload = {
        "ok": False,
        "error": str(error),
        "error_type": error.__class__.__name__,
        "error_code": ERROR_CODES["cluster_error"],
    }
    if isinstance(error, ClusterError):
        payload["error_code"] = error.code
        if error.details:
            payload["details"] = error.details
    if isinstance(error, ShellError):
        payload["command"] = error.command
        payload["returncode"] = error.returncode
        payload["stdout"] = error.stdout
        payload["stderr"] = error.stderr
    return payload


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)

    cfg_path = Path(args.config).expanduser() if args.config else None
    cwd = Path.cwd()

    try:
        cfg, loaded = load_config(cfg_path)
        result = dispatch(cfg, cwd, args, cfg_path)
        print(
            json.dumps(
                {
                    "ok": True,
                    "config_path": str(loaded) if loaded else None,
                    "result": result,
                },
                indent=2,
            )
        )
        return 0
    except Exception as error:  # noqa: BLE001
        print(json.dumps(json_error(error), indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
