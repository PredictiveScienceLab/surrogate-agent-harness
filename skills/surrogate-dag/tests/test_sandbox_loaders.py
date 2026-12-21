"""The full-arm loaders must survive a seatbelt sandbox (note 198, R1).

Inside an iar capsule the seatbelt profile is `(deny default)` with reads allowed only
under the capsule, so a `Path.exists()` probe on any path OUTSIDE the capsule raises
PermissionError instead of returning False. In September every walk-up loader climbed
out of the capsule and crashed (friedman1 run-0001 traceback, note 197).

These tests rebuild that situation on disk: a fake capsule under tmp_path holding the
installed skill copies (`claude-home/skills/...`, which is what CLAUDE_CONFIG_DIR points
at) and a workspace copy of preflight.py; `Path.exists` raises PermissionError for any
path outside the capsule. Every loader must return without raising, finding the real
shared module when it is installed under CLAUDE_CONFIG_DIR and the stub otherwise, and
must never probe a path outside the capsule.
"""

import importlib.util
import os
import shutil
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[2]          # repo skills/
DAG_SRC = SKILLS / "surrogate-dag"
MODELING_SRC = SKILLS / "surrogate-modeling"
SHARED_SRC = SKILLS / "surrogate-shared"

_FRESH = ("metric_doctor", "preflight", "edges", "veto", "spend", "schema",
          "build", "executor", "passthrough_probe", "evaluation", "evaluation.findings")


def _copy_tree(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "tests", ".review_log*"))


class Capsule:
    """A fake iar capsule: capsules/run-0001/{claude-home,home,workspace}."""

    def __init__(self, tmp_path, *, shared, modeling=True):
        self.root = tmp_path / "capsules" / "run-0001"
        self.config = self.root / "claude-home"
        self.home = self.root / "home"
        self.home.mkdir(parents=True)
        skills = self.config / "skills"
        _copy_tree(DAG_SRC, skills / "surrogate-dag")
        if modeling:
            _copy_tree(MODELING_SRC, skills / "surrogate-modeling")
        if shared:
            _copy_tree(SHARED_SRC, skills / "surrogate-shared")
        # The agent runs a workspace copy of preflight.py ("run it from your surrogate dir").
        self.surrogate = self.root / "workspace" / "bench" / "workspace" / "surrogate"
        self.surrogate.mkdir(parents=True)
        shutil.copy(MODELING_SRC / "scripts" / "preflight.py", self.surrogate / "preflight.py")
        self.probed = []

    def inside(self, p):
        try:
            Path(p).resolve().relative_to(self.root)
            return True
        except ValueError:
            return False


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Build a capsule, point the env at it, and make Path.exists raise outside it."""
    made = []

    def build(*, shared, modeling=True):
        cap = Capsule(tmp_path, shared=shared, modeling=modeling)
        made.append(cap)
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cap.config))
        monkeypatch.setenv("HOME", str(cap.home))
        for m in _FRESH:
            monkeypatch.delitem(sys.modules, m, raising=False)
        monkeypatch.setattr(sys, "path", list(sys.path))
        real_exists = Path.exists

        def seatbelt_exists(self, *a, **k):
            cap.probed.append(Path(self))
            if not cap.inside(self):
                raise PermissionError(1, "Operation not permitted", str(self))
            return real_exists(self, *a, **k)

        monkeypatch.setattr(Path, "exists", seatbelt_exists)
        return cap

    yield build
    for m in _FRESH:
        sys.modules.pop(m, None)


def _import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_real_make_finding(fn, cap):
    return fn.__module__ == "metric_doctor" and cap.inside(fn.__code__.co_filename)


def _is_stub(fn):
    return fn.__module__ != "metric_doctor"


# --- preflight.py (workspace copy) --------------------------------------------

def test_preflight_loader_returns_stub_when_shared_unreachable(sandbox):
    cap = sandbox(shared=False)
    pf = _import_path("preflight", cap.surrogate / "preflight.py")
    assert _is_stub(pf.make_finding)
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]


def test_preflight_loader_finds_shared_under_claude_config_dir(sandbox):
    cap = sandbox(shared=True)
    pf = _import_path("preflight", cap.surrogate / "preflight.py")
    assert _is_real_make_finding(pf.make_finding, cap)


def test_read_run_context_walkup_stops_inside_capsule(sandbox, monkeypatch):
    cap = sandbox(shared=False)
    pf = _import_path("preflight", cap.surrogate / "preflight.py")
    monkeypatch.chdir(cap.surrogate)
    cap.probed.clear()
    assert pf.read_run_context() is None
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]


def test_read_run_context_finds_workspace_file(sandbox, monkeypatch):
    cap = sandbox(shared=False)
    pf = _import_path("preflight", cap.surrogate / "preflight.py")
    (cap.root / "workspace" / "bench" / "workspace" / "run_context.json").write_text(
        '{"deadline_utc": "2030-01-01T00:00:00Z"}')
    monkeypatch.chdir(cap.surrogate)
    assert pf.read_run_context() == {"deadline_utc": "2030-01-01T00:00:00Z"}


# --- surrogate-dag installed copy ---------------------------------------------

def _dag(cap, name):
    d = cap.config / "skills" / "surrogate-dag"
    sys.path.insert(0, str(d))
    return _import_path(name, d / f"{name}.py")


def test_edges_loader_returns_stub_when_shared_unreachable(sandbox):
    cap = sandbox(shared=False)
    E = _dag(cap, "edges")
    assert _is_stub(E.make_finding)
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]


def test_edges_loader_finds_shared_under_claude_config_dir(sandbox):
    cap = sandbox(shared=True)
    E = _dag(cap, "edges")
    assert _is_real_make_finding(E.make_finding, cap)


def test_veto_loader_returns_stub_when_shared_unreachable(sandbox):
    cap = sandbox(shared=False)
    V = _dag(cap, "veto")
    assert _is_stub(V.make_finding)
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]


def test_veto_loader_finds_shared_under_claude_config_dir(sandbox):
    cap = sandbox(shared=True)
    V = _dag(cap, "veto")
    assert _is_real_make_finding(V.make_finding, cap)


def test_spend_preflight_loader_finds_installed_modeling_skill(sandbox):
    cap = sandbox(shared=False)
    S = _dag(cap, "spend")
    cap.probed.clear()
    pf = S._load_preflight()
    assert cap.inside(pf.__file__)
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]


def test_spend_preflight_loader_raises_import_error_not_permission_error(sandbox):
    cap = sandbox(shared=False, modeling=False)
    S = _dag(cap, "spend")
    with pytest.raises(ImportError):
        S._load_preflight()
    assert all(cap.inside(p) for p in cap.probed), [p for p in cap.probed if not cap.inside(p)]
