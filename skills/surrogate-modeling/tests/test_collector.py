"""run.py: scalar inputs unchanged; field inputs through a generator, an input sampler, or a dataset; hard cap."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = Path(__file__).resolve().parents[3]
FILES = ["run.py", "prepare.py", "_internals.py"]

SCALAR = '''
import numpy as np
from prepare import ProblemSpec, InputVar, OutputVar
def simulate(X):
    return {"y": np.sin(X[:, 0]) + X[:, 1] ** 2, "c": np.outer(X[:, 0], np.linspace(0, 1, 7))}
problem = ProblemSpec(name="toy", inputs=[InputVar("a", "scalar_continuous", 0.0, 2.0), InputVar("b", "scalar_continuous", -1.0, 1.0)],
                      outputs=[OutputVar("y", "scalar"), OutputVar("c", "curve", shape=(7,))], simulator=simulate)
'''
GENERATOR = '''
import numpy as np
from prepare import ProblemSpec, InputVar, OutputVar
CALLS = []
def generate(n, seed):
    u = np.random.default_rng(seed).normal(size=(n, 14, 16))
    return u[:, :4], {"u": u[:, 4:]}
problem = ProblemSpec(name="traj", inputs=[InputVar("u0", "field", shape=(4, 16))],
                      outputs=[OutputVar("u", "spatiotemporal", shape=(10, 16))], generator=generate%s)
'''
SAMPLER = '''
import numpy as np
from prepare import ProblemSpec, InputVar, OutputVar
def sample_inputs(n, seed):
    return np.random.default_rng(seed).uniform(size=(n, 8, 8))
def simulate(X):
    return {"y": X.mean(axis=(1, 2))}
problem = ProblemSpec(name="img", inputs=[InputVar("img", "field", shape=(8, 8))],
                      outputs=[OutputVar("y", "scalar")], input_sampler=sample_inputs, simulator=simulate)
'''
NOTHING = '''
from prepare import ProblemSpec, InputVar, OutputVar
problem = ProblemSpec(name="bad", inputs=[InputVar("u0", "functional")], outputs=[OutputVar("y", "scalar")], simulator=lambda X: {})
'''


def work(tmp_path, source, scripts=SCRIPTS, config=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy(scripts / f, tmp_path / f)
    (tmp_path / "problem_def.py").write_text(source)
    if config:
        (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def run(cwd, *cmd, ok=True):
    args = [sys.executable, "run.py", "--problem", "problem_def", *cmd]
    if (cwd / "config.json").exists():
        args += ["--config", "config.json"]
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def tree(root):
    out = {}
    for p in sorted((root / "surrogate_data").rglob("*")):
        if p.is_file():
            if p.suffix == ".npy":
                out[str(p.relative_to(root))] = np.load(p).tobytes()
            else:
                d = json.loads(p.read_text())
                for e in d.get("entries", []) if isinstance(d, dict) else []:
                    e.pop("timestamp", None)
                if isinstance(d, dict):
                    d.pop("wall_time", None)
                out[str(p.relative_to(root))] = json.dumps(d, sort_keys=True)
    return out


def test_scalar_inputs_collect_exactly_as_before(tmp_path):
    """Same files, arrays and plan as the collector at the commit before field inputs (5a7d841)."""
    old = tmp_path / "old_scripts"
    old.mkdir()
    for f in FILES:
        r = subprocess.run(["git", "show", f"5a7d841:skills/surrogate-modeling/scripts/{f}"], cwd=REPO, capture_output=True)
        if r.returncode:
            pytest.skip("reference commit not available")
        (old / f).write_bytes(r.stdout)
    a, b = work(tmp_path / "a", SCALAR, scripts=old), work(tmp_path / "b", SCALAR)
    for w in (a, b):
        run(w, "verify"); run(w, "grow"); run(w, "grow")
    ta, tb = tree(a), tree(b)
    assert ta.keys() == tb.keys() and len(ta) > 10
    assert ta == tb


def test_generator_collects_field_inputs(tmp_path):
    w = work(tmp_path, GENERATOR % "", config={"initial_total": 40})
    assert "collection mode: generator" in run(w, "verify")
    run(w, "grow"); run(w, "grow")
    X = {r: np.load(w / f"surrogate_data/data_{r}/X.npy") for r in ("train", "val", "test")}
    assert X["train"].shape[1:] == (4, 16) and X["val"].shape == (8, 4, 16) and X["test"].shape == (8, 4, 16)
    assert X["train"].shape[0] == 3 + 28 + 56
    allx = np.concatenate(list(X.values())).reshape(-1, 64)
    assert len(np.unique(allx, axis=0)) == len(allx)                      # no sample twice, across batches and roles
    meta = json.loads((w / "surrogate_data/data_train/meta.json").read_text())
    assert meta["input_shape"] == [4, 16] and meta["input_dim"] == 64 and meta["outputs"] == {"u": [10, 16]}
    pj = json.loads((w / "surrogate_data/problem.json").read_text())
    assert pj["input_kind"] == "field" and pj["input_shape"] == [4, 16] and pj["collection_mode"] == "generator"
    assert np.load(w / "surrogate_data/data_train/Y_u.npy").shape == (87, 10, 16)


def test_input_sampler_collects_image_inputs(tmp_path):
    w = work(tmp_path, SAMPLER, config={"initial_total": 30})
    assert "collection mode: input_sampler" in run(w, "verify")
    run(w, "grow")
    X = np.load(w / "surrogate_data/data_train/X.npy"); y = np.load(w / "surrogate_data/data_train/Y_y.npy")
    assert X.shape == (24, 8, 8) and np.allclose(y, X.mean(axis=(1, 2)))


def test_hard_cap_is_enforced(tmp_path):
    w = work(tmp_path, GENERATOR % ", max_simulations=60", config={"initial_total": 40})
    run(w, "verify")
    out = run(w, "grow-until")
    assert "cut to" in out and "max_simulations=60 reached" in out
    led = json.loads((w / "surrogate_data/simulation_ledger.json").read_text())
    assert led["total_simulations"] == 60
    assert "Max samples reached" in run(w, "grow", ok=False)


def test_field_input_without_a_sampler_is_refused_with_instructions(tmp_path):
    w = work(tmp_path, NOTHING)
    for cmd in ("verify", "grow"):
        out = run(w, cmd, ok=False)
        assert "need a generator or an input sampler" in out and "generator=f(n, seed)" in out


def test_wrong_input_shape_is_caught(tmp_path):
    w = work(tmp_path, GENERATOR.replace("shape=(4, 16)", "shape=(5, 16)") % "")
    assert "per-sample shape (4, 16)" in run(w, "verify", ok=False)


def test_lite_ships_the_same_collector():
    lite = SCRIPTS.parents[1] / "surrogate-modeling-lite" / "scripts"
    for f in FILES + ["simulator_wrapper.py", "problem_def.py"]:
        assert (lite / f).read_bytes() == (SCRIPTS / f).read_bytes(), f


POOL_BAD = '''
import numpy as np
from prepare import ProblemSpec, InputVar, OutputVar
POOL = np.random.default_rng(0).normal(size=(130, 6, 6))
def generate(n, seed):
    idx = np.random.default_rng(seed).choice(len(POOL), size=n, replace=False)
    return POOL[idx], {"y": POOL[idx].mean(axis=(1, 2))}
problem = ProblemSpec(name="pool", inputs=[InputVar("img", "field", shape=(6, 6))], outputs=[OutputVar("y", "scalar")], generator=generate)
'''
POOL_GOOD = POOL_BAD.replace('''def generate(n, seed):
    idx = np.random.default_rng(seed).choice(len(POOL), size=n, replace=False)''', '''START = {"train": 0, "val": 90, "test": 110}
def generate(n, seed, role="train", skip=0):
    idx = np.arange(START[role] + skip, START[role] + skip + n)''')


def test_pool_without_roles_is_caught_and_with_roles_is_disjoint(tmp_path):
    """Independent index draws per call repeat inputs across splits; the collector says so (review, 2026-11-23)."""
    bad = work(tmp_path / "bad", POOL_BAD)
    assert "more than one split" in run(bad, "grow", ok=False)
    good = work(tmp_path / "good", POOL_GOOD)
    run(good, "grow")
    X = {r: np.load(good / "surrogate_data" / f"data_{r}" / "X.npy") for r in ("train", "val", "test")}
    rows = np.concatenate([x.reshape(len(x), -1) for x in X.values()])
    assert len(np.unique(rows, axis=0)) == len(rows) == 100


def test_config_cannot_raise_the_problems_cap(tmp_path):
    w = work(tmp_path, GENERATOR % ", max_simulations=110", config={"max_simulations": 500})
    run(w, "grow")
    assert "max_simulations=110" in run(w, "grow")
    assert sum(len(np.load(w / "surrogate_data" / f"data_{r}" / "X.npy")) for r in ("train", "val", "test")) == 110
