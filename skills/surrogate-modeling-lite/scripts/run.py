"""Surrogate data collection — verify, grow, reset.

This script handles ONLY data collection and simulation management.
Model fitting is done separately via the `regression` skill.

COMMANDS:
  python run.py --problem <module> verify    Test simulator wrapper (3 sims, reusable)
  python run.py --problem <module> grow      Collect more data (costs simulations)
  python run.py --problem <module> grow-until Autonomous loop until budget exhausted
  python run.py --problem <module> reset     Clear all data and state

ENFORCED RULES:
  1. Train/val/test are separate sequences (Sobol for d<=40, LHS for d>40;
     separate seeds for field inputs drawn by a generator or input sampler).
  2. Training data is CUMULATIVE — never discarded.
  3. Every simulation logged in simulation_ledger.json.
  4. Sample counts computed from d (input dimension); for field inputs from
     "initial_total" in the config (default 100).
  5. If the problem or config sets max_simulations, it is a hard cap.

Usage:
    python run.py --problem problem_def verify
    python run.py --problem problem_def grow
    python run.py --problem problem_def grow-until
    python run.py --problem problem_def reset
"""

import argparse
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from prepare import (
    ProblemSpec, Dataset, SimulationLedger,
    collect_data, collect_batch, SAMPLERS,
)


# ---------------------------------------------------------------------------
# Input validation helper
# ---------------------------------------------------------------------------

FIELD_HELP = """Inputs that are not scalar_continuous cannot be sampled from bounds. In problem_def.py give ProblemSpec ONE of:
  generator=f(n, seed) -> (X, Y)            the solver draws its own inputs (simulate(seed, n_samples)-style),
                                            or inputs come from a fixed pool addressed by index
                                            (a pool generator also takes role=, skip=: see the template)
  input_sampler=f(n, seed) -> X, simulator=f(X) -> Y     the case has an input distribution and an X -> Y solver
  simulator=None, dataset_path=...          data already on disk
See simulator_wrapper.py for templates."""


def _validate_problem_inputs(problem):
    """Reject a problem the collector has no way to sample."""
    if problem.input_kind == "scalar":
        return
    if problem.collection_mode in ("generator", "input_sampler", "dataset"):
        return
    non_scalar = [(v.name, v.type) for v in problem.inputs if v.type != "scalar_continuous" or v.shape]
    print(f"ERROR: inputs {non_scalar} need a generator or an input sampler.")
    print(FIELD_HELP)
    sys.exit(1)


def _simulation_cap(problem, config):
    caps = [c for c in (config.get("max_simulations", None), problem.max_simulations) if c is not None]
    return min(caps) if caps else None             # the config can tighten the problem's cap, never raise it


# ---------------------------------------------------------------------------
# Output validation helper
# ---------------------------------------------------------------------------

def _validate_dataset(problem, dataset):
    """Validate a loaded dataset against the problem spec."""
    n = dataset.X.shape[0]
    if dataset.X.dtype == object:
        raise ValueError("X has object dtype — must be numeric")
    if problem.input_kind == "scalar":
        if dataset.X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {dataset.X.shape}")
        if dataset.X.shape[1] != problem.input_dim:
            raise ValueError(f"X has {dataset.X.shape[1]} columns, expected {problem.input_dim}")
    elif problem.x_shape is not None and tuple(dataset.X.shape[1:]) != tuple(problem.x_shape):
        raise ValueError(f"X has per-sample shape {tuple(dataset.X.shape[1:])}, expected {tuple(problem.x_shape)}")
    if not np.all(np.isfinite(dataset.X)):
        raise ValueError("X contains NaN/Inf")
    _validate_outputs(problem, dataset.Y, n)


def _validate_outputs(problem, Y, n_expected):
    """Validate simulator output against ProblemSpec."""
    expected_names = {ov.name for ov in problem.outputs}
    actual_names = set(Y.keys())
    if expected_names != actual_names:
        raise ValueError(f"Output names mismatch: expected {sorted(expected_names)}, got {sorted(actual_names)}")
    for ov in problem.outputs:
        arr = np.asarray(Y[ov.name])
        if arr.dtype == object:
            raise ValueError(f"'{ov.name}': object dtype not allowed")
        if arr.shape[0] != n_expected:
            raise ValueError(f"'{ov.name}': batch dim should be {n_expected}, got {arr.shape[0]}")
        # Scalar outputs: accept (n,) or (n,1)
        if not ov.shape or ov.shape == ():
            if arr.ndim != 1 and not (arr.ndim == 2 and arr.shape[1] == 1):
                raise ValueError(f"'{ov.name}': scalar output should be (n,) or (n,1), got {arr.shape}")
        elif arr.shape[1:] != ov.shape:
            raise ValueError(f"'{ov.name}': expected shape (*,{ov.shape}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"'{ov.name}': NaN/Inf detected")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "seed": 42,
    "growth_factor": 2.0,
    "max_train_samples": 10000,
    "output_dir": "surrogate_data",
}


def compute_sample_plan(d, config, mode="box"):
    """Compute sampling plan from input dimension d (box sampling), or from the
    config's initial_total for field inputs (mode generator / input_sampler)."""
    seed = config["seed"]

    if config.get("initial_total") is not None:
        initial_total = int(config["initial_total"])
    elif mode != "box":
        initial_total = 100
    elif d <= 15:
        initial_total = max(10 * d, 20)
    elif d <= 50:
        initial_total = 5 * d
    else:
        initial_total = 100

    initial_train = max(int(initial_total * 0.7), 8)
    initial_val = max(int(initial_total * 0.2), 8)
    initial_test = max(int(initial_total * 0.1), 8)

    sampler = mode if mode != "box" else ("sobol" if d <= 40 else "lhs")

    return {
        "initial_train": initial_train,
        "initial_val": initial_val,
        "initial_test": initial_test,
        "sampler": sampler,
        "seed_train": seed,
        "seed_val": seed + 10000,
        "seed_test": seed + 20000,
    }


def load_config(path):
    config = dict(DEFAULT_CONFIG)
    if path and Path(path).exists():
        config.update(json.loads(Path(path).read_text()))
    return config


def load_state(out):
    f = out / "run_state.json"
    return json.loads(f.read_text()) if f.exists() else {"iteration": 0, "n_train": 0, "history": []}


def save_state(out, state):
    (out / "run_state.json").write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Setup: load existing data
# ---------------------------------------------------------------------------

def setup(problem, config):
    _validate_problem_inputs(problem)
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    problem.to_json(out / "problem.json")

    state = load_state(out)
    d = problem.input_dim
    mode = problem.collection_mode if problem.input_kind != "scalar" else "box"
    plan = compute_sample_plan(d, config, mode=mode)
    ledger = SimulationLedger.load(str(out / "simulation_ledger.json"))

    (out / "sample_plan.json").write_text(json.dumps(plan, indent=2))

    sampler_fn = SAMPLERS.get(plan["sampler"])
    bounds = problem.input_bounds

    def load_set(name):
        p = out / f"data_{name}"
        if (p / "meta.json").exists():
            ds = Dataset.load(str(p))
            print(f"Loaded {name}: {ds.X.shape[0]} samples")
            return ds
        return None

    train_data = load_set("train")
    val_data = load_set("val")
    test_data = load_set("test")

    if train_data is None and problem.has_existing_data:
        print(f"Loading pre-existing data from {problem.dataset_path}")
        train_data = Dataset.load(problem.dataset_path)
        _validate_dataset(problem, train_data)
        print(f"Pre-existing data validated: {train_data.X.shape[0]} samples")
        train_data.save(str(out / "data_train"))

    ledger.save(str(out / "simulation_ledger.json"))

    return {
        "out": out, "state": state, "plan": plan, "ledger": ledger,
        "sampler_fn": sampler_fn, "bounds": bounds,
        "train_data": train_data, "val_data": val_data, "test_data": test_data,
    }


# ---------------------------------------------------------------------------
# Grow: collect more data
# ---------------------------------------------------------------------------

def do_grow(problem, config, ctx):
    """First grow: create train/val/test. Later grows: add train only."""
    out = ctx["out"]
    state = ctx["state"]
    plan = ctx["plan"]
    ledger = ctx["ledger"]
    sampler_fn = ctx["sampler_fn"]
    bounds = ctx["bounds"]
    train_data = ctx["train_data"]
    val_data = ctx["val_data"]
    test_data = ctx["test_data"]

    iteration = state["iteration"]
    n_grows = sum(1 for h in state["history"] if h.get("command") == "grow")

    # Determine if this is the first grow (need val/test) or a subsequent one (train only)
    is_first_grow = (val_data is None) or (test_data is None)

    # Pre-existing data mode: split existing train data into train/val/test
    if not problem.has_simulator and is_first_grow and train_data is not None:
        print("No simulator — splitting pre-existing data into train/val/test")
        n = train_data.X.shape[0]
        rng = np.random.default_rng(config.get("seed", 42))
        idx = rng.permutation(n)
        n_val = max(int(n * 0.2), 1)
        n_test = max(int(n * 0.1), 1)
        n_train = n - n_val - n_test
        if n_train < 1:
            print(f"ERROR: Not enough samples to split ({n} total)")
            sys.exit(1)

        from prepare import Dataset
        train_idx, val_idx, test_idx = idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:]

        ctx["train_data"] = Dataset(X=train_data.X[train_idx], Y={k: v[train_idx] for k, v in train_data.Y.items()}, iteration=0, wall_time=0.0)
        ctx["val_data"] = Dataset(X=train_data.X[val_idx], Y={k: v[val_idx] for k, v in train_data.Y.items()}, iteration=0, wall_time=0.0)
        ctx["test_data"] = Dataset(X=train_data.X[test_idx], Y={k: v[test_idx] for k, v in train_data.Y.items()}, iteration=0, wall_time=0.0)

        for role, d in [("train", ctx["train_data"]), ("val", ctx["val_data"]), ("test", ctx["test_data"])]:
            d.save(str(out / f"data_{role}"))

        # Save split indices for downstream skills (PCA, regression)
        np.save(str(out / "train_idx.npy"), train_idx)
        np.save(str(out / "val_idx.npy"), val_idx)
        np.save(str(out / "test_idx.npy"), test_idx)

        print(f"Split: train={n_train}, val={n_val}, test={n_test}")
        state["iteration"] = iteration + 1
        state["n_train"] = n_train
        state["history"].append({"iteration": iteration, "command": "grow", "n_train": n_train, "n_val": n_val, "n_test": n_test, "new_simulations": 0})
        save_state(out, state)
        return 0

    if not problem.has_simulator:
        print("ERROR: Cannot grow — no simulator available and data already split.")
        sys.exit(1)

    # Compute new batch size
    if is_first_grow:
        n_new_train = plan["initial_train"]
        n_new_val = plan["initial_val"]
        n_new_test = plan["initial_test"]
    else:
        # Subsequent grows: add training data only; val/test are fixed
        n_existing_train = train_data.X.shape[0] if train_data is not None else 0
        n_new_train = min(
            int(plan["initial_train"] * config["growth_factor"] ** n_grows),
            config["max_train_samples"] - n_existing_train,
        )
        n_new_train = max(n_new_train, 0)
        n_new_val = 0
        n_new_test = 0

    cap = _simulation_cap(problem, config)
    if cap is not None:
        left = int(cap) - ledger.total()
        if n_new_train + n_new_val + n_new_test > left:
            if is_first_grow:
                print(f"ERROR: the first grow needs {n_new_train + n_new_val + n_new_test} samples, "
                      f"the cap max_simulations={cap} leaves {left}. Lower initial_total in the config.")
                sys.exit(1)
            n_new_train = max(left, 0)
            print(f"max_simulations={cap}: {ledger.total()} used, this grow is cut to {n_new_train} samples.")

    n_total_new = n_new_train + n_new_val + n_new_test

    if n_total_new <= 0:
        print("Max samples reached. Cannot grow further.")
        sys.exit(1)

    new_sims = 0

    for role, n_new, seed_key, data_ref in [
        ("train", n_new_train, "seed_train", "train_data"),
        ("val", n_new_val, "seed_val", "val_data"),
        ("test", n_new_test, "seed_test", "test_data"),
    ]:
        if n_new <= 0:
            continue
        existing = ctx[data_ref]
        n_existing = existing.X.shape[0] if existing is not None else 0
        print(f"Collecting {n_new} {role} samples (seed={plan[seed_key]}, skip={n_existing})")
        d = collect_batch(problem, n_new, seed=plan[seed_key], skip=n_existing,
                          sampler_fn=sampler_fn, iteration=iteration, role=role)
        _validate_outputs(problem, d.Y, n_new)
        ctx[data_ref] = d if existing is None else existing.merge(d)
        ctx[data_ref].save(str(out / f"data_{role}"))
        ledger.record(n_new, role, iteration, plan[seed_key],
                      plan["sampler"], skip=n_existing)
        ledger.save(str(out / "simulation_ledger.json"))   # per role: a crash later in this grow must not lose the count
        new_sims += n_new

    if problem.input_kind != "scalar":
        from _internals import shared_inputs
        dup = shared_inputs({r: (ctx[f"{r}_data"].X if ctx[f"{r}_data"] is not None else None)
                             for r in ("train", "val", "test")})
        if dup:
            print(f"ERROR: the same input appears in more than one split: {dup}. Validation and test errors on this "
                  "data are too low. The generator / input sampler repeats inputs across calls: give it `role` and "
                  "`skip` arguments (pool template in simulator_wrapper.py) or fix its seeding, then `reset` and collect again.")
            sys.exit(1)

    n_t = ctx["train_data"].X.shape[0] if ctx["train_data"] is not None else 0
    n_v = ctx["val_data"].X.shape[0] if ctx["val_data"] is not None else 0
    n_e = ctx["test_data"].X.shape[0] if ctx["test_data"] is not None else 0
    print(f"After grow: train={n_t}, val={n_v}, test={n_e} (total={n_t+n_v+n_e}, +{new_sims} new)")

    # Update state
    state["iteration"] = iteration + 1
    state["n_train"] = n_t
    state["history"].append({
        "iteration": iteration, "command": "grow",
        "n_train": n_t, "n_val": n_v, "n_test": n_e,
        "new_simulations": new_sims,
    })
    save_state(out, state)

    return new_sims


# ---------------------------------------------------------------------------
# Grow-until: autonomous loop
# ---------------------------------------------------------------------------

def do_grow_until(problem, config, ctx):
    """Keep growing until max budget exhausted."""
    _validate_problem_inputs(problem)

    if not problem.has_simulator:
        if ctx["val_data"] is not None and ctx["test_data"] is not None:
            print("No simulator and data already split. Nothing to do.")
            return
        print("No simulator — performing one-time data split only.")
        do_grow(problem, config, ctx)
        return

    max_cycles = 20
    print(f"\nGROW-UNTIL: max {config['max_train_samples']} training samples")

    for cycle in range(max_cycles):
        n_existing = ctx["train_data"].X.shape[0] if ctx["train_data"] is not None else 0
        if n_existing >= config["max_train_samples"]:
            print(f"Max training samples reached ({n_existing}). Done.")
            break
        cap = _simulation_cap(problem, config)
        if cap is not None and ctx["ledger"].total() >= int(cap):
            print(f"max_simulations={cap} reached. Done.")
            break
        print(f"\n--- Cycle {cycle} ---")
        do_grow(problem, config, ctx)

    n_t = ctx["train_data"].X.shape[0] if ctx["train_data"] is not None else 0
    n_v = ctx["val_data"].X.shape[0] if ctx["val_data"] is not None else 0
    n_e = ctx["test_data"].X.shape[0] if ctx["test_data"] is not None else 0
    print(f"\nGrow-until finished. Total: train={n_t}, val={n_v}, test={n_e}")


# ---------------------------------------------------------------------------
# Verify: test simulator wrapper
# ---------------------------------------------------------------------------

def do_verify(problem, config):
    print(f"\n{'='*60}")
    print("VERIFY: Testing simulator wrapper")
    print(f"{'='*60}")

    _validate_problem_inputs(problem)
    if problem.input_kind != "scalar":
        return do_verify_field(problem, config)

    d = problem.input_dim
    bounds = problem.input_bounds

    # Check for reference data
    cwd = Path(".")
    data_exts = {".csv", ".json", ".npy", ".npz", ".h5", ".hdf5", ".xlsx", ".txt", ".dat"}
    ref_files = [f for f in cwd.glob("reference_output/*")
                 if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in data_exts]
    if ref_files:
        print("\nREFERENCE DATA FOUND — read these before writing the wrapper:")
        for f in ref_files:
            print(f"  {f}  ({f.stat().st_size:,} bytes)")
        print()

    n_test = 3
    sampler_fn = SAMPLERS["sobol" if d <= 40 else "lhs"]
    seed = config.get("seed", 42)
    X = sampler_fn(bounds, n_test, seed=seed, skip=0)

    print(f"Input dimension: d={d}")
    print(f"Input bounds: {bounds.tolist()}")
    print(f"Test points ({n_test}):")
    for i in range(n_test):
        print(f"  X[{i}] = {X[i].tolist()}")

    # Stage 1: call problem.simulator
    print(f"\n--- Stage 1: Call problem.simulator ---")
    if not problem.has_simulator:
        print("FAIL: problem.simulator is not set. Set it in problem_def.py.")
        sys.exit(1)

    try:
        Y = problem.simulator(X)
    except NotImplementedError:
        print("FAIL: simulate() not implemented.")
        sys.exit(1)
    except Exception:
        import traceback
        print("FAIL: simulate() raised an error:")
        traceback.print_exc()
        sys.exit(1)

    if not isinstance(Y, dict):
        print(f"FAIL: simulate() must return a dict, got {type(Y).__name__}")
        sys.exit(1)

    print(f"simulate() returned dict with keys: {list(Y.keys())}")
    for name, arr in Y.items():
        arr = np.asarray(arr)
        Y[name] = arr
        print(f"  '{name}': shape={arr.shape}, dtype={arr.dtype}")
    print("Stage 1 PASSED")

    # Stage 2: check against ProblemSpec
    print(f"\n--- Stage 2: Check against ProblemSpec ---")
    expected_names = {ov.name for ov in problem.outputs}
    actual_names = set(Y.keys())
    if expected_names != actual_names:
        print(f"FAIL: output names don't match. Expected {sorted(expected_names)}, got {sorted(actual_names)}")
        sys.exit(1)

    all_ok = True
    for ov in problem.outputs:
        arr = Y[ov.name]
        print(f"  '{ov.name}' (type={ov.type}):")
        if arr.shape[0] != n_test:
            print(f"    FAIL: batch dim should be {n_test}, got {arr.shape[0]}")
            all_ok = False
        else:
            print(f"    Batch dim: OK")
        if ov.shape and arr.shape[1:] != ov.shape:
            print(f"    FAIL: shape should be {ov.shape}, got {arr.shape[1:]}")
            all_ok = False
        if not np.all(np.isfinite(arr)):
            print(f"    FAIL: NaN/Inf detected")
            all_ok = False
        else:
            print(f"    Values: all finite")

    # Programmatic validation (catches anything the verbose checks above might miss)
    if all_ok:
        try:
            _validate_outputs(problem, Y, n_test)
        except ValueError as e:
            print(f"FAIL (validation): {e}")
            all_ok = False

    if all_ok:
        # Save verify results as initial training data (always overwrite —
        # the wrapper may have changed since last verify)
        out = Path(config.get("output_dir", "surrogate_data"))
        out.mkdir(parents=True, exist_ok=True)
        train_dir = out / "data_train"
        if (train_dir / "meta.json").exists():
            print(f"\nOverwriting previous verify data (wrapper may have changed).")
        Dataset(X=X, Y=Y, iteration=-1, wall_time=0.0).save(str(train_dir))
        ledger = SimulationLedger.load(str(out / "simulation_ledger.json"))
        ledger.record(n_test, "train", -1, seed, "sobol" if d <= 40 else "lhs", skip=0)
        ledger.save(str(out / "simulation_ledger.json"))
        print(f"\nSaved {n_test} verify samples as initial training data.")

        print(f"\n{'='*60}")
        print("VERIFY PASSED")
        print(f"Next: python run.py --problem problem_def grow")
        print(f"{'='*60}")
    else:
        print(f"\nVERIFY FAILED — fix simulator_wrapper.py")
        sys.exit(1)


def do_verify_field(problem, config):
    """Verify for field inputs: draw 3 samples the way grow will, check shapes."""
    mode = problem.collection_mode
    n_test, seed = 3, config.get("seed", 42)
    print(f"Input kind: field | collection mode: {mode} | declared input shape: {problem.x_shape}")
    if mode == "dataset":
        ds = Dataset.load(problem.dataset_path)
        _validate_dataset(problem, ds)
        print(f"Dataset: X {ds.X.shape}, " + ", ".join(f"{k} {v.shape}" for k, v in ds.Y.items()))
        print("VERIFY PASSED (dataset on disk; nothing was simulated)")
        print("Next: python run.py --problem problem_def grow   (splits it into train/val/test)")
        return
    cap = _simulation_cap(problem, config)
    out = Path(config.get("output_dir", "surrogate_data"))
    ledger = SimulationLedger.load(str(out / "simulation_ledger.json"))
    if cap is not None and ledger.total() + n_test > int(cap):
        print(f"FAIL: verify needs {n_test} samples; max_simulations={cap}, {ledger.total()} already used.")
        sys.exit(1)
    try:
        d = collect_batch(problem, n_test, seed=seed, skip=0, iteration=-1)
        _validate_dataset(problem, d)
        again = collect_batch(problem, 1, seed=seed + 10000, skip=0, iteration=-1) if cap is None else None
    except Exception:
        import traceback
        print(f"FAIL: collecting {n_test} samples raised an error:")
        traceback.print_exc()
        sys.exit(1)
    print(f"  X: shape={d.X.shape}, dtype={d.X.dtype}")
    for name, arr in d.Y.items():
        print(f"  '{name}': shape={arr.shape}, dtype={arr.dtype}")
    if d.X.shape[0] > 1 and np.array_equal(d.X[0], d.X[1]):
        print("FAIL: the first two inputs are identical; the generator or sampler is not varying the input.")
        sys.exit(1)
    if again is not None and np.array_equal(again.X[0], d.X[0]):
        print("FAIL: a different seed returned the same input; val/test would duplicate train.")
        sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    d.save(str(out / "data_train"))
    ledger.record(n_test, "train", -1, seed, mode, skip=0)
    if again is not None:
        ledger.record(1, "verify", -1, seed + 10000, mode, skip=0)
    ledger.save(str(out / "simulation_ledger.json"))
    print(f"\nSaved {n_test} verify samples as initial training data.")
    print(f"\n{'='*60}\nVERIFY PASSED\nNext: python run.py --problem problem_def grow\n{'='*60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Surrogate data collection: verify, grow, grow-until, reset.")
    parser.add_argument("command", choices=["verify", "grow", "grow-until", "reset"])
    parser.add_argument("--problem", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)

    args = parser.parse_args()

    sys.path.insert(0, ".")
    mod = importlib.import_module(args.problem)
    problem = mod.problem

    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir

    if args.command == "reset":
        out = Path(config["output_dir"])
        if out.exists():
            shutil.rmtree(str(out))
            print(f"Cleared {out}")
        sys.exit(0)

    if args.command == "verify":
        do_verify(problem, config)
        sys.exit(0)

    ctx = setup(problem, config)
    d = problem.input_dim
    iteration = ctx["state"]["iteration"]
    print(f"\n{'='*60}")
    print(f"COMMAND: {args.command} | ITERATION {iteration} | d={d}")
    print(f"{'='*60}")

    if args.command == "grow":
        do_grow(problem, config, ctx)
    elif args.command == "grow-until":
        do_grow_until(problem, config, ctx)
