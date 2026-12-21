"""Internal implementation — DO NOT READ THIS FILE.

Internals for surrogate data collection: sampling, ledger, data structures,
and evaluation helpers. Not all helpers are wired into run.py commands.

If something breaks, read prepare.py first (~19 lines, the public API).
Only read this file if prepare.py doesn't answer your question.
"""

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Literal

import numpy as np


# ---------------------------------------------------------------------------
# Problem specification
# ---------------------------------------------------------------------------

@dataclass
class InputVar:
    """One input variable of the surrogate problem.

    type meanings:
      scalar_continuous — bounded real number (e.g., viscosity, volume)
      scalar_discrete   — integer or categorical (e.g., material ID)
      functional        — a function given as input (e.g., forcing profile)
      field             — an array given as input: an initial condition, a
                          coefficient field, an image, the first frames of a
                          trajectory. Give its per-sample `shape`.

    Only scalar_continuous inputs can be sampled from their bounds. Any other
    type needs ProblemSpec.input_sampler or ProblemSpec.generator (see there).
    """
    name: str
    type: Literal["scalar_continuous", "scalar_discrete", "functional", "field"]
    lower: float = 0.0
    upper: float = 1.0
    units: str = ""
    shape: tuple = ()              # per-sample shape of a field/functional input


@dataclass
class OutputVar:
    """One output variable of the surrogate problem.

    type meanings and expected array shapes (n = number of samples):

      scalar        — (n,) or (n, 1)
                      One number per sample.
                      Example: injection time, peak force.

      vector        — (n, d)
                      Fixed-length vector per sample.
                      Example: concentrations in 5 compartments at steady state.

      curve         — (n, n_t)
                      Function of one coordinate (usually time) per sample.
                      The coordinate grid is stored in `grid` (shape (n_t,)).
                      Example: drug flux over 24 hours.

      field         — (n, *spatial_shape) or (n, *spatial_shape, n_components)
                      Function of space per sample, optionally multi-component.
                      The spatial coordinates are stored in `grid`.
                      Example: velocity field (nx, ny, 3) for x/y/z components.

      spatiotemporal — (n, n_t, *spatial_shape) or (n, n_t, *spatial_shape, n_comp)
                      Field that also varies in time. `grid` stores the time
                      vector; `spatial_grid` stores the spatial coordinates.
                      Example: velocity field evolving over time.

      distribution  — varies; use scalar evaluation as fallback.
    """
    name: str
    type: Literal["scalar", "vector", "curve", "field", "spatiotemporal",
                   "distribution"]
    shape: tuple = ()              # shape per sample (excluding batch dim)
    units: str = ""
    grid: np.ndarray = None        # coordinate grid: time for curve/spatiotemporal,
                                   #                  spatial for field
    spatial_grid: np.ndarray = None  # spatial grid for spatiotemporal outputs
    component_names: list[str] = None  # e.g., ["velocity_x", "velocity_y", "pressure"]


@dataclass
class ProblemSpec:
    """Complete characterization of the surrogate problem.

    Two modes of operation:

    1. Callable simulator (adaptive loop):
       Set `simulator` to a Python callable f(X) -> Y.
       run.py will call it repeatedly, growing the dataset.

    2. Pre-existing data (no simulator):
       Set `simulator = None` and `dataset_path` to a directory
       containing saved data (X.npy, Y_*.npy, meta.json).
       run.py will load it and skip the collection step.

    For remote simulators (SLURM, Docker, etc.):
       Set `simulator` to a callable that handles job submission
       and result retrieval internally.

    Inputs that are not scalars (fields, images, initial conditions) cannot be
    sampled from a box. Pick the one that matches how the case makes a sample:

    a. Seeded generator — the solver draws its own input and returns the whole
       sample (most PDE benchmark solvers: `simulate(seed, n_samples)`), or the
       case offers a fixed pool of inputs addressed by index:
           generator = f(n, seed) -> (X, Y)
       A pool generator must take `role` and `skip` too and give each role its
       own region of the pool (template in simulator_wrapper.py); independent
       random draws per call would put the same input in train and test.
       X is (n, *input_shape), Y is a dict of (n, *shape) arrays. The function
       decides what part of the solver's return is the input (for example the
       first frames) and what is the output. Calls with different seeds must
       give different samples.

    b. Input sampler plus simulator — the case gives a way to draw inputs and
       a solver that maps an input to an output:
           input_sampler = f(n, seed) -> X      (n, *input_shape)
           simulator     = f(X) -> Y
    """
    name: str
    inputs: list[InputVar]
    outputs: list[OutputVar]
    description: str = ""

    # --- Data source (one of these) ---
    simulator: Callable = None      # f(X) -> Y, X is (n, d_in), Y is dict of arrays
    dataset_path: str = None        # path to pre-existing Dataset directory

    # --- Cost & execution ---
    cost_per_sample: float = 1.0    # estimated wall-clock seconds per simulator call
    requires_remote: str = None     # hostname if remote execution needed (e.g., "gautschi.rcac.purdue.edu")

    # --- Non-scalar inputs (see the class docstring) ---
    input_sampler: Callable = None  # f(n, seed) -> X of shape (n, *input_shape)
    generator: Callable = None      # f(n, seed) -> (X, Y dict)
    input_shape: tuple = None       # per-sample shape of X; default: the one field input's shape
    max_simulations: int = None     # hard cap on samples collected (all roles); None = no cap

    @property
    def input_dim(self):
        return len([v for v in self.inputs if v.type == "scalar_continuous"])

    @property
    def input_kind(self) -> str:
        """'scalar' when every input is scalar_continuous, otherwise 'field'."""
        if all(v.type == "scalar_continuous" and not v.shape for v in self.inputs):
            return "scalar"
        return "field"

    @property
    def x_shape(self):
        """Per-sample shape of X, or None when it is only known from data."""
        if self.input_kind == "scalar":
            return (self.input_dim,)
        if self.input_shape is not None:
            return tuple(self.input_shape)
        shaped = [tuple(v.shape) for v in self.inputs if v.shape]
        if len(shaped) == 1 and len(self.inputs) == 1:
            return shaped[0]
        return None

    @property
    def collection_mode(self) -> str:
        """How samples are made: box | generator | input_sampler | dataset | none."""
        if self.generator is not None:
            return "generator"
        if self.input_sampler is not None and self.simulator is not None:
            return "input_sampler"
        if self.simulator is not None and self.input_kind == "scalar":
            return "box"
        if self.dataset_path is not None:
            return "dataset"
        return "none"

    @property
    def input_bounds(self):
        return np.array([[v.lower, v.upper] for v in self.inputs
                         if v.type == "scalar_continuous"])

    @property
    def has_simulator(self) -> bool:
        return self.simulator is not None or self.generator is not None

    @property
    def has_existing_data(self) -> bool:
        return self.dataset_path is not None

    def to_json(self, path):
        d = {
            "name": self.name,
            "description": self.description,
            "inputs": [{k: (list(val) if k == "shape" else val) for k, val in asdict(v).items()
                        if not (k == "shape" and not val)} for v in self.inputs],
            "outputs": [{k: v for k, v in asdict(o).items()
                         if k not in ("grid", "spatial_grid")}
                        for o in self.outputs],
            "input_dim": self.input_dim,
            "cost_per_sample": self.cost_per_sample,
            "requires_remote": self.requires_remote,
            "has_simulator": self.has_simulator,
            "has_existing_data": self.has_existing_data,
        }
        if self.input_kind != "scalar":
            d["input_kind"] = self.input_kind
            d["input_shape"] = list(self.x_shape) if self.x_shape is not None else None
            d["collection_mode"] = self.collection_mode
        if self.max_simulations is not None:
            d["max_simulations"] = int(self.max_simulations)
        Path(path).write_text(json.dumps(d, indent=2, default=str))


# ---------------------------------------------------------------------------
# Sampling strategies
# ---------------------------------------------------------------------------
#
# DESIGN RULES (enforced by run.py):
#
# 1. Train, val, and test sets are SEPARATE sequences (Sobol for d<=40,
#    LHS for d>40) with different seeds. Each is independently
#    space-filling. They are never random subsets of a single batch.
#
# 2. Val and test sets are generated ONCE on the first grow and never
#    change. Only training data grows on subsequent iterations.
#
# 3. Training data is CUMULATIVE. New samples are appended each iteration.
#    Previous simulations are NEVER discarded or re-run.
#
# 4. A ledger (simulation_ledger.json) records batch provenance
#    (counts, seeds, sampler). Actual inputs stored in data_*
#    directories.
# ---------------------------------------------------------------------------

def sample_sobol(bounds: np.ndarray, n: int, seed: int = 0,
                 skip: int = 0) -> np.ndarray:
    """Generate Sobol samples in the physical box defined by bounds.

    Sobol sequences are nested: the first n points of a 2n-point sequence
    are identical to the n-point sequence. To grow a set from n_old to
    n_new, call with skip=n_old to get only the NEW points. The combined
    set (old + new) is a single space-filling Sobol sequence.

    Args:
        bounds: (d, 2) array of [lower, upper] per dimension.
        n: number of NEW samples to generate.
        seed: scramble seed (same seed = same sequence).
        skip: number of points to skip (= size of existing set with same seed).

    Returns:
        X: (n, d) array of NEW samples in physical space.
    """
    from scipy.stats.qmc import Sobol
    d = bounds.shape[0]
    sampler = Sobol(d, scramble=True, seed=seed)
    total = skip + n
    m = int(np.ceil(np.log2(max(total, 2))))
    X_unit_all = sampler.random_base2(m)[:total]
    X_unit_new = X_unit_all[skip:]
    X = bounds[:, 0] + X_unit_new * (bounds[:, 1] - bounds[:, 0])
    return X


def sample_latin_hypercube(bounds: np.ndarray, n: int, seed: int = 0,
                           skip: int = 0) -> np.ndarray:
    """Generate Latin Hypercube samples in the physical box.

    LHS is NOT nested — each call generates an independent design.
    The skip parameter offsets the seed (seed + skip) to produce a
    different design per batch. The merged training set will NOT be
    a single LHS design; each batch is independently space-filling.
    """
    from scipy.stats.qmc import LatinHypercube
    d = bounds.shape[0]
    # Use seed + skip to get a different design for each batch
    sampler = LatinHypercube(d, seed=seed + skip)
    X_unit = sampler.random(n)
    X = bounds[:, 0] + X_unit * (bounds[:, 1] - bounds[:, 0])
    return X


SAMPLERS = {
    "sobol": sample_sobol,
    "lhs": sample_latin_hypercube,
}


# ---------------------------------------------------------------------------
# Evaluation set sizing via CLT
# ---------------------------------------------------------------------------

def compute_eval_set_size(rmse_relative_tolerance: float = 0.1,
                          confidence: float = 0.95,
                          min_n: int = 16) -> int:
    """Compute the minimum number of val/test samples needed so that the
    RMSE estimate is accurate to within `rmse_relative_tolerance` of its
    true value, at the given confidence level.

    Derivation (CLT on squared errors):
        Let e_i = y_true_i - y_pred_i.
        MSE = (1/n) Σ e_i².  We want SE(MSE)/MSE < δ (the tolerance on MSE).
        Since RMSE = sqrt(MSE), the relative error on RMSE is ~δ/2.
        So we size for MSE tolerance = 2 * rmse_relative_tolerance.

        By CLT: SE(MSE) = std(e²) / sqrt(n).
        The coefficient of variation CV(e²) = std(e²)/mean(e²).
        For Gaussian errors, CV(e²) = sqrt(2) ≈ 1.41.
        Conservative assumption: CV(e²) ≤ 3 (allows for heavy tails).

        Required n = (z * CV / δ_mse)²
        where z is the normal quantile for the confidence level.

    Args:
        rmse_relative_tolerance: desired relative accuracy of the RMSE
            estimate. E.g., 0.1 means the estimated RMSE is within ±10%
            of the true RMSE with the given confidence.
        confidence: confidence level (default 0.95).
        min_n: absolute minimum (default 16).

    Returns:
        n: minimum number of evaluation samples.
    """
    from scipy.stats import norm
    z = norm.ppf((1 + confidence) / 2)  # e.g., 1.96 for 95%
    cv_squared_errors = 3.0  # conservative
    delta_mse = 2 * rmse_relative_tolerance  # MSE tolerance from RMSE tolerance

    n = int(np.ceil((z * cv_squared_errors / delta_mse) ** 2))
    return max(n, min_n)


def verify_rmse_accuracy(squared_errors: np.ndarray,
                         rmse_relative_tolerance: float = 0.1,
                         confidence: float = 0.95) -> dict:
    """After evaluation, verify that the RMSE estimate is accurate enough.

    Computes the actual standard error of the MSE estimate using the
    observed squared errors, and checks whether it meets the tolerance.

    Args:
        squared_errors: (n,) array of (y_true - y_pred)² values.
        rmse_relative_tolerance: desired relative accuracy of RMSE.
        confidence: confidence level.

    Returns:
        dict with:
            n: number of samples used
            mse: estimated MSE
            rmse: estimated RMSE
            se_mse: standard error of the MSE estimate
            relative_error_mse: SE(MSE) / MSE
            relative_error_rmse: approximate relative error of RMSE (~δ_mse/2)
            rmse_ci_lower, rmse_ci_upper: confidence interval for RMSE
            sufficient: whether the tolerance is met
    """
    from scipy.stats import norm
    z = norm.ppf((1 + confidence) / 2)

    n = len(squared_errors)
    mse = float(np.mean(squared_errors))
    rmse = float(np.sqrt(mse)) if mse > 0 else 0.0

    if mse < 1e-30 or n < 2:
        return {
            "n": n, "mse": mse, "rmse": rmse,
            "se_mse": 0.0, "relative_error_mse": 0.0,
            "relative_error_rmse": 0.0,
            "rmse_ci_lower": rmse, "rmse_ci_upper": rmse,
            "sufficient": True,
            "confidence": confidence,
        }

    se_mse = float(np.std(squared_errors, ddof=1) / np.sqrt(n))
    rel_err_mse = se_mse / mse
    rel_err_rmse = rel_err_mse / 2  # delta method: δ(RMSE) ≈ δ(MSE)/2

    # Confidence interval for MSE, then transform to RMSE
    mse_lo = max(mse - z * se_mse, 0)
    mse_hi = mse + z * se_mse
    rmse_lo = float(np.sqrt(mse_lo))
    rmse_hi = float(np.sqrt(mse_hi))

    return {
        "n": n,
        "mse": mse,
        "rmse": rmse,
        "se_mse": se_mse,
        "relative_error_mse": rel_err_mse,
        "relative_error_rmse": rel_err_rmse,
        "rmse_ci_lower": rmse_lo,
        "rmse_ci_upper": rmse_hi,
        "sufficient": rel_err_rmse <= rmse_relative_tolerance,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Simulation ledger
# ---------------------------------------------------------------------------

@dataclass
class SimulationLedger:
    """Tracks every simulation call. Enforces that no simulation is wasted."""
    entries: list = field(default_factory=list)

    def record(self, n: int, role: str, iteration: int, seed: int,
               sampler: str, skip: int = 0):
        self.entries.append({
            "n": n,
            "role": role,           # "train", "val", or "test"
            "iteration": iteration,
            "seed": seed,
            "skip": skip,           # Sobol skip value (existing points in this sequence)
            "sampler": sampler,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

    def total(self, role: str = None) -> int:
        if role:
            return sum(e["n"] for e in self.entries if e["role"] == role)
        return sum(e["n"] for e in self.entries)

    def save(self, path: str):
        Path(path).write_text(json.dumps({
            "total_simulations": self.total(),
            "train_simulations": self.total("train"),
            "val_simulations": self.total("val"),
            "test_simulations": self.total("test"),
            "entries": self.entries,
        }, indent=2))

    @classmethod
    def load(cls, path: str):
        if not Path(path).exists():
            return cls()
        d = json.loads(Path(path).read_text())
        ledger = cls()
        ledger.entries = d.get("entries", [])
        return ledger


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """Collected simulation data."""
    X: np.ndarray                      # (n, d_in) inputs, or (n, *input_shape) for field inputs
    Y: dict[str, np.ndarray]           # output_name -> (n, *shape) arrays
    iteration: int = 0                 # which collection iteration
    wall_time: float = 0.0             # seconds spent collecting

    def save(self, path: str):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "X.npy", self.X)
        for name, arr in self.Y.items():
            np.save(path / f"Y_{name}.npy", arr)
        meta = {
            "n_samples": int(self.X.shape[0]),
            "input_dim": int(self.X.shape[1]) if self.X.ndim == 2 else int(np.prod(self.X.shape[1:])),
            **({} if self.X.ndim == 2 else {"input_shape": [int(k) for k in self.X.shape[1:]]}),
            "outputs": {name: list(arr.shape[1:]) for name, arr in self.Y.items()},
            "iteration": self.iteration,
            "wall_time": self.wall_time,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str):
        path = Path(path)
        X = np.load(path / "X.npy")
        meta = json.loads((path / "meta.json").read_text())
        Y = {}
        for name in meta["outputs"]:
            Y[name] = np.load(path / f"Y_{name}.npy")
        return cls(X=X, Y=Y, iteration=meta["iteration"],
                   wall_time=meta["wall_time"])

    def merge(self, other: "Dataset") -> "Dataset":
        """Merge two datasets (e.g., adding new samples).

        Raises KeyError if output keys don't match — no silent data loss.
        """
        if set(self.Y.keys()) != set(other.Y.keys()):
            raise KeyError(
                f"Cannot merge datasets with different output keys. "
                f"self has {sorted(self.Y.keys())}, other has {sorted(other.Y.keys())}"
            )
        X = np.concatenate([self.X, other.X], axis=0)
        Y = {}
        for name in self.Y:
            Y[name] = np.concatenate([self.Y[name], other.Y[name]], axis=0)
        return Dataset(X=X, Y=Y,
                       iteration=max(self.iteration, other.iteration),
                       wall_time=self.wall_time + other.wall_time)


def collect_data(problem: ProblemSpec, X: np.ndarray, iteration: int = 0) -> Dataset:
    """Run the simulator on input samples and collect outputs.

    Args:
        problem: the problem specification with simulator callable.
        X: (n, d_in) input samples.
        iteration: current iteration number for bookkeeping.

    Returns:
        Dataset with collected inputs and outputs.
    """
    t0 = time.time()
    Y = problem.simulator(X)
    wall_time = time.time() - t0
    return Dataset(X=X, Y=Y, iteration=iteration, wall_time=wall_time)


def batch_seed(seed: int, skip: int) -> int:
    """Seed for one batch of a role, given how many samples the role already has.

    Batches of the same role, and the three roles, never share a seed: the
    result is drawn from SeedSequence([seed, skip]) rather than seed + skip.
    """
    return int(np.random.SeedSequence([int(seed), int(skip)]).generate_state(1)[0] % (2**31 - 1))


def _role_kwargs(fn, role, skip):
    """role= and skip= for a sampling function that declares them, nothing otherwise."""
    import inspect
    try:
        names = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in (("role", role), ("skip", int(skip))) if k in names}


def shared_inputs(splits: dict) -> dict:
    """Count input samples that appear in more than one split. splits: {role: X}. Returns {"train/val": k, ...}."""
    import hashlib
    keys = {r: {hashlib.sha1(np.ascontiguousarray(x).tobytes()).digest() for x in X} for r, X in splits.items() if X is not None}
    roles = sorted(keys)
    out = {}
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            n = len(keys[a] & keys[b])
            if n:
                out[f"{a}/{b}"] = n
    return out


def collect_batch(problem: ProblemSpec, n: int, seed: int, skip: int = 0,
                  sampler_fn=None, iteration: int = 0, role: str = "train") -> Dataset:
    """Collect n new samples in whichever way the problem makes them.

    A generator or input sampler that also takes `role` and `skip` keywords is
    given them (role is "train", "val" or "test"; skip is how many samples that
    role already has). A fixed pool needs them to keep the splits disjoint.

    box           — sampler_fn over the scalar bounds, then problem.simulator(X)
    input_sampler — problem.input_sampler(n, batch_seed), then problem.simulator(X)
    generator     — problem.generator(n, batch_seed) -> (X, Y)
    """
    mode = problem.collection_mode
    t0 = time.time()
    if mode == "box":
        X = sampler_fn(problem.input_bounds, n, seed=seed, skip=skip)
        Y = problem.simulator(X)
    elif mode == "input_sampler":
        X = np.asarray(problem.input_sampler(n, batch_seed(seed, skip), **_role_kwargs(problem.input_sampler, role, skip)))
        Y = problem.simulator(X)
    elif mode == "generator":
        out = problem.generator(n, batch_seed(seed, skip), **_role_kwargs(problem.generator, role, skip))
        if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict)):
            raise TypeError("generator(n, seed) must return (X, Y) with Y a dict of arrays")
        X, Y = np.asarray(out[0]), out[1]
    else:
        raise RuntimeError(f"cannot collect: collection_mode is {mode!r}")
    Y = {k: np.asarray(v) for k, v in Y.items()}
    if X.shape[0] != n:
        raise ValueError(f"X has {X.shape[0]} samples, asked for {n}")
    if problem.x_shape is not None and tuple(X.shape[1:]) != tuple(problem.x_shape):
        raise ValueError(f"X has per-sample shape {tuple(X.shape[1:])}, problem says {tuple(problem.x_shape)}")
    return Dataset(X=X, Y=Y, iteration=iteration, wall_time=time.time() - t0)


# ---------------------------------------------------------------------------
# Data splits — NOT random subsets.
# Train, val, and test are separate sequences — Sobol for d<=40, LHS for d>40 (see run.py).
# This function is kept for backward compatibility with pre-existing data.
# ---------------------------------------------------------------------------

def split_indices(n: int, train: float = 0.7, val: float = 0.2,
                  seed: int = 42) -> dict[str, np.ndarray]:
    """Deterministic train/val/test split indices (legacy, for pre-existing data only)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(n * train)
    n_val = int(n * val)
    return {
        "train": np.sort(idx[:n_train]),
        "val": np.sort(idx[n_train:n_train + n_val]),
        "test": np.sort(idx[n_train + n_val:]),
    }


# ---------------------------------------------------------------------------
# Evaluation metrics — type-aware
# ---------------------------------------------------------------------------
#
# The right error measure depends on the output type:
#
#   scalar   — one number per sample.
#              Primary metric: RMSE across samples.
#              NRMSE = RMSE / std(y_true) — fraction of output variation
#              explained. Also report R².
#
#   vector   — fixed-length vector per sample (e.g., compartment
#              concentrations at steady state).
#              Compute per-component RMSE and NRMSE, then summarize
#              (median and max across components).
#
#   curve    — function of one variable (usually time) per sample.
#              For each sample, compute RMSE across the curve.
#              Then average across samples.
#              NRMSE = mean-over-samples(RMSE_i) / std(all true values).
#              Also report per-timestep error if the curve is on a
#              shared time grid.
#
#   field    — function of space (or space+time) per sample.
#              Same logic as curve but higher-dimensional.
#              Per-component NRMSE when multiple field components exist
#              (e.g., velocity_x, velocity_y, velocity_z, pressure).
#
# The evaluate() function below dispatches automatically based on the
# OutputVar.type declared in the ProblemSpec.
# ---------------------------------------------------------------------------


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean squared error between two arrays of the same shape."""
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _nrmse(a: np.ndarray, b: np.ndarray) -> float:
    """NRMSE = RMSE / std(true). Lower is better."""
    r = _rmse(a, b)
    s = float(np.std(a))
    if s < 1e-12:
        return 0.0 if r < 1e-12 else float("inf")
    return r / s


def _r_squared(a: np.ndarray, b: np.ndarray) -> float:
    """Coefficient of determination."""
    ss_res = float(np.sum((a - b) ** 2))
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else -float("inf")
    return 1.0 - ss_res / ss_tot


def _per_sample_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """RMSE computed independently for each sample (row).
    y_true, y_pred: (n_samples, *output_shape).
    Returns: (n_samples,) array of per-sample RMSE values.
    """
    n = y_true.shape[0]
    residuals = (y_true - y_pred).reshape(n, -1)
    return np.sqrt(np.mean(residuals ** 2, axis=1))


# ---- Type-specific evaluation functions -----------------------------------

def eval_scalar(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate a scalar output. y_true, y_pred: (n_samples,) or (n_samples,1)."""
    yt = y_true.ravel()
    yp = y_pred.ravel()
    return {
        "nrmse": _nrmse(yt, yp),
        "rmse": _rmse(yt, yp),
        "r2": _r_squared(yt, yp),
        "max_abs_error": float(np.max(np.abs(yt - yp))),
        "output_type": "scalar",
    }


def eval_vector(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate a vector output. y_true, y_pred: (n_samples, n_components).
    Reports per-component NRMSE and summary statistics."""
    n_components = y_true.shape[1]
    comp_nrmse = []
    comp_detail = {}
    for j in range(n_components):
        n = _nrmse(y_true[:, j], y_pred[:, j])
        comp_nrmse.append(n)
        comp_detail[f"component_{j}"] = {
            "nrmse": n,
            "rmse": _rmse(y_true[:, j], y_pred[:, j]),
            "r2": _r_squared(y_true[:, j], y_pred[:, j]),
        }
    comp_nrmse = np.array(comp_nrmse)
    return {
        "nrmse": float(np.median(comp_nrmse)),      # summary: median across components
        "max_component_nrmse": float(np.max(comp_nrmse)),
        "rmse": _rmse(y_true, y_pred),               # overall
        "r2": _r_squared(y_true.ravel(), y_pred.ravel()),
        "per_component": comp_detail,
        "output_type": "vector",
    }


def eval_curve(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate a curve output. y_true, y_pred: (n_samples, n_timesteps).
    For each sample, compute RMSE across the curve. Then report statistics
    across samples, plus overall NRMSE."""
    per_sample = _per_sample_rmse(y_true, y_pred)
    return {
        "nrmse": _nrmse(y_true, y_pred),              # global
        "rmse": _rmse(y_true, y_pred),
        "r2": _r_squared(y_true.ravel(), y_pred.ravel()),
        "per_sample_rmse_mean": float(np.mean(per_sample)),
        "per_sample_rmse_max": float(np.max(per_sample)),
        "per_sample_rmse_std": float(np.std(per_sample)),
        "output_type": "curve",
    }


def eval_field(y_true: np.ndarray, y_pred: np.ndarray, component_names: list = None) -> dict:
    """Evaluate a field output. y_true, y_pred: (n_samples, *spatial_dims)
    or (n_samples, *spatial_dims, n_components).

    Args:
        component_names: explicit list of component names (e.g., ["vel_x", "vel_y", "vel_z"]).
            If provided, the last axis is treated as components.
            If None, the output is treated as a scalar field (no component split).
    """
    if component_names is not None and len(component_names) > 0:
        n_comp = y_true.shape[-1]
        comp_nrmse = []
        comp_detail = {}
        for j in range(n_comp):
            yt_j = y_true[..., j]
            yp_j = y_pred[..., j]
            n = _nrmse(yt_j, yp_j)
            comp_nrmse.append(n)
            comp_detail[f"component_{j}"] = {
                "nrmse": n,
                "rmse": _rmse(yt_j, yp_j),
            }
        comp_nrmse = np.array(comp_nrmse)
        return {
            "nrmse": float(np.median(comp_nrmse)),
            "max_component_nrmse": float(np.max(comp_nrmse)),
            "rmse": _rmse(y_true, y_pred),
            "r2": _r_squared(y_true.ravel(), y_pred.ravel()),
            "per_component": comp_detail,
            "per_sample_rmse_mean": float(np.mean(_per_sample_rmse(y_true, y_pred))),
            "output_type": "field",
        }
    else:
        # No component structure — treat like a big curve
        per_sample = _per_sample_rmse(y_true, y_pred)
        return {
            "nrmse": _nrmse(y_true, y_pred),
            "rmse": _rmse(y_true, y_pred),
            "r2": _r_squared(y_true.ravel(), y_pred.ravel()),
            "per_sample_rmse_mean": float(np.mean(per_sample)),
            "per_sample_rmse_max": float(np.max(per_sample)),
            "output_type": "field",
        }


def eval_spatiotemporal(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Evaluate a spatiotemporal output. y_true, y_pred:
    (n_samples, n_timesteps, *spatial_shape) or
    (n_samples, n_timesteps, *spatial_shape, n_components).
    Flatten space and time, then compute per-sample and per-timestep metrics."""
    n = y_true.shape[0]
    n_t = y_true.shape[1]

    # Per-timestep NRMSE (averaged over samples and space)
    timestep_nrmse = []
    for t in range(n_t):
        timestep_nrmse.append(_nrmse(y_true[:, t], y_pred[:, t]))
    timestep_nrmse = np.array(timestep_nrmse)

    per_sample = _per_sample_rmse(y_true.reshape(n, -1),
                                   y_pred.reshape(n, -1))

    return {
        "nrmse": _nrmse(y_true, y_pred),
        "rmse": _rmse(y_true, y_pred),
        "r2": _r_squared(y_true.ravel(), y_pred.ravel()),
        "per_sample_rmse_mean": float(np.mean(per_sample)),
        "per_sample_rmse_max": float(np.max(per_sample)),
        "per_timestep_nrmse_mean": float(np.mean(timestep_nrmse)),
        "per_timestep_nrmse_max": float(np.max(timestep_nrmse)),
        "output_type": "spatiotemporal",
    }


# Dispatch table: output type string → evaluation function
EVAL_BY_TYPE = {
    "scalar": eval_scalar,
    "vector": eval_vector,
    "curve": eval_curve,
    "field": eval_field,
    "spatiotemporal": eval_spatiotemporal,
    "distribution": eval_scalar,  # fallback: compare summary statistics
}


# ---- Main evaluation entry point ------------------------------------------

@dataclass
class EvalResult:
    """Evaluation result for one iteration."""
    iteration: int
    n_samples: int
    metrics: dict[str, dict]      # output_name -> type-specific metrics dict
    median_nrmse: float
    max_nrmse: float
    wall_time_collect: float
    wall_time_train: float
    passed: bool
    notes: str = ""

    def to_json(self, path: str):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    def summary(self) -> str:
        lines = [
            f"=== Iteration {self.iteration} | n={self.n_samples} ===",
            f"  median NRMSE: {self.median_nrmse:.6f}",
            f"  max NRMSE:    {self.max_nrmse:.6f}",
            f"  passed:       {self.passed}",
            f"  collect time: {self.wall_time_collect:.1f}s",
            f"  train time:   {self.wall_time_train:.1f}s",
        ]
        for name, m in self.metrics.items():
            otype = m.get("output_type", "?")
            lines.append(
                f"  {name} ({otype}): NRMSE={m['nrmse']:.6f} R²={m.get('r2', 0):.4f}"
            )
        if self.notes:
            lines.append(f"  notes: {self.notes}")
        return "\n".join(lines)


def evaluate(y_true: dict[str, np.ndarray],
             y_pred: dict[str, np.ndarray],
             problem: "ProblemSpec",
             iteration: int,
             n_samples: int,
             target_nrmse: float,
             wall_time_collect: float = 0.0,
             wall_time_train: float = 0.0) -> EvalResult:
    """Evaluate surrogate predictions against true values.

    Dispatches to the correct evaluation function based on each output's
    declared type in the ProblemSpec. If no type is declared, falls back
    to scalar evaluation.
    """
    # Build output spec lookup
    output_specs = {ov.name: ov for ov in problem.outputs}

    metrics = {}
    nrmses = []
    for name in y_true:
        ov = output_specs.get(name)
        otype = ov.type if ov else "scalar"
        eval_fn = EVAL_BY_TYPE.get(otype, eval_scalar)
        # Pass component_names metadata for field outputs
        if otype == "field" and ov and getattr(ov, "component_names", None):
            m = eval_fn(y_true[name], y_pred[name], component_names=ov.component_names)
        else:
            m = eval_fn(y_true[name], y_pred[name])
        metrics[name] = m
        nrmses.append(m["nrmse"])

    median_n = float(np.median(nrmses))
    max_n = float(np.max(nrmses))
    passed = max_n < target_nrmse

    return EvalResult(
        iteration=iteration,
        n_samples=n_samples,
        metrics=metrics,
        median_nrmse=median_n,
        max_nrmse=max_n,
        wall_time_collect=wall_time_collect,
        wall_time_train=wall_time_train,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

@dataclass
class RunLog:
    """Accumulates evaluation results across iterations."""
    problem_name: str
    target_nrmse: float
    results: list[EvalResult] = field(default_factory=list)

    def append(self, result: EvalResult):
        self.results.append(result)
        print(result.summary())

    def save(self, path: str):
        d = {
            "problem_name": self.problem_name,
            "target_nrmse": self.target_nrmse,
            "iterations": [asdict(r) for r in self.results],
            "final_passed": self.results[-1].passed if self.results else False,
        }
        Path(path).write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    print("prepare.py is infrastructure — import it, don't run it directly.")
    print("See SKILL.md for usage.")
