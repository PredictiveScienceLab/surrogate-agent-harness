"""Simulator wrapper — THE AGENT REPLACES THE FUNCTION BODY BELOW.

Before writing: read the simulator code AND any reference_output/ files.

Test with: python run.py --problem problem_def verify

Which function to write depends on how the case makes a sample:

  scalar inputs (parameters with bounds)      -> simulate(X)
  the solver draws its own input from a seed,
  or inputs come from a fixed pool            -> generate(n, seed)
  the case gives an input distribution and an
  X -> Y solver                               -> sample_inputs(n, seed) and simulate(X)

Then pass them to ProblemSpec in problem_def.py (simulator=, generator=,
input_sampler=). None of these functions may be used by the final model.
"""

import numpy as np


def simulate(X):
    """Wrap the simulator. X: (n, d) array, or (n, *input_shape) for field inputs.
    Returns dict of output arrays, each (n, *shape)."""
    raise NotImplementedError("Implement simulate")


# --- Field inputs, seeded solver (e.g. solver.simulate(seed=..., n_samples=...)) ---
# def generate(n, seed):
#     """Return (X, Y): X (n, *input_shape), Y dict of (n, *shape) arrays.
#     Different seeds must give different samples. Split the solver's return
#     into the part the model is given and the part it must predict."""
#     out = solver.simulate(seed=seed, n_samples=n)
#     u = out["u"]                       # (n, T, nx)
#     return u[:, :10], {"u_future": u[:, 10:]}
#
# --- Field inputs from a fixed pool addressed by index ---
# Each split gets its own region of one fixed shuffle of the pool, so no input is ever in two
# splits. (Drawing indices independently per call would repeat inputs across train / val / test.)
# PERM = np.random.default_rng(0).permutation(POOL_SIZE)
# REGION = {"train": (0, int(0.7 * POOL_SIZE)), "val": (int(0.7 * POOL_SIZE), int(0.85 * POOL_SIZE)),
#           "test": (int(0.85 * POOL_SIZE), POOL_SIZE)}
# def generate(n, seed, role="train", skip=0):
#     lo, hi = REGION[role]
#     if lo + skip + n > hi:
#         raise ValueError(f"the {role} region of the pool is used up ({hi - lo} inputs)")
#     idx = PERM[lo + skip: lo + skip + n]
#     return POOL_X[idx], {"y": solver.simulate(indices=idx)["y"]}
#
# --- Field inputs with an input distribution ---
# def sample_inputs(n, seed):
#     """Return X of shape (n, *input_shape)."""
#     return case_input_distribution.sample_inputs(n, seed)
