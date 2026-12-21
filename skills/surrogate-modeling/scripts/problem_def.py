"""Problem definition template — EDIT THIS FILE.

Define the surrogate problem: inputs, outputs, bounds, and data source.
Choose ONE of the two modes below (simulator or pre-existing dataset).

Usage:
    python run.py --problem problem_def verify
    python run.py --problem problem_def grow
"""

import numpy as np

from prepare import ProblemSpec, InputVar, OutputVar


# ---------------------------------------------------------------------------
# Shared input/output definitions (used by both modes)
# ---------------------------------------------------------------------------

inputs = [
    InputVar(name="x1", type="scalar_continuous", lower=0.0, upper=1.0),
    # InputVar(name="x2", type="scalar_continuous", lower=0.0, upper=10.0),

    # --- Field input (initial condition, coefficient field, image, first frames) ---
    # Replaces the scalar inputs above; needs MODE 3 below.
    # InputVar(name="u0", type="field", shape=(10, 1024)),
]

outputs = [
    # --- Scalar output ---
    OutputVar(name="y", type="scalar"),

    # --- Curve output (uncomment and edit) ---
    # OutputVar(name="flux", type="curve", shape=(100,),
    #           grid=np.linspace(0, 24, 100)),

    # --- Field output (uncomment and edit) ---
    # OutputVar(name="velocity", type="field", shape=(64, 64, 3)),
]


# === MODE 1: With simulator (active by default) ===
# The surrogate skill will call `simulate` to generate new data points.
from simulator_wrapper import simulate

problem = ProblemSpec(
    name="my_problem",
    description="Replace with a description of your problem.",
    inputs=inputs,
    outputs=outputs,
    simulator=simulate,
)

# === MODE 2: Pre-existing dataset (uncomment this block, comment out Mode 1) ===
# Use this when data already exists (e.g., from cluster runs or PCA output).
#
# problem = ProblemSpec(
#     name="my_problem",
#     description="Replace with a description of your problem.",
#     inputs=inputs,
#     outputs=outputs,
#     simulator=None,
#     dataset_path="path/to/existing/data",
# )

# === MODE 3: Field inputs (uncomment ONE block, comment out Mode 1) ===
# A field cannot be sampled from bounds; say how a sample is made.
#
# (a) the solver draws its own input from a seed, or inputs come from a fixed pool:
# from simulator_wrapper import generate
# problem = ProblemSpec(name="my_problem", inputs=inputs, outputs=outputs,
#                       generator=generate)
#
# (b) the case has an input distribution and an X -> Y solver:
# from simulator_wrapper import sample_inputs, simulate
# problem = ProblemSpec(name="my_problem", inputs=inputs, outputs=outputs,
#                       input_sampler=sample_inputs, simulator=simulate)
#
# Optional for any mode: max_simulations=150 makes the collector stop at that
# many samples in total (use it when the case limits solver calls).
