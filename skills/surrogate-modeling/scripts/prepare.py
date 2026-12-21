"""Surrogate infrastructure — API surface.

DO NOT READ _internals.py unless something breaks.

  ProblemSpec   — describe the problem (inputs, outputs, simulator)
  InputVar      — one input variable (name, type, bounds)
  OutputVar     — one output variable (name, type, shape)
  Dataset       — collected data (X, Y dict)
"""

from _internals import (
    ProblemSpec,
    InputVar,
    OutputVar,
    Dataset,
    SimulationLedger,
    collect_data,
    collect_batch,
    batch_seed,
    SAMPLERS,
)
