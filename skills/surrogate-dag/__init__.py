"""DAG-based orchestration for the surrogate-modeling skill family.

A plan is a DAG of skill-invocation nodes connected by TYPED edges (validated data
contracts). This package is representation + integrity only — no skill-running engine
(the agent drives each skill) and re-planning is doctor-driven and non-deterministic
(the agent designs the next DAG from the diagnosis). See README.md and the RFC at
notes/090-dag-orchestration.md.
"""
import sys as _sys
from pathlib import Path as _Path

# Make the bare module imports below work whether this is imported as a package or
# the directory is vendored onto sys.path (mirrors skills/surrogate-shared/diagnostics).
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

from schema import (  # noqa: E402,F401
    DAG, Node, Edge, Artifact,
    NODE_KINDS, NODE_STATUSES, SCHEMA_VERSION,
)
from edges import validate_edge, EDGE_TYPES  # noqa: E402,F401
from executor import (  # noqa: E402,F401
    validate_structure, validate_edges, ready_nodes, resolve_artifact,
)
from build import from_preflight  # noqa: E402,F401
from veto import lower_bound_vetoes, dr_reconstruction_veto, recon_floor  # noqa: E402,F401
from spend import (  # noqa: E402,F401
    spend_from_dag, accumulate_chain, remaining_budget, replan_against_remaining,
    load_ledger, record_attempt, save_ledger,
)
