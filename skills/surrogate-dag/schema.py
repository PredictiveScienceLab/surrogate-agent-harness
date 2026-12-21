"""DAG schema — the representation of a surrogate-build plan.

A plan is a DAG of skill-invocation NODES connected by TYPED EDGES (validated data
contracts). This module is the data structure ONLY — no skill-running engine, no
edge validation logic (that lives in `edges.py`), no traversal (that lives in
`executor.py`). It defines:

  * Artifact   — a named, typed output a node produces (a path on disk).
  * Node       — one skill invocation: kind, params, the artifacts it produces,
                 and its run status / metrics / doctor report.
  * Edge       — a typed dependency: producer.output -> consumer.input_slot.
  * DAG        — nodes + edges + a traversal event log (the ledger).

Doctrine (RFC 2026-06-26): keep the executor near-linear; the DAG earns its keep
first as representation + ledger + the substrate the doctor-driven re-plan edits.
Re-planning produces a NEW DAG with `parent_dag` + `replan_reason` set.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

SCHEMA_VERSION = "1"

# Node kinds known to v1. `preflight` (the budget planner) is a node so the plan is
# self-contained in the graph; `combine` (multi-field fan-in) is first-class from the
# start so multi-field cases are real DAG structure, not a retrofit.
NODE_KINDS = ("preflight", "collect", "reduce", "encode", "regress", "operator", "combine", "evaluate")

# Node lifecycle. `advisory` = ran and produced output, but a doctor flagged a
# (soft) concern; the agent decides whether to continue or re-plan. `failed` =
# a correctness hard gate or a broken edge contract — cannot proceed as-is.
NODE_STATUSES = ("pending", "running", "done", "advisory", "failed", "skipped")


@dataclass
class Artifact:
    """A named, typed output of a node — a path on disk plus its edge type."""
    name: str
    type: str          # an EdgeType name (see edges.EDGE_TYPES)
    path: str          # relative to the DAG's base_dir, resolved at validation time

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(name=d["name"], type=d["type"], path=d["path"])


@dataclass
class Node:
    """One skill invocation in the plan."""
    id: str
    kind: str                                   # one of NODE_KINDS
    skill: str = ""                             # e.g. "regression", "dimensionality-reduction"
    params: dict = field(default_factory=dict)
    outputs: list = field(default_factory=list)  # list[Artifact]
    status: str = "pending"
    metrics: dict = field(default_factory=dict)
    doctor: dict = field(default_factory=dict)

    def output(self, name):
        for a in self.outputs:
            if a.name == name:
                return a
        return None

    def to_dict(self):
        d = asdict(self)
        d["outputs"] = [a.to_dict() if isinstance(a, Artifact) else a for a in self.outputs]
        return d

    @classmethod
    def from_dict(cls, d):
        outs = [Artifact.from_dict(a) for a in d.get("outputs", [])]
        return cls(id=d["id"], kind=d["kind"], skill=d.get("skill", ""),
                   params=d.get("params", {}), outputs=outs,
                   status=d.get("status", "pending"), metrics=d.get("metrics", {}),
                   doctor=d.get("doctor", {}))


@dataclass
class Edge:
    """A typed data contract: producer.output -> consumer.input_slot."""
    src_node: str
    src_output: str
    dst_node: str
    dst_slot: str
    type: str                                   # an EdgeType name

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(src_node=d["src_node"], src_output=d["src_output"],
                   dst_node=d["dst_node"], dst_slot=d["dst_slot"], type=d["type"])


@dataclass
class DAG:
    """A plan: nodes + typed edges + a traversal event log (the ledger)."""
    id: str
    strategy: str = ""                          # human label, e.g. "pca_gp_field"
    parent_dag: str | None = None               # set when this DAG is a re-plan
    replan_reason: str | None = None            # the doctor diagnosis that triggered it
    base_dir: str = "."                         # artifact paths resolve against this
    nodes: list = field(default_factory=list)   # list[Node]
    edges: list = field(default_factory=list)   # list[Edge]
    events: list = field(default_factory=list)  # append-only traversal log

    # --- lookups -----------------------------------------------------------
    def node(self, node_id):
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def incoming(self, node_id):
        return [e for e in self.edges if e.dst_node == node_id]

    def outgoing(self, node_id):
        return [e for e in self.edges if e.src_node == node_id]

    # --- ledger ------------------------------------------------------------
    def log(self, event, **detail):
        """Append a traversal event (no timestamp — caller stamps if needed,
        keeping this deterministic/replayable)."""
        self.events.append(dict(event=event, **detail))

    def set_status(self, node_id, status):
        n = self.node(node_id)
        if n is None:
            raise KeyError(f"no node {node_id!r}")
        if status not in NODE_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        n.status = status
        self.log("status", node=node_id, status=status)
        return n

    # --- topology ----------------------------------------------------------
    def topological_order(self):
        """Return node ids in dependency order. Raises ValueError on a cycle."""
        indeg = {n.id: 0 for n in self.nodes}
        adj = {n.id: [] for n in self.nodes}
        for e in self.edges:
            if e.src_node in adj and e.dst_node in indeg:
                adj[e.src_node].append(e.dst_node)
                indeg[e.dst_node] += 1
        # deterministic: process ready nodes in their declared order
        order = []
        ready = [n.id for n in self.nodes if indeg[n.id] == 0]
        ready_set = list(ready)
        while ready_set:
            nid = ready_set.pop(0)
            order.append(nid)
            for m in adj[nid]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready_set.append(m)
        if len(order) != len(self.nodes):
            raise ValueError("DAG has a cycle (topological sort incomplete)")
        return order

    # --- serialization -----------------------------------------------------
    def to_dict(self):
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "strategy": self.strategy,
            "parent_dag": self.parent_dag,
            "replan_reason": self.replan_reason,
            "base_dir": self.base_dir,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "events": list(self.events),
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            id=d["id"], strategy=d.get("strategy", ""),
            parent_dag=d.get("parent_dag"), replan_reason=d.get("replan_reason"),
            base_dir=d.get("base_dir", "."),
            nodes=[Node.from_dict(n) for n in d.get("nodes", [])],
            edges=[Edge.from_dict(e) for e in d.get("edges", [])],
            events=list(d.get("events", [])),
        )
