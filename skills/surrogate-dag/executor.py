"""DAG integrity + a trivial topological pass — NO skill-running engine.

This is the minimal "executor" the RFC calls for: it does not run skills (the agent
still drives each skill). It provides exactly three things:

  * validate_structure(dag) — DAG-DEFINITION integrity: edges reference real
    nodes/outputs, edge/node kinds are known, no cycle. (Catches a malformed plan.)
  * validate_edges(dag)     — DATA-CONTRACT integrity: for each edge whose source
    artifact exists on disk, run the typed validator (edges.validate_edge) and
    ledger the result. (Catches a malformed handoff.)
  * ready_nodes(dag)        — which pending nodes have all upstream deps `done`, so
    the agent knows what is runnable next.

Both validation layers return shared-schema findings; `validate_edges` also appends
events to the DAG ledger, so a build's progress + integrity is replayable.
"""

from __future__ import annotations

from pathlib import Path

from schema import NODE_KINDS  # type: ignore
import edges as _edges  # type: ignore

make_finding = _edges.make_finding
validate_edge = _edges.validate_edge
EDGE_TYPES = _edges.EDGE_TYPES


def _struct_finding(rule_id, message, fix):
    return make_finding(rule_id, "critical", message, fix, confidence=0.95,
                        hard_gate=True, next_action="fix the DAG definition")


def validate_structure(dag):
    """Check the DAG DEFINITION is well-formed (no disk access). Findings list."""
    out = []
    ids = {n.id for n in dag.nodes}
    if len(ids) != len(dag.nodes):
        out.append(_struct_finding("dag_duplicate_node_id",
                                   "two nodes share an id.", "Node ids must be unique."))
    for n in dag.nodes:
        if n.kind not in NODE_KINDS:
            out.append(_struct_finding("dag_unknown_node_kind",
                                       f"node {n.id!r} has unknown kind {n.kind!r}.",
                                       f"kind must be one of {NODE_KINDS}."))
    for e in dag.edges:
        if e.type not in EDGE_TYPES:
            out.append(_struct_finding("dag_unknown_edge_type",
                                       f"edge {e.src_node}->{e.dst_node} has unknown type {e.type!r}.",
                                       f"type must be one of {sorted(EDGE_TYPES)}."))
        src = dag.node(e.src_node)
        dst = dag.node(e.dst_node)
        if src is None:
            out.append(_struct_finding("dag_edge_bad_src",
                                       f"edge references missing source node {e.src_node!r}.",
                                       "Every edge src_node must exist."))
        elif src.output(e.src_output) is None:
            out.append(_struct_finding("dag_edge_bad_output",
                                       f"node {e.src_node!r} has no output {e.src_output!r}.",
                                       "Edge src_output must name a real Artifact on the source node."))
        elif src.output(e.src_output).type != e.type:
            a = src.output(e.src_output)
            out.append(_struct_finding("dag_edge_type_mismatch",
                                       f"edge type {e.type!r} != source artifact type {a.type!r} "
                                       f"({e.src_node}.{e.src_output}).",
                                       "An edge's type must match the artifact it carries."))
        if dst is None:
            out.append(_struct_finding("dag_edge_bad_dst",
                                       f"edge references missing dest node {e.dst_node!r}.",
                                       "Every edge dst_node must exist."))
    try:
        dag.topological_order()
    except ValueError:
        out.append(_struct_finding("dag_cycle", "the DAG has a cycle.",
                                   "A plan must be acyclic."))
    return out


def resolve_artifact(dag, node_id, output_name):
    """Absolute path of a node's output artifact (base_dir / artifact.path)."""
    n = dag.node(node_id)
    if n is None:
        return None
    a = n.output(output_name)
    if a is None:
        return None
    return (Path(dag.base_dir) / a.path).resolve()


def validate_edges(dag, scope="produced"):
    """Validate edges and ledger the results.

    scope="produced" (default): only validate an edge once its PRODUCER node is
    `done` — the build is in progress, and a not-yet-run producer's edge is `pending`.
    We gate on producer status, NOT on path existence: a destination directory
    (e.g. workspace/) can pre-exist empty, so "the path exists" does not mean "the
    artifact was produced". scope="all": validate every edge (final audit; a missing
    artifact is itself a fault).

    Returns {ok, n_edges, n_checked, findings, edge_results}.
    """
    findings = []
    edge_results = []
    n_checked = 0
    # walk in topological order so a producer's edges are seen before consumers'
    order = {nid: i for i, nid in enumerate(_safe_topo(dag))}
    for e in sorted(dag.edges, key=lambda e: order.get(e.src_node, 0)):
        src = dag.node(e.src_node)
        produced = src is not None and src.status == "done"
        if scope == "produced" and not produced:
            edge_results.append({"edge": f"{e.src_node}.{e.src_output}->{e.dst_node}.{e.dst_slot}",
                                 "type": e.type, "status": "pending", "findings": 0})
            continue
        path = resolve_artifact(dag, e.src_node, e.src_output)
        n_checked += 1
        try:
            fs = validate_edge(e.type, path if path is not None else Path("/nonexistent"),
                               params=dag.node(e.dst_node).params.get("expect")
                               if dag.node(e.dst_node) else None)
        except KeyError as ke:
            fs = [_struct_finding("dag_unknown_edge_type", str(ke), "Use a known edge type.")]
        for f in fs:
            f = dict(f)
            f["edge"] = f"{e.src_node}.{e.src_output}->{e.dst_node}.{e.dst_slot}"
            findings.append(f)
        ok = not any(f.get("hard_gate") for f in fs)
        edge_results.append({"edge": f"{e.src_node}.{e.src_output}->{e.dst_node}.{e.dst_slot}",
                             "type": e.type, "status": "valid" if ok else "invalid",
                             "findings": len(fs)})
        dag.log("edge_validated", edge=f"{e.src_node}->{e.dst_node}", type=e.type,
                ok=ok, findings=len(fs))
    return {
        "ok": not any(f.get("hard_gate") for f in findings),
        "n_edges": len(dag.edges),
        "n_checked": n_checked,
        "findings": findings,
        "edge_results": edge_results,
    }


def _safe_topo(dag):
    try:
        return dag.topological_order()
    except ValueError:
        return [n.id for n in dag.nodes]


def ready_nodes(dag):
    """Pending nodes whose every upstream producer node is `done`."""
    ready = []
    for n in dag.nodes:
        if n.status != "pending":
            continue
        deps = dag.incoming(n.id)
        if all(dag.node(e.src_node) is not None and dag.node(e.src_node).status == "done"
               for e in deps):
            ready.append(n.id)
    return ready
