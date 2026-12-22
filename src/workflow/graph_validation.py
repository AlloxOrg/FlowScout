"""Workflow graph format validation and repair.

Provides minimal DAG well-formedness checks (single start/end, acyclic, full
reachability) and repairs to make a graph executable. Migrated out of the
deleted diversity_init.py so callers don't depend on that legacy module.
"""
from __future__ import annotations

from typing import List

import networkx as nx

from src.workflow.wf_graph import WFGraph


def validate_workflow_format(wf: WFGraph) -> List[str]:
    """Return all format issues; empty list means valid.

    Rules:
      1. exactly one START node
      2. exactly one END node
      3. valid DAG (acyclic) unless has_feedback_semantics is set
      4. START has no in-edges, END has no out-edges
      5. START has out-edges, END has in-edges
      6. END reachable from START
      7. every non-START node reachable from START
      8. every non-END node can reach END
    """
    issues: List[str] = []
    nodes = wf.nodes

    start_nodes = [n for n in nodes.values() if n.node_role == "start"]
    end_nodes = [n for n in nodes.values() if n.node_role == "end"]

    if len(start_nodes) == 0:
        issues.append("missing START node")
    elif len(start_nodes) > 1:
        issues.append(f"multiple START nodes exist: {[n.id for n in start_nodes]}")

    if len(end_nodes) == 0:
        issues.append("missing END node")
    elif len(end_nodes) > 1:
        issues.append(f"multiple END nodes exist: {[n.id for n in end_nodes]}")

    allow_cycle = bool(wf.metadata.get("has_feedback_semantics"))
    if not allow_cycle and not nx.is_directed_acyclic_graph(wf._g):
        issues.append("the workflow contains a cycle and is not a valid DAG")

    if issues:
        return issues

    start_id = start_nodes[0].id
    end_id = end_nodes[0].id
    out_nodes = {e.source for e in wf.edges}
    in_nodes = {e.target for e in wf.edges}

    if [e for e in wf.edges if e.target == start_id]:
        issues.append(f"START node '{start_id}' should not have in-edges")
    if [e for e in wf.edges if e.source == end_id]:
        issues.append(f"END node '{end_id}' should not have out-edges")
    if start_id not in out_nodes:
        issues.append(f"START node '{start_id}' has no out-edges")
    if end_id not in in_nodes:
        issues.append(f"END node '{end_id}' has no in-edges")

    if not nx.has_path(wf._g, start_id, end_id):
        issues.append(f"END '{end_id}' is unreachable from START '{start_id}'")
        return issues

    reachable_from_start = set(nx.descendants(wf._g, start_id))
    reverse_graph = wf._g.reverse()
    reachable_to_end = set(nx.descendants(reverse_graph, end_id))

    all_ids = set(nodes.keys())
    orphan_sources = all_ids - reachable_from_start - {start_id}
    dead_ends = all_ids - reachable_to_end - {end_id}

    for nid in sorted(orphan_sources):
        issues.append(f"node '{nid}' is unreachable from START (orphan source)")
    for nid in sorted(dead_ends):
        issues.append(f"node '{nid}' cannot reach END (dead-end node)")

    return issues


def repair_workflow_format(wf: WFGraph) -> WFGraph:
    """Best-effort repair of a graph that fails validate_workflow_format.

    Ensures exactly one START/END, no cross-edges to forbidden roles, START -> END
    fully connected, and no orphan / dead-end intermediates. If still invalid,
    returns the graph as-is — callers should re-check via validate_workflow_format.
    """
    def _find_kind(w: WFGraph, role: str):
        hits = [n for n in w.nodes.values() if n.node_role == role]
        return hits[0] if hits else None

    if not _find_kind(wf, "start"):
        wf.add_node("start", "boundary", "start")
    if not _find_kind(wf, "end"):
        wf.add_node("finish", "boundary", "end")

    start_id = _find_kind(wf, "start").id
    end_id = _find_kind(wf, "end").id

    for e in list(wf.edges):
        if e.target == start_id:
            wf.remove_edge(e.source, e.target)
        if e.source == end_id:
            wf.remove_edge(e.source, e.target)

    if start_id not in {e.source for e in wf.edges}:
        try:
            topo = [n for n in nx.topological_sort(wf._g) if n not in (start_id, end_id)]
        except nx.NetworkXUnfeasible:
            topo = [nid for nid in wf.nodes if nid not in (start_id, end_id)]
        if topo:
            wf.add_edge(start_id, topo[0])

    if end_id not in {e.target for e in wf.edges}:
        has_out = {e.source for e in wf.edges}
        for nid in wf.nodes:
            if nid not in has_out and nid != end_id:
                wf.add_edge(nid, end_id)

    for _ in range(len(wf.nodes)):
        if not wf._g.has_node(start_id):
            break
        reachable = set(nx.descendants(wf._g, start_id)) | {start_id}
        orphans = [nid for nid in wf.nodes if nid not in reachable]
        if not orphans:
            break
        try:
            topo_all = list(nx.topological_sort(wf._g))
        except nx.NetworkXUnfeasible:
            topo_all = list(wf.nodes.keys())
        for orphan in orphans:
            idx = topo_all.index(orphan) if orphan in topo_all else len(topo_all)
            predecessors_in_topo = [
                nid for nid in topo_all[:idx]
                if nid in reachable and nid != end_id
            ]
            if predecessors_in_topo:
                wf.add_edge(predecessors_in_topo[-1], orphan)
            else:
                wf.add_edge(start_id, orphan)

    for _ in range(len(wf.nodes)):
        if not wf._g.has_node(end_id):
            break
        rev = wf._g.reverse()
        can_reach_end = set(nx.descendants(rev, end_id)) | {end_id}
        dead_ends_list = [nid for nid in wf.nodes if nid not in can_reach_end]
        if not dead_ends_list:
            break
        try:
            topo_all = list(nx.topological_sort(wf._g))
        except nx.NetworkXUnfeasible:
            topo_all = list(wf.nodes.keys())
        for dead in dead_ends_list:
            idx = topo_all.index(dead) if dead in topo_all else 0
            successors_in_topo = [
                nid for nid in topo_all[idx + 1:]
                if nid in can_reach_end and nid != start_id
            ]
            if successors_in_topo:
                wf.add_edge(dead, successors_in_topo[0])
            else:
                wf.add_edge(dead, end_id)

    return wf
