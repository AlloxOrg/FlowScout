# -*- coding: utf-8 -*-
"""Region-level workflow mutation operators.

Each operator targets editable regions from WFGraph.decompose_regions()
(SerialSegmentRegion / SingleNodeRegion); cross-region ops never cross
control-block boundaries.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.nodes.base_node import ConditionalBlock, ParallelBlock, RetryBlock, WFNode
from src.nodes.definitions.dataset_config import get_active_dataset_config
from src.workflow.wf_graph import (
    WFGraph,
    SerialSegmentRegion,
    SingleNodeRegion,
)

try:
    from src.nodes.definitions.tool_specs import TOOL_SPECS as _TOOL_SPECS
except ImportError:
    _TOOL_SPECS: Dict[str, Any] = {}

def _get_branch_at_nodes() -> List[str]:
    return get_active_dataset_config().branch_at_nodes

def _get_retryable_nodes() -> List[str]:
    return get_active_dataset_config().retryable_nodes

def _get_addable_chain_nodes() -> List[str]:
    """Abstract-only candidate pool. Concrete tbapi_* nodes are excluded so
    mutations cannot bind workflows to specific APIs (spec §3)."""
    from src.nodes.definitions import get_addable_chain_nodes as _dyn
    return _dyn()

LLM_NODES: List[str] = ["llm"]

PROMPT_REFINABLE_NODES: List[str] = ["llm"]


def _get_prompt_refinable_nodes(graph: WFGraph) -> List[str]:
    """Node IDs allowing prompt refinement: llm nodes plus structure-protected
    nodes (splitter/synthesizer/...) whose structure is locked but prompt tunable.
    """
    _cfg = get_active_dataset_config()
    base = list(PROMPT_REFINABLE_NODES)
    for n in _cfg.structural_protected_ids:
        if n and n not in base:
            base.append(n)
    return base

EXPAND_CATEGORIES: List[str] = [
    "add_node", "add_tool_node", "remove_node", "rewire_edge",
    "split_node", "parallelize",
    "add_parallel_branch", "remove_parallel_branch",
    "insert_router", "add_conditional", "gate_tool",
    "add_retry", "add_loop", "add_iterative_repair",
    "collapse", "modify_prompt", "modify_condition",
]

# Planner-type entry roles: a node carrying one of these decomposes/routes the raw
# query and must remain the workflow's true entry — nothing may be spliced before it.
_PLANNER_ENTRY_ROLES: frozenset = frozenset({"task_splitter", "router", "multi_router"})


# Persisted legacy graphs may carry a router case_default route; modify_condition
# preserves it. New mutations don't create routers with default cases.
_ROUTER_DEFAULT_ROUTE = "case_default"


def _tool_desc(node_id: str) -> str:
    """Capability description of a tool node (api_description, else tool_description)."""
    spec = _TOOL_SPECS.get(node_id) or {}
    api_spec = (spec.get("tool_params") or {}).get("api_spec") or {}
    return str(
        api_spec.get("api_description")
        or spec.get("tool_description")
        or spec.get("description")
        or ""
    ).strip()


def _action_key_for_mutation(mutation: Tuple[Any, ...]) -> str:
    return "mutate_" + "_".join(str(x) for x in mutation)


def _copy_edge(graph: WFGraph, src: str, tgt: str) -> dict:
    """Return the kind/route of the src→tgt edge (default normal/empty)."""
    for e in graph.edges:
        if e.source == src and e.target == tgt:
            return {"kind": e.kind, "route": e.route}
    return {}


def _replace_node_config(g: WFGraph, node_id: str, **updates: Any) -> None:
    """Update node config via copy, to avoid mutating the shared WFNode object."""
    old = g._g.nodes[node_id]["wfnode"]
    g._g.nodes[node_id]["wfnode"] = WFNode(
        id=old.id, name=old.name,
        executor_kind=old.executor_kind,
        node_role=old.node_role,
        config={**old.config, **updates},
        meta=dict(old.meta),
        executor_type=old.executor_type,
    )


def _unique_node_id(base_id: str, existing_ids: set) -> str:
    """Unique node ID: append _2, _3… if base_id already exists."""
    if base_id not in existing_ids:
        return base_id
    i = 2
    while f"{base_id}_{i}" in existing_ids:
        i += 1
    return f"{base_id}_{i}"


def _free_nodes_from_regions(graph: WFGraph) -> List[str]:
    """Free mutable nodes (Serial + Single) from decompose_regions(), topo-ordered."""
    result = []
    for region in graph.decompose_regions():
        if isinstance(region, SerialSegmentRegion):
            result.extend(region.nodes)
        elif isinstance(region, SingleNodeRegion):
            result.append(region.node_id)
    return result


def insert_after_chain(chain: List[str], nid: str, after: Any) -> List[str]:
    """Insert nid into chain after `after` node (or append if after is None/not found).

    Available for explicit workflow construction and node insertion.
    """
    if after is None or after not in chain:
        return chain + [nid]
    idx = chain.index(after)
    return chain[:idx + 1] + [nid] + chain[idx + 1:]


def _all_splice_edges(graph: WFGraph) -> List[Tuple[str, str]]:
    """Edges where a node can be safely spliced in the middle.

    Union of (1) free-region edges (around Serial/Single editable regions) and
    (2) serial-backbone edges around structure-protected / parallel-block nodes —
    insert-only, never touching endpoints' config/role. (2) gives structural
    operators an anchor on the common plan→parallel-tools→synth→answer skeleton
    where free regions are empty.

    Backbone edges exclude: non-normal control wiring, edges interior to a control
    block, the terminal end-boundary's incoming edge, and the start→planner edge.
    """
    edges: List[Tuple[str, str]] = []
    seen: set = set()

    def _add(src: str, tgt: str) -> None:
        if (src, tgt) in seen:
            return
        s_node = graph.nodes.get(src)
        t_node = graph.nodes.get(tgt)
        # Exit guard: never splice between the final node and the `end` boundary.
        if t_node is not None and getattr(t_node, "node_role", "") == "end":
            return
        # Entry guard: forbid splicing only onto a start→planner edge (nothing may
        # precede a planner). A bare-tool entry stays spliceable so add_node can
        # prepend a planner there.
        if (s_node is not None and getattr(s_node, "node_role", "") == "start"
                and t_node is not None
                and getattr(t_node, "node_role", "") in _PLANNER_ENTRY_ROLES):
            return
        seen.add((src, tgt))
        edges.append((src, tgt))

    # (1) free editable regions
    for region in graph.decompose_regions():
        if isinstance(region, SerialSegmentRegion):
            seg = region.nodes
            for pred in graph.predecessors(seg[0]):
                _add(pred, seg[0])
            for i in range(len(seg) - 1):
                _add(seg[i], seg[i + 1])
            for succ in graph.successors(seg[-1]):
                _add(seg[-1], succ)
        elif isinstance(region, SingleNodeRegion):
            nid = region.node_id
            for pred in graph.predecessors(nid):
                _add(pred, nid)
            for succ in graph.successors(nid):
                _add(nid, succ)

    # (2) serial backbone around protected / parallel-block nodes
    block_member_sets = [set(cb.members) for cb in graph.control_blocks.values()]
    for e in graph.edges:
        if e.kind not in ("normal", ""):
            continue
        # boundary edges are filtered centrally in _add
        if any(e.source in m and e.target in m for m in block_member_sets):
            continue
        _add(e.source, e.target)

    return edges


# --- Basic topology changes (SerialSegmentRegion / SingleNodeRegion) ---
def get_add_node_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_node: insert a new node at valid splice positions in each editable region.
    Does not enter control-block interiors.
    """
    from src.workflow.topology_templates import _get_node_spec, _node_type_info
    existing_ids = set(graph.nodes.keys())
    candidates: List[Tuple[str, WFGraph]] = []

    splice_edges = _all_splice_edges(graph)

    for base_node_id in _get_addable_chain_nodes():
        new_node_id = _unique_node_id(base_node_id, existing_ids)
        ek, nr = _node_type_info(base_node_id)   # spec read from the original base_id
        spec = _get_node_spec(base_node_id)
        for src, tgt in splice_edges:
            g2 = graph.copy()
            ea = _copy_edge(graph, src, tgt)
            g2.remove_edge(src, tgt)
            g2.add_node(new_node_id, ek, nr, name=new_node_id, config=spec if spec else None)
            g2.add_edge(src, new_node_id, **ea)
            g2.add_edge(new_node_id, tgt)
            ak = _action_key_for_mutation(("add_node", new_node_id, src))
            candidates.append((ak, g2))

    return candidates


def get_remove_node_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """remove_node: drop a node from a serial segment, bypassing pred→succ directly.

    Targets SerialSegmentRegion (length >= 2). SingleNodeRegion and control-block
    members are skipped (connectivity / structural nodes need dedicated logic).
    """
    candidates: List[Tuple[str, WFGraph]] = []

    for region in graph.decompose_regions():
        if not isinstance(region, SerialSegmentRegion):
            continue
        seg = region.nodes
        if len(seg) < 2:
            continue

        for node_id in seg:
            preds = graph.predecessors(node_id)
            succs = graph.successors(node_id)
            if not preds or not succs:
                continue
            g2 = graph.copy()
            g2.remove_node(node_id)
            for p in preds:
                for s in succs:
                    if g2.get_node(p) and g2.get_node(s):
                        g2.add_edge(p, s)
            ak = _action_key_for_mutation(("remove_node", node_id))
            candidates.append((ak, g2))

    return candidates


def get_rewire_edge_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """rewire_edge: swap two adjacent nodes within a serial segment (length >= 2).
    Never swaps across segments or control-block boundaries.
    """
    candidates: List[Tuple[str, WFGraph]] = []

    for region in graph.decompose_regions():
        if not isinstance(region, SerialSegmentRegion):
            continue
        seg = region.nodes
        if len(seg) < 2:
            continue

        for i in range(len(seg) - 1):
            a, b = seg[i], seg[i + 1]
            a_preds = [p for p in graph.predecessors(a) if p != b]
            b_succs = [s for s in graph.successors(b) if s != a]
            if not a_preds or not b_succs:
                continue

            g2 = graph.copy()
            ab_ea = _copy_edge(graph, a, b)

            for p in a_preds:
                pa_ea = _copy_edge(graph, p, a)
                g2.remove_edge(p, a)
                g2.add_edge(p, b, **pa_ea)

            g2.remove_edge(a, b)
            g2.add_edge(b, a, **ab_ea)

            for s in b_succs:
                bs_ea = _copy_edge(graph, b, s)
                g2.remove_edge(b, s)
                g2.add_edge(a, s, **bs_ea)

            ak = _action_key_for_mutation(("rewire_edge", a, b))
            candidates.append((ak, g2))

    return candidates


# --- Parallelism: split_node / parallelize ---
def get_split_node_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """split_node: replace a free tool node with a split/join parallel subgraph (n copies).
    Skips nodes that already have a split_ prefix.
    """
    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []

    for node_id in _free_nodes_from_regions(graph):
        wfn = nodes.get(node_id)
        if not wfn or wfn.executor_kind != "tool":
            continue
        if f"split_{node_id}" in nodes:
            continue

        in_edges  = [(e.source, {"kind": e.kind, "route": e.route}) for e in graph.edges if e.target == node_id]
        out_edges = [(e.target, {"kind": e.kind, "route": e.route}) for e in graph.edges if e.source == node_id]
        if not in_edges or not out_edges:
            continue

        for n in (2, 3):
            g2 = graph.copy()
            split_id = f"split_{node_id}"
            join_id  = f"join_{node_id}"

            g2.remove_node(node_id)
            g2.add_node(split_id, "control", "fork", name=f"Split {wfn.name}")
            g2.add_node(join_id,  "control", "aggregator", name=f"Join {wfn.name}")

            for src, ea in in_edges:
                g2.add_edge(src, split_id, **ea)
            for tgt, ea in out_edges:
                g2.add_edge(join_id, tgt, **ea)

            copy_ids = [f"{node_id}_{k + 1}" for k in range(n)]
            for k, cid in enumerate(copy_ids):
                g2.add_node(cid, wfn.executor_kind, wfn.node_role, name=f"{wfn.name} #{k + 1}",
                            config=dict(wfn.config))
                g2.add_edge(split_id, cid, kind="parallel")
                g2.add_edge(cid, join_id)

            cb_id = f"cb_split_{node_id}"
            g2.control_blocks[cb_id] = ParallelBlock(
                id=cb_id, entry=split_id,
                members=[split_id] + copy_ids + [join_id],
                branches=copy_ids, join=join_id,
            )
            ak = _action_key_for_mutation(("split_node", node_id, n))
            candidates.append((ak, g2))

    return candidates


def get_parallelize_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """parallelize: turn a consecutive pure-tool subsegment (length >= 2) into an
    explicit parallel subgraph. Skips nodes that already have split_ copies.
    """
    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []

    for region in graph.decompose_regions():
        if not isinstance(region, SerialSegmentRegion):
            continue

        # Collect consecutive tool subsegments within the segment.
        segments: List[List[str]] = []
        current: List[str] = []
        for nid in region.nodes:
            wfn = nodes.get(nid)
            if wfn and wfn.executor_kind == "tool" and f"split_{nid}" not in nodes:
                current.append(nid)
            else:
                if len(current) >= 2:
                    segments.append(list(current))
                current = []
        if len(current) >= 2:
            segments.append(current)

        for segment in segments:
            frozen = tuple(sorted(segment))
            in_edges  = [(e.source, {"kind": e.kind, "route": e.route}) for e in graph.edges if e.target == segment[0]]
            out_edges = [(e.target, {"kind": e.kind, "route": e.route}) for e in graph.edges if e.source == segment[-1]]
            if not in_edges or not out_edges:
                continue

            g2 = graph.copy()
            split_id = "split_" + "_".join(segment)
            join_id  = "join_"  + "_".join(segment)

            # Dedup so adjacent in-segment edges are not removed twice.
            edges_to_remove: set = set()
            for nid in segment:
                for pred in graph.predecessors(nid):
                    edges_to_remove.add((pred, nid))
                for succ in graph.successors(nid):
                    edges_to_remove.add((nid, succ))
            for src, tgt in edges_to_remove:
                g2.remove_edge(src, tgt)

            g2.add_node(split_id, "control", "fork", name="Split")
            g2.add_node(join_id,  "control", "aggregator", name="Join")

            for src, ea in in_edges:
                g2.add_edge(src, split_id, **ea)
            for tgt, ea in out_edges:
                g2.add_edge(join_id, tgt, **ea)

            for nid in segment:
                g2.add_edge(split_id, nid, kind="parallel")
                g2.add_edge(nid, join_id)

            cb_id = "cb_par_" + "_".join(segment)
            g2.control_blocks[cb_id] = ParallelBlock(
                id=cb_id, entry=split_id,
                members=[split_id] + list(segment) + [join_id],
                branches=list(segment), join=join_id,
            )
            ak = _action_key_for_mutation(("parallelize",) + frozen)
            candidates.append((ak, g2))

    return candidates


# --- Parallel-block branch add/remove (operate INSIDE an existing ParallelBlock) ---
def get_add_parallel_branch_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_parallel_branch: add one abstract tool branch to an existing ParallelBlock.

    Widens tool coverage of the parallel stage without touching the (often
    structure-protected) fork/join nodes. Abstract slots only (spec §3).
    """
    from src.workflow.topology_templates import _get_node_spec, _node_type_info
    nodes = graph.nodes
    existing_ids = set(nodes.keys())
    tool_addables = [
        nid for nid in _get_addable_chain_nodes()
        if _node_type_info(nid)[0] == "tool"
    ]
    if not tool_addables:
        return []

    candidates: List[Tuple[str, WFGraph]] = []
    for cb in graph.control_blocks.values():
        if not isinstance(cb, ParallelBlock):
            continue
        fork, join = cb.entry, cb.join
        if not fork or not join or fork not in nodes or join not in nodes:
            continue
        for base in tool_addables:
            ek, nr = _node_type_info(base)
            spec = _get_node_spec(base)
            new_id = _unique_node_id(base, existing_ids)
            g2 = graph.copy()
            g2.add_node(new_id, ek, nr, name=new_id, config=spec if spec else None)
            g2.add_edge(fork, new_id, kind="parallel")
            g2.add_edge(new_id, join)
            ncb = g2.control_blocks.get(cb.id)
            if isinstance(ncb, ParallelBlock):
                ncb.branches = list(ncb.branches) + [new_id]
                ncb.members = list(ncb.members) + [new_id]
            ak = _action_key_for_mutation(("add_parallel_branch", new_id, cb.id))
            candidates.append((ak, g2))
    return candidates


def get_remove_parallel_branch_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """remove_parallel_branch: drop one branch from a ParallelBlock with >= 2 branches.
    Keeps at least one branch so the fork/join structure stays valid.
    """
    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []
    for cb in graph.control_blocks.values():
        if not isinstance(cb, ParallelBlock):
            continue
        branches = [b for b in (cb.branches or []) if b in nodes]
        if len(branches) < 2:
            continue
        for br in branches:
            g2 = graph.copy()
            g2.remove_node(br)   # also drops its fork/join edges
            ncb = g2.control_blocks.get(cb.id)
            if isinstance(ncb, ParallelBlock):
                ncb.branches = [b for b in ncb.branches if b != br]
                ncb.members = [m for m in ncb.members if m != br]
            ak = _action_key_for_mutation(("remove_parallel_branch", br, cb.id))
            candidates.append((ak, g2))
    return candidates


# --- Routing and conditions (no crossing control-block boundaries) ---
def get_insert_router_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """insert_router: insert a router after a serial-segment node, branching to
    downstream nodes by condition (segment must have >= 2 remaining successors).
    """
    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []

    for region in graph.decompose_regions():
        if not isinstance(region, SerialSegmentRegion):
            continue
        seg = region.nodes

        for i, node_id in enumerate(seg):
            router_id = f"router_{node_id}"
            if router_id in nodes:
                continue
            remaining = seg[i + 1:]
            if len(remaining) < 2:
                continue

            for branch_count in (2, min(3, len(remaining))):
                targets = remaining[:branch_count]
                frozen = tuple(sorted(targets))
                first_tgt = targets[0]
                ea = _copy_edge(graph, node_id, first_tgt)

                g2 = graph.copy()
                g2.remove_edge(node_id, first_tgt)
                initial_cases = [
                    {"route": f"case_{tgt}", "condition_desc": "", "label": tgt}
                    for tgt in targets
                ]
                g2.add_node(router_id, "control", "router", name=f"Router {node_id}",
                            config={
                                "router_targets": list(targets),
                                "cases": initial_cases,
                            })
                g2.add_edge(node_id, router_id, **ea)
                for tgt in targets:
                    g2.add_edge(router_id, tgt, kind="branch", route=f"case_{tgt}")

                ak = _action_key_for_mutation(("insert_router", node_id) + frozen)
                candidates.append((ak, g2))

    return candidates


def get_add_conditional_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_conditional: build a conditional diamond (true/false paths) after a free node.
    Does not stack conditions inside an existing conditional block.
    """
    nodes = graph.nodes
    free_ordered = _free_nodes_from_regions(graph)
    free_set = set(free_ordered)

    # Exclude structural skeleton nodes (splitter fork-entry / synthesizer join-exit):
    # inserting a conditional after either would break the parallel topology.
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    _cfg = get_active_dataset_config()
    _structural = set(_cfg.structural_protected_ids)

    branch_candidates = list(dict.fromkeys(
        [n for n in _get_branch_at_nodes() if n in free_set and n not in _structural] +
        [n for n in free_ordered if nodes.get(n) and nodes[n].executor_kind == "llm" and n not in _structural]
    ))

    candidates: List[Tuple[str, WFGraph]] = []

    for at_id in branch_candidates:
        cond_id  = f"cond_{at_id}"
        false_id = f"false_{at_id}"
        merge_id = f"merge_{at_id}"
        if cond_id in nodes:
            continue

        at_succs = list(graph.successors(at_id))
        if not at_succs:
            continue

        # Find the next free node after at_id within its SerialSegment.
        next_id: Any = None
        for region in graph.decompose_regions():
            if isinstance(region, SerialSegmentRegion) and at_id in region.nodes:
                idx = region.nodes.index(at_id)
                if idx + 1 < len(region.nodes):
                    next_id = region.nodes[idx + 1]
                break

        g2 = graph.copy()
        from src.workflow.topology_templates import _get_node_spec
        g2.add_node(cond_id,  "control", "if_else", name=cond_id)
        g2.add_node(false_id, "llm", "refiner", name=false_id, config=_get_node_spec(false_id) or None)
        g2.add_node(merge_id, "llm", "synthesizer", name=merge_id, config=_get_node_spec(merge_id) or None)

        for s in at_succs:
            g2.remove_edge(at_id, s)
        g2.add_edge(at_id, cond_id)

        if next_id is not None:
            next_succs = list(graph.successors(next_id))
            g2.add_edge(cond_id, next_id, kind="branch", route="true")
            for ns in next_succs:
                g2.remove_edge(next_id, ns)
                g2.add_edge(merge_id, ns)
            g2.add_edge(next_id, merge_id)
        else:
            for s in at_succs:
                g2.add_edge(merge_id, s)
            g2.add_edge(cond_id, merge_id, kind="branch", route="true")

        g2.add_edge(cond_id,  false_id, kind="branch", route="false")
        g2.add_edge(false_id, merge_id)

        members = [at_id, cond_id, false_id, merge_id]
        if next_id:
            members.append(next_id)
        cb_id = f"cb_cond_{at_id}"
        g2.control_blocks[cb_id] = ConditionalBlock(
            id=cb_id, entry=at_id,
            members=members,
        )
        g2._detect_control_blocks()
        ak = _action_key_for_mutation(("add_conditional", at_id))
        candidates.append((ak, g2))

    return candidates


# --- Robustness and loops (wraps a single node only, never a whole control block) ---
def get_add_retry_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_retry: set retry_max for retryable nodes.

    Targets free RETRYABLE_NODES plus parallel-block tool branches — tool calls
    fail most (external deps), so retry is valuable even inside a ParallelBlock.
    """
    nodes = graph.nodes
    free_set = set(_free_nodes_from_regions(graph))

    parallel_branches: set = set()
    for cb in graph.control_blocks.values():
        if isinstance(cb, ParallelBlock):
            parallel_branches.update(cb.branches or [])

    target_set = free_set | parallel_branches
    candidates: List[Tuple[str, WFGraph]] = []

    retryable_nodes = set(_get_retryable_nodes())
    retryable_nodes.update(
        nid for nid, wfn in nodes.items()
        if getattr(wfn, "executor_kind", "") == "tool"
    )

    for node_id in retryable_nodes:
        wfn = nodes.get(node_id)
        if not wfn or node_id not in target_set:
            continue
        if "retry_max" in wfn.config:
            continue
        next_nodes = graph.successors(node_id)
        next_id = next_nodes[0] if next_nodes else None
        for max_n in (2, 3):
            g2 = graph.copy()
            _replace_node_config(g2, node_id, retry_max=max_n)
            cb_id = f"cb_retry_{node_id}_{max_n}"
            g2.control_blocks[cb_id] = RetryBlock(
                id=cb_id,
                entry=node_id,
                members=[node_id],
                body=node_id,
                success_exit=next_id,
                fail_exit=next_id,
                max_retries=max_n,
            )
            ak = _action_key_for_mutation(("add_retry", node_id, max_n))
            candidates.append((ak, g2))

    return candidates


def get_add_loop_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_loop: add loop_max_iter to a free tool/llm node not yet configured with one."""
    nodes = graph.nodes
    free_set = set(_free_nodes_from_regions(graph))
    # Match by executor_kind: retryable_nodes / LLM_NODES are KINDs (e.g. "llm"),
    # not IDs — the old ID-set intersection was always empty so loop never fired.
    _loop_kinds = set(_get_retryable_nodes()) | set(LLM_NODES)
    loopable = {
        nid for nid in free_set
        if getattr(nodes.get(nid), "executor_kind", None) in _loop_kinds
    }
    candidates: List[Tuple[str, WFGraph]] = []

    for node_id in loopable:
        wfn = nodes.get(node_id)
        if not wfn:
            continue
        if "loop_max_iter" in wfn.config:
            continue
        next_nodes = graph.successors(node_id)
        next_id = next_nodes[0] if next_nodes else None
        for max_iter in (2, 3):
            g2 = graph.copy()
            _replace_node_config(g2, node_id, loop_max_iter=max_iter)
            cb_id = f"cb_loop_{node_id}_{max_iter}"
            g2.control_blocks[cb_id] = RetryBlock(
                id=cb_id,
                entry=node_id,
                members=[node_id],
                body=node_id,
                success_exit=next_id,
                fail_exit=next_id,
                max_retries=max_iter,
            )
            ak = _action_key_for_mutation(("add_loop", node_id, max_iter))
            candidates.append((ak, g2))

    return candidates


def get_add_iterative_repair_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """add_iterative_repair: wrap a free-chain evaluator node into a loop with a
    back-edge (unlike add_conditional which is fork-merge, no loop):

      eval → cond ─true→ eval's original successor
                  └false→ repair ──[loop/retry]──> retry_from

    Needs >= 1 free predecessor; retry_from defaults to the nearest one.
    """
    _cfg = get_active_dataset_config()
    explicit_allowlist = set(_cfg.evaluator_node_ids or [])

    nodes = graph.nodes
    free_ordered = _free_nodes_from_regions(graph)
    free_set = set(free_ordered)

    # Evaluator candidates: explicit list, role=="judge", or ID-prefix heuristic.
    _EVAL_PREFIXES = ("validate_", "verify_", "check_", "judge_")
    evaluator_candidates: List[str] = []
    for nid in free_ordered:
        wfn = nodes.get(nid)
        if not wfn:
            continue
        role = getattr(wfn, "node_role", None) or ""
        if (
            nid in explicit_allowlist
            or role == "judge"
            or any(nid.startswith(p) for p in _EVAL_PREFIXES)
        ):
            evaluator_candidates.append(nid)

    candidates: List[Tuple[str, WFGraph]] = []

    for eval_id in evaluator_candidates:
        wfn = nodes.get(eval_id)
        if not wfn or eval_id not in free_set:
            continue

        # Skip if a cond/repair structure already exists (avoid double-wrapping).
        cond_id   = f"cond_{eval_id}"
        repair_id = f"repair_{eval_id}"
        if cond_id in nodes or repair_id in nodes:
            continue

        eval_idx = free_ordered.index(eval_id)
        if eval_idx == 0:
            continue  # no free predecessor, cannot form pre_eval

        retry_from = free_ordered[eval_idx - 1]  # nearest predecessor = loop-back target
        eval_succs = list(graph.successors(eval_id))
        if not eval_succs:
            continue

        g2 = graph.copy()
        g2.metadata["has_feedback_semantics"] = True

        from src.workflow.topology_templates import _get_node_spec
        g2.add_node(cond_id,   "control", "if_else", name=cond_id)
        g2.add_node(repair_id, "llm",    "refiner", name=repair_id,
                    config=_get_node_spec(repair_id) or None)

        # eval -> cond (replacing eval's original out-edges)
        for s in eval_succs:
            g2.remove_edge(eval_id, s)
        g2.add_edge(eval_id, cond_id)

        # true: eval's original successors; false: repair -> loop-back to retry_from
        for s in eval_succs:
            g2.add_edge(cond_id, s, kind="branch", route="true")
        g2.add_edge(cond_id,   repair_id,  kind="branch", route="false")
        g2.add_edge(repair_id, retry_from, kind="loop",   route="retry")

        retry_idx  = free_ordered.index(retry_from)
        loop_members = free_ordered[retry_idx:eval_idx] + [eval_id, cond_id, repair_id]
        cb_id = f"cb_repair_{eval_id}"
        g2.control_blocks[cb_id] = RetryBlock(
            id=cb_id,
            entry=eval_id,
            members=loop_members,
            body=retry_from,
            success_exit=eval_succs[0] if eval_succs else None,
            fail_exit=None,
        )

        ak = _action_key_for_mutation(("add_iterative_repair", eval_id))
        candidates.append((ak, g2))

    return candidates


# --- Abstraction: collapse linear segments (no crossing control blocks) ---
def get_collapse_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """collapse: compress 2-3 consecutive serial nodes into one composite node.
    Only truly linear subsequences (each node in-degree=1, out-degree=1).
    """
    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []

    for region in graph.decompose_regions():
        if not isinstance(region, SerialSegmentRegion):
            continue
        seg = region.nodes
        if len(seg) < 2:
            continue

        for group_size in (2, 3):
            for i in range(len(seg) - group_size + 1):
                group = seg[i:i + group_size]
                group_name = "composite_" + "_".join(group)
                if group_name in nodes:
                    continue

                group_set = set(group)
                in_edges  = [(e.source, {"kind": e.kind, "route": e.route}) for e in graph.edges
                             if e.target == group[0] and e.source not in group_set]
                out_edges = [(e.target, {"kind": e.kind, "route": e.route}) for e in graph.edges
                             if e.source == group[-1] and e.target not in group_set]
                if not in_edges or not out_edges:
                    continue

                # Preserve execution semantics so tool execution isn't silently dropped
                # (all-tool→0 API calls→tool_score 0, observed at it16 of the weak-init run):
                #   all-tool group  → composite stays a tool-executing block
                #   mixed tool+llm  → skip (one node can't both call tools and reason)
                group_kinds = [getattr(nodes[n], "executor_kind", "") for n in group]
                n_tool = sum(1 for k in group_kinds if k == "tool")
                if n_tool and n_tool != len(group):
                    continue  # mixed group

                g2 = graph.copy()
                for n in group:
                    g2.remove_node(n)

                from src.workflow.topology_templates import _get_node_spec
                if n_tool == len(group):
                    base_tool = group[0]
                    comp_kind = "tool"
                    comp_role = getattr(nodes[base_tool], "node_role", "") or "tool_retrieval"
                    collapse_config = dict(getattr(nodes[base_tool], "config", {}) or {})
                else:
                    comp_kind, comp_role = "llm", "synthesizer"
                    collapse_config = _get_node_spec(group_name) or {}
                collapse_config["sub_chain"] = list(group)
                g2.add_node(group_name, comp_kind, comp_role, name=group_name,
                            config=collapse_config)
                for src, ea in in_edges:
                    g2.add_edge(src, group_name, **ea)
                for tgt, ea in out_edges:
                    g2.add_edge(group_name, tgt, **ea)

                ak = _action_key_for_mutation(("collapse",) + tuple(group))
                candidates.append((ak, g2))

    return candidates


# --- Targeted prompt optimization (free LLM nodes) ---
def get_modify_prompt_mutations(
    graph: WFGraph,
    feedback: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, WFGraph]]:
    """modify_prompt: prompt-optimization candidates for every LLM node (its prompt
    stays tunable even when its structure is locked).

    Candidate ORDER matters: do_mutation_category greedily takes the first untried
    one, so we order by leverage on final quality — synthesizer first, then
    reasoning/generation, then planner, then the terminal answer node, then others —
    so the gate's "target the synthesizer" actually reaches it.
    """
    nodes = graph.nodes
    _cfg = get_active_dataset_config()
    synth_id = _cfg.synthesizer_node_id
    splitter_id = _cfg.splitter_node_id

    # When answer is the bottleneck, the terminal answer node can cap quality by
    # compressing a good synthesis into a blurb, so promote it next to the synthesizer.
    _bd = ((feedback or {}).get("metrics") or {}).get("score_breakdown") or {}
    answer_is_bottleneck = float(_bd.get("answer_avg", 0) or 0) <= float(_bd.get("tool_avg", 0) or 0)

    def _role_priority(nid: str) -> int:
        role = (getattr(nodes.get(nid), "node_role", "") or "")
        if nid == synth_id or role == "synthesizer":
            return 0
        if role == "answer":
            return 0 if answer_is_bottleneck else 3
        if role in ("reasoner", "generator", "summarizer", "refiner", "extractor", "classifier"):
            return 1
        if nid == splitter_id or role in ("task_splitter", "router", "multi_router"):
            return 2
        return 4

    def _refined_count(nid: str) -> int:
        n = nodes.get(nid)
        return int((getattr(n, "meta", {}) or {}).get("prompt_refined_count", 0) or 0)

    llm_ids = [nid for nid, n in nodes.items()
               if getattr(n, "executor_kind", "") == "llm"]
    # Primary sort key = times already refined (ascending), so the gate cycles through
    # answer-shaping nodes instead of re-polishing one forever. Ties: role leverage, then id.
    ordered = sorted(llm_ids, key=lambda nid: (_refined_count(nid), _role_priority(nid), nid))

    candidates: List[Tuple[str, WFGraph]] = []
    for node_id in ordered:
        g2 = graph.copy()
        ak = _action_key_for_mutation(("modify_prompt", node_id))
        candidates.append((ak, g2))

    return candidates


# --- Tool-node mutations: splice a fresh abstract ToolUseBlock at a splice edge ---
def get_add_tool_node_mutations(
    graph: WFGraph,
    feedback: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, WFGraph]]:
    """add_tool_node: splice a new abstract ``tool_retrieval`` ToolUseBlock into a
    region (never binds a concrete API; spec §3). ``feedback`` is accepted for
    signature compatibility but ignored (spec §14).
    """
    from src.workflow.topology_templates import _get_node_spec, _node_type_info

    existing_ids = set(graph.nodes.keys())
    tool_addables = [
        nid for nid in _get_addable_chain_nodes()
        if _node_type_info(nid)[0] == "tool"
    ]
    if not tool_addables:
        return []

    candidates: List[Tuple[str, WFGraph]] = []

    splice_edges = _all_splice_edges(graph)

    for base_node_id in tool_addables:
        ek, nr = _node_type_info(base_node_id)
        spec = _get_node_spec(base_node_id)
        for src, tgt in splice_edges:
            local_ids = set(existing_ids)
            new_tool_id = _unique_node_id(base_node_id, local_ids)
            local_ids.add(new_tool_id)

            # (a) bare splice: src -> tool -> tgt (kept so MCTS can compare vs the gated form)
            g2 = graph.copy()
            ea = _copy_edge(graph, src, tgt)
            g2.remove_edge(src, tgt)
            g2.add_node(new_tool_id, ek, nr, name=new_tool_id,
                        config=spec if spec else None)
            g2.add_edge(src, new_tool_id, **ea)
            g2.add_edge(new_tool_id, tgt)
            ak = _action_key_for_mutation(("add_tool_node", new_tool_id, src))
            candidates.append((ak, g2))

            # (b) gated splice: wrap the new tool in an if_else diamond so it is only
            # invoked when needed. The false branch uses a passthrough (not a direct
            # cond->merge edge) or _can_skip would prune the merge node.
            cond_id  = f"cond_{new_tool_id}"
            false_id = f"false_{new_tool_id}"
            merge_id = f"merge_{new_tool_id}"
            g3 = graph.copy()
            ea3 = _copy_edge(graph, src, tgt)
            g3.remove_edge(src, tgt)
            g3.add_node(cond_id, "control", "if_else", name=cond_id)
            g3.add_node(new_tool_id, ek, nr, name=new_tool_id,
                        config=spec if spec else None)
            g3.add_node(false_id, "boundary", "passthrough", name=false_id)
            g3.add_node(merge_id, "llm", "synthesizer", name=merge_id,
                        config=_get_node_spec(merge_id) or None)
            g3.add_edge(src, cond_id, **ea3)
            g3.add_edge(cond_id, new_tool_id, kind="branch", route="true")
            g3.add_edge(new_tool_id, merge_id)
            g3.add_edge(cond_id, false_id, kind="branch", route="false")
            g3.add_edge(false_id, merge_id)
            g3.add_edge(merge_id, tgt)
            g3._detect_control_blocks()
            ak3 = _action_key_for_mutation(("add_tool_node_gated", new_tool_id, src))
            candidates.append((ak3, g3))

    return candidates


def get_gate_tool_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """gate_tool: wrap an existing un-gated tool node in an if_else diamond so it is
    only invoked when needed. One candidate per un-gated tool (already gated if a
    ``cond_<tool>`` exists or its only inbound edge is an if_else route="true").
    The false branch uses a passthrough (not a direct cond->merge edge) so the
    executor's _can_skip keeps the merge node alive when the tool is skipped.
    """
    from src.workflow.topology_templates import _get_node_spec

    nodes = graph.nodes
    candidates: List[Tuple[str, WFGraph]] = []

    for tool_id, wfn in list(nodes.items()):
        if getattr(wfn, "executor_kind", "") != "tool":
            continue
        cond_id  = f"cond_{tool_id}"
        false_id = f"false_{tool_id}"
        merge_id = f"merge_{tool_id}"
        if cond_id in nodes or merge_id in nodes:
            continue  # already gated

        preds = list(graph.predecessors(tool_id))
        succs = list(graph.successors(tool_id))
        if not preds or not succs:
            continue
        # Already on an if_else true branch (all in-edges branch/true) -> treat as gated.
        in_edges = [e for e in graph.edges if e.target == tool_id]
        if in_edges and all(e.kind == "branch" and e.route == "true" for e in in_edges):
            continue

        g2 = graph.copy()
        # Rewire P->tool to P->cond and tool->S to merge->S (preserving kind/route).
        for p in preds:
            ea = _copy_edge(graph, p, tool_id)
            g2.remove_edge(p, tool_id)
            g2.add_edge(p, cond_id, **ea)
        for s in succs:
            eb = _copy_edge(graph, tool_id, s)
            g2.remove_edge(tool_id, s)
            g2.add_edge(merge_id, s, **eb)

        g2.add_node(cond_id, "control", "if_else", name=cond_id)
        g2.add_node(false_id, "boundary", "passthrough", name=false_id)
        g2.add_node(merge_id, "llm", "synthesizer", name=merge_id,
                    config=_get_node_spec(merge_id) or None)
        g2.add_edge(cond_id, tool_id, kind="branch", route="true")
        g2.add_edge(tool_id, merge_id)
        g2.add_edge(cond_id, false_id, kind="branch", route="false")
        g2.add_edge(false_id, merge_id)

        # If the tool is a ParallelBlock branch member, retarget the branch entry to
        # cond and add cond/merge as members.
        for cb in g2.control_blocks.values():
            if isinstance(cb, ParallelBlock):
                if tool_id in (cb.branches or []):
                    cb.branches = [cond_id if b == tool_id else b for b in cb.branches]
                if tool_id in (cb.members or []):
                    cb.members = list(dict.fromkeys(cb.members + [cond_id, merge_id]))

        g2._detect_control_blocks()
        ak = _action_key_for_mutation(("gate_tool", tool_id))
        candidates.append((ak, g2))

    return candidates


def get_modify_condition_mutations(graph: WFGraph) -> List[Tuple[str, WFGraph]]:
    """modify_condition: clear a conditional node's decision condition for the expand
    phase to regenerate. router/multi_router → clear each non-default case's
    condition_desc; if_else → clear condition_expr. One candidate per conditional node.
    """
    candidates: List[Tuple[str, WFGraph]] = []

    for nid, n in graph.nodes.items():
        cfg = n.config or {}
        cases = cfg.get("cases")
        is_router = (
            getattr(n, "node_role", "") in ("router", "multi_router")
            and n.executor_kind == "control"
            and isinstance(cases, list) and cases
        )
        if is_router:
            # Require at least one non-default case to clear.
            modifiable = [
                c for c in cases
                if isinstance(c, dict) and c.get("route") != _ROUTER_DEFAULT_ROUTE
            ]
            if not modifiable:
                continue
            g2 = graph.copy()
            new_cases: List[Dict[str, Any]] = []
            for c in cases:
                if isinstance(c, dict) and c.get("route") != _ROUTER_DEFAULT_ROUTE:
                    c = {**c, "condition_desc": ""}
                new_cases.append(c)
            _replace_node_config(g2, nid, cases=new_cases)
            candidates.append((_action_key_for_mutation(("modify_condition", nid)), g2))
            continue

        # if_else node: has a condition_expr and is not a router.
        if (cfg.get("condition_expr") or "").strip() and not isinstance(cases, list):
            g2 = graph.copy()
            _replace_node_config(g2, nid, condition_expr="")
            candidates.append((_action_key_for_mutation(("modify_condition", nid)), g2))

    return candidates


def get_mutations_by_category(
    category: str,
    graph: WFGraph,
    feedback: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, WFGraph]]:
    """All mutations for a category, returning [(action_key, new_graph)].
    feedback is forwarded to add_tool_node / modify_prompt.
    """
    _dispatch = {
        "add_node":        get_add_node_mutations,
        "remove_node":     get_remove_node_mutations,
        "rewire_edge":     get_rewire_edge_mutations,
        "split_node":      get_split_node_mutations,
        "parallelize":     get_parallelize_mutations,
        "add_parallel_branch":    get_add_parallel_branch_mutations,
        "remove_parallel_branch": get_remove_parallel_branch_mutations,
        "insert_router":   get_insert_router_mutations,
        "add_conditional": get_add_conditional_mutations,
        "gate_tool":       get_gate_tool_mutations,
        "add_retry":             get_add_retry_mutations,
        "add_loop":              get_add_loop_mutations,
        "add_iterative_repair":  get_add_iterative_repair_mutations,
        "collapse":              get_collapse_mutations,
        "modify_prompt":   get_modify_prompt_mutations,
        "modify_condition": get_modify_condition_mutations,
    }
    if category == "add_tool_node":
        return get_add_tool_node_mutations(graph, feedback)
    if category == "modify_prompt":
        return get_modify_prompt_mutations(graph, feedback)
    fn = _dispatch.get(category)
    return fn(graph) if fn else []
