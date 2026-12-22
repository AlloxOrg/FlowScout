"""Process-tree → generic tool-calling workflow skeleton (§3–§5).

Mines a process tree from the high-frequency event log (pm4py inductive miner),
translates its operators (SEQ→serial, AND→fork/join, XOR→routing, LOOP→repair loop,
leaf→tool slot) into a WFGraph, and wraps it as G_0 (llm_plan → body → Synthesizer →
answer). Concrete ``Tool::API`` leaves are anonymized to ``tool_retrieval_N`` slots
(concrete→slot map kept in ``g.metadata["tree_slot_map"]``). Optional size limits fail on overflow instead of changing the mined topology.

pm4py is required ONLY by ``discover_process_tree``; the rest is pure Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.nodes.base_node import ConditionalBlock, ParallelBlock, RetryBlock
from src.nodes.definitions.dataset_config import get_active_dataset_config
from src.workflow.graph_validation import repair_workflow_format, validate_workflow_format
from src.miner.process_mining import EventLog
from src.workflow.topology_templates import (
    TOPOLOGY_PARALLEL,
    _add_nodes,
    _add_serial_chain,
    _get_node_spec,
    _make_workflow,
)
from src.workflow.wf_graph import WFGraph

# Optional limits: 0 means no truncation. Explicit exceeded limits fail loudly.
MAX_WIDTH = 0              # unlimited branches
MAX_DEPTH = 0              # unlimited serial stages
MAX_SLOTS = 0              # unlimited tool slots
MAX_RECURSION = 0          # unlimited recursion depth
DEFAULT_NOISE_THRESHOLD = 0.0   # use all validated traces; no noise pruning

# Process-tree operator tags (decoupled from pm4py's enum).
SEQ, XOR, AND, LOOP = "seq", "xor", "and", "loop"


def _synth_id() -> Optional[str]:
    """The dataset's synthesizer node id (the result-synthesis skeleton node), or None."""
    return get_active_dataset_config().synthesizer_node_id


@dataclass
class PTNode:
    """Process-tree node, decoupled from pm4py's ProcessTree.

    Leaf: ``op is None``; ``label`` is the ``Tool::API`` activity, or None for τ (silent).
    """
    op: Optional[str] = None
    label: Optional[str] = None
    children: List["PTNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return self.op is None

    @property
    def is_tau(self) -> bool:
        return self.op is None and not self.label


# §3. Discovery (pm4py-only step)


_PM4PY_OP_MAP = {"SEQUENCE": SEQ, "XOR": XOR, "PARALLEL": AND, "LOOP": LOOP, "OR": XOR}


def _from_pm4py(pt: Any) -> PTNode:
    """Convert a pm4py ProcessTree into a PTNode (recursive)."""
    op = getattr(pt, "operator", None)
    label = getattr(pt, "label", None)
    children = list(getattr(pt, "children", []) or [])
    if op is None:
        return PTNode(op=None, label=label)  # leaf: labelled transition or τ
    tag = _PM4PY_OP_MAP.get(getattr(op, "name", str(op)).upper())
    return PTNode(op=tag or SEQ, children=[_from_pm4py(c) for c in children])


def discover_process_tree(
    log: EventLog,
    *,
    noise_threshold: float = DEFAULT_NOISE_THRESHOLD,
) -> PTNode:
    """Mine a process tree from the event log via pm4py's inductive miner (IMf).

    pm4py is imported lazily so the rest of the module has no hard dependency on it.
    """
    import pandas as pd
    import pm4py

    rows: List[Dict[str, Any]] = []
    for cid, acts in log.traces:
        for j, act in enumerate(acts):
            rows.append({
                "case:concept:name": str(cid),
                "concept:name": act,
                "time:timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(seconds=j),
            })
    if not rows:
        return PTNode(op=AND, children=[])  # empty log → empty parallel (no slots)

    df = pd.DataFrame(rows)
    df = pm4py.format_dataframe(
        df,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    pt = pm4py.discover_process_tree_inductive(df, noise_threshold=noise_threshold)
    return _from_pm4py(pt)


# §4. Process tree → generic tool skeleton (pure Python)


def _leaves(node: PTNode) -> List[str]:
    """All non-τ leaf labels under a subtree (for frequency-based bounding)."""
    if node.is_leaf:
        return [] if node.is_tau else [node.label or ""]
    out: List[str] = []
    for c in node.children:
        out.extend(_leaves(c))
    return out


def _prune(node: PTNode) -> Optional[PTNode]:
    """Normalize without removing optional (tau) branches or loop structure."""
    if node.is_leaf:
        return node
    kids = [_prune(c) for c in node.children]
    kids = [c for c in kids if c is not None]
    if node.op in (SEQ, AND):
        kids = [c for c in kids if not c.is_tau]
    if not kids:
        return PTNode()
    if len(kids) == 1 and node.op != LOOP:
        return kids[0]
    if node.op in (SEQ, AND, XOR):
        kids = [grandchild for c in kids for grandchild in (c.children if c.op == node.op else [c])]
    return PTNode(op=node.op, children=kids)


def _distinct_leaves_ranked(node: PTNode, freq: Dict[str, int]) -> List[str]:
    """Distinct leaf labels under a subtree, highest activity-frequency first."""
    seen: Dict[str, None] = {}
    for lbl in _leaves(node):
        seen.setdefault(lbl, None)
    return sorted(seen.keys(), key=lambda l: -freq.get(l, 0))


def _fit_budget(
    tree: Optional[PTNode], freq: Dict[str, int], max_slots: int
) -> Tuple[Optional[PTNode], List[str]]:
    """Validate an optional tool-slot limit without deleting or reordering activities."""
    if tree is None:
        return None, []
    if max_slots > 0 and len(_leaves(tree)) > max_slots:
        raise ValueError("Mined tree exceeds max_slots; raise the limit instead of changing its semantics")
    return tree, []


class _Builder:
    """Recursive process-tree → WFGraph emitter (one instance per build)."""

    def __init__(self, g: WFGraph, freq: Dict[str, int],
                 max_width: int, max_depth: int,
                 max_recursion: int = MAX_RECURSION) -> None:
        self.g = g
        self.freq = freq
        self.max_width = max_width
        self.max_depth = max_depth
        self.max_recursion = max_recursion
        self.slot_map: Dict[str, str] = {}      # tool_retrieval_N → "Tool::API"
        self.dropped: List[str] = []            # subtrees dropped by bounding
        self._tool_n = 0
        self._ctrl_n = 0

    def _new_tool(self, label: str) -> str:
        self._tool_n += 1
        sid = f"tool_retrieval_{self._tool_n}"
        self.slot_map[sid] = label
        self.g.add_node(sid, "tool", "custom", config=_get_node_spec("tool_retrieval"))
        return sid

    def _new_ctrl(self, kind: str, base_spec: str) -> str:
        """Create a uniquely-suffixed control node typed like its base spec.

        ``kind`` is the id prefix (``split``/``join`` keep it structural, mutation-
        protected); ``base_spec`` is the registry spec to load.
        """
        self._ctrl_n += 1
        nid = f"{kind}_{self._ctrl_n}"
        ek, role = ("control", "aggregator") if base_spec == "variable_aggregator" \
            else ("llm", "classifier") if base_spec == "question_classifier" \
            else ("llm", "verifier") if base_spec == "verifier" \
            else ("control", "if_else")
        self.g.add_node(nid, ek, role, config=_get_node_spec(base_spec))
        return nid

    def _subtree_freq(self, node: PTNode) -> int:
        return sum(self.freq.get(lbl, 0) for lbl in _leaves(node))

    def _bound_children(self, children: List[PTNode], limit: int) -> List[PTNode]:
        """Enforce an explicit limit without silently dropping children."""
        if limit <= 0 or len(children) <= limit:
            return children
        raise ValueError("Mined tree exceeds width/depth limit; refusing to drop branches")

    def emit(self, node: PTNode, depth: int = 0,
             fork_node: Optional[str] = None,
             join_node: Optional[str] = None) -> Tuple[str, str]:
        """Emit a subtree; return (entry_id, exit_id). Internal edges are added; the
        caller wires its predecessor to ``entry``.

        ``fork_node`` / ``join_node`` (top-level AND/XOR only, depth 0): reuse an
        existing node as the fork/merge instead of creating a ``split_``/``join_``
        helper — lets ``llm_plan`` double as the fork and the Synthesizer as the join
        (both are pure plumbing). Nested composites always make their own fork/join.
        """
        if node.is_leaf:
            if node.is_tau:
                sid = self._new_ctrl("tau", "variable_aggregator")
                return sid, sid
            sid = self._new_tool(node.label or "")
            return sid, sid

        if self.max_recursion > 0 and depth >= self.max_recursion:
            raise ValueError("Mined tree exceeds recursion limit; refusing semantic collapse")

        if node.op == SEQ:
            stages = self._bound_children(node.children, self.max_depth)
            frags = [self.emit(c, depth + 1) for c in stages]
            for (_, prev_exit), (nxt_entry, _) in zip(frags, frags[1:]):
                self.g.add_edge(prev_exit, nxt_entry)
            return frags[0][0], frags[-1][1]

        if node.op == AND:
            kids = self._bound_children(node.children, self.max_width)
            fork = fork_node or self._new_ctrl("split", "variable_aggregator")
            join = join_node or self._new_ctrl("join", "variable_aggregator")
            branch_entries: List[str] = []
            members: List[str] = [fork]
            for c in kids:
                ce, cx = self.emit(c, depth + 1)
                self.g.add_edge(fork, ce, kind="parallel")
                self.g.add_edge(cx, join)
                branch_entries.append(ce)
                members.append(ce)
            members.append(join)
            self.g.control_blocks[f"cb_par_{fork}"] = ParallelBlock(
                id=f"cb_par_{fork}", entry=fork,
                members=members, branches=branch_entries, join=join,
            )
            return fork, join

        if node.op == XOR:
            kids = self._bound_children(node.children, self.max_width)
            router = self._new_ctrl("router", "question_classifier")
            join = join_node or self._new_ctrl("join", "variable_aggregator")
            branches: Dict[str, str] = {}
            cases: List[Dict[str, Any]] = []
            members = [router]
            for i, c in enumerate(kids):
                ce, cx = self.emit(c, depth + 1)
                self.g.add_edge(router, ce, kind="branch", route=f"case_{i}")
                self.g.add_edge(cx, join)
                branches[f"case_{i}"] = ce
                cases.append({"route": f"case_{i}",
                    "condition_desc": ("Skip this optional tool stage when it is unnecessary" if c.is_tau
                                       else "Choose when the query requires: " + ", ".join(_leaves(c))), "label": ce})
                members.append(ce)
            members.append(join)
            # Mark the router so branch gating recognizes it (mirrors build_*_routing).
            rcfg = dict(self.g.nodes[router].config or {})
            rcfg["router_targets"] = list(branches.values())
            rcfg["cases"] = cases
            self.g.nodes[router].config = rcfg
            self.g.control_blocks[f"cb_xor_{router}"] = ConditionalBlock(
                id=f"cb_xor_{router}", entry=router, members=members, join=join,
                branches=branches,
            )
            return router, join

        if node.op == LOOP:
            before = set(self.g.nodes)
            do_entry, do_exit = self.emit(node.children[0], depth + 1)
            do_members = sorted(set(self.g.nodes) - before)
            before = set(self.g.nodes)
            redo = node.children[1] if len(node.children) > 1 else PTNode()
            redo_entry, redo_exit = self.emit(redo, depth + 1)
            redo_members = sorted(set(self.g.nodes) - before)
            evaluator = self._new_ctrl("eval", "verifier")
            loop_exit = self._new_ctrl("join", "variable_aggregator")
            self.g.nodes[evaluator].config.update({
                "process_tree_loop": True, "do_members": do_members, "redo_members": redo_members,
                "input_vars": ["query", "sub_task_results"],
                "system_prompt": "Check whether the current tool results satisfy the user query. Fail if another attempt is needed.",
            })
            self.g.add_edge(do_exit, evaluator)
            self.g.add_edge(evaluator, loop_exit, kind="branch", route="true")
            self.g.add_edge(evaluator, redo_entry, kind="branch", route="false")
            self.g.add_edge(redo_exit, do_entry, kind="loop", route="retry")
            self.g.metadata["has_feedback_semantics"] = True
            self.g.control_blocks[f"cb_retry_{evaluator}"] = RetryBlock(
                id=f"cb_retry_{evaluator}", entry=evaluator,
                members=do_members + redo_members + [evaluator], body=do_entry,
                success_exit=loop_exit, fail_exit=None, max_retries=3,
            )
            if len(node.children) > 2:
                exit_entry, exit_end = self.emit(node.children[2], depth + 1)
                self.g.add_edge(loop_exit, exit_entry)
                return do_entry, exit_end
            return do_entry, loop_exit

        raise ValueError(f"Unknown process-tree operator: {node.op!r}")


def process_tree_to_wfgraph(
    tree: PTNode,
    *,
    activity_freq: Optional[Dict[str, int]] = None,
    max_width: int = MAX_WIDTH,
    max_depth: int = MAX_DEPTH,
    max_slots: int = MAX_SLOTS,
) -> Tuple[WFGraph, Dict[str, Any]]:
    """§4+§5: translate a process tree into a generic-node initial workflow G_0.

    The body is wrapped with ``llm_plan`` (front) and ``Synthesizer`` + ``answer``
    (back). Explicit structural limits reject oversized trees; the default keeps
    the whole tree. Returns (graph, info) with the slot map and limit report.
    """
    freq = dict(activity_freq or {})
    g = _make_workflow(TOPOLOGY_PARALLEL, "")

    pruned, budget_dropped = _fit_budget(_prune(tree), freq, max_slots)
    builder = _Builder(g, freq, max_width, max_depth)
    builder.dropped.extend(budget_dropped)

    synth = _synth_id()
    _add_nodes(g, ["llm_plan"] + ([synth] if synth else []) + ["answer"])
    g.add_edge("start", "llm_plan")

    # Merge the top-level merge point into the Synthesizer (the join aggregator is pure
    # plumbing). Only at the top — nested composites keep their own joins.
    top_join = synth if (synth and pruned is not None and pruned.op in (AND, XOR)) else None

    if pruned is None:
        body_entry = body_exit = builder._new_ctrl("tau", "variable_aggregator")
        g.add_edge("llm_plan", body_entry)
    elif pruned.op == AND:
        # llm_plan doubles as the fork (canonical fork/join shape).
        body_entry, body_exit = builder.emit(pruned, fork_node="llm_plan", join_node=top_join)
    else:
        body_entry, body_exit = builder.emit(pruned, join_node=top_join)
        g.add_edge("llm_plan", body_entry)

    # When the Synthesizer was the join, body_exit IS the Synthesizer already.
    chain = [body_exit]
    if synth and body_exit != synth:
        chain.append(synth)
    chain += ["answer", "finish"]
    _add_serial_chain(g, chain)

    if validate_workflow_format(g):
        g = repair_workflow_format(g)

    info: Dict[str, Any] = {
        "tree_slot_map": dict(builder.slot_map),
        "n_slots": len(builder.slot_map),
        "dropped_by_bounding": builder.dropped,
        "max_width": max_width,
        "max_depth": max_depth,
    }
    g.metadata["generator"] = "pm4py_tree"
    g.metadata["tree_slot_map"] = info["tree_slot_map"]
    g.metadata["tree_dropped"] = builder.dropped
    return g, info


# Public entry point


def build_initial_workflow_from_tree(
    log: EventLog,
    *,
    noise_threshold: float = DEFAULT_NOISE_THRESHOLD,
    max_width: int = MAX_WIDTH,
    max_depth: int = MAX_DEPTH,
    max_slots: int = MAX_SLOTS,
) -> WFGraph:
    """End-to-end §3→§5: event log → process tree → generic G_0.

    Bounding frequency is computed from the (already variant-filtered) log.
    """
    tree = discover_process_tree(log, noise_threshold=noise_threshold)
    freq = dict(log.activity_freq())
    g, info = process_tree_to_wfgraph(
        tree, activity_freq=freq,
        max_width=max_width, max_depth=max_depth, max_slots=max_slots,
    )
    g.metadata["tree_noise_threshold"] = noise_threshold
    g.metadata["tree_n_slots"] = info["n_slots"]
    return g
