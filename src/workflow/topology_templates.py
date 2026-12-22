"""Topology template library: 5 standard topologies (SerialChain, ParallelForkJoin,
ConditionalRouting, MultiBranchRouting, IterativeRepairLoop), shared by diversity
init and MCTS.

Low-level build_xxx() builders define only connection structure + control semantics
and bind no concrete node types — callers fill nodes via slot params. The default
layer (_default_xxx / build_topology_workflow) instantiates them with preset node
names, padding with role_-prefixed placeholders when tool_set is too small.

Edges + control_blocks jointly express runtime control logic (kind="parallel" →
ParallelBlock, kind="branch"+route → ConditionalBlock, kind="loop" → RetryBlock are
authoritative); the executor must obey control_blocks, not infer logic from edges.
Reserved nodes (start/finish/end) may not be used in slots; all IDs are unique.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from src.nodes.base_node import ConditionalBlock, MultiBranchBlock, ParallelBlock, RetryBlock
from src.workflow.wf_graph import WFGraph


TOPOLOGY_SERIAL = "SerialChain"
TOPOLOGY_PARALLEL = "ParallelForkJoin"
TOPOLOGY_CONDITIONAL = "ConditionalRouting"
TOPOLOGY_MULTI_BRANCH = "MultiBranchRouting"
TOPOLOGY_ITERATIVE = "IterativeRepairLoop"


# Shared tool-dependency rule referenced by every topology-selection / fitness /
# refinement prompt, so prompts stay consistent.
TOPOLOGY_DEPENDENCY_RULES = """\
## Universal tool-capability rule (applies to every workflow design decision):

Each tool node is a CAPABILITY slot, NOT a fixed API. At runtime the slot retrieves
and calls whichever concrete tool best matches the current query. So "which specific
tool / endpoint" is never a design-time decision — picking among alternative tools
(by-GPS vs by-address, provider A vs B, ...) happens INSIDE one capability slot.
Your only job: decide HOW MANY distinct capabilities the query needs and HOW they
connect.

A REAL dependency means: capability B needs an entity / id / value that ONLY
capability A can produce, AND that value is NOT already present in the original query.

Independent capabilities are NOT dependencies (do NOT use SerialChain for these):
  ✗ Multi-clause queries '1. fetch X  2. fetch Y' — each capability only needs the query.
  ✗ 'Get balance sheet AND income statement AND cash flow for Apple' — three independent
    reads of the same entity; all keyed by the original query (symbol='AAPL').
  ✗ 'Climate score AND power plants near Paris' — both keyed by 'Paris' from the query.
  ✗ Alternative endpoints for the same data (by-GPS vs by-address) are ONE capability
    slot, NOT two branches — the slot picks the right endpoint at runtime.

Real dependency example (SerialChain justified):
  ✓ 'List recent disaster IDs, then for each ID fetch affected cities' — capability B
    needs a disaster_id that only capability A produces.

Topology choice:
  • ParallelForkJoin    — query needs ≥2 INDEPENDENT capabilities (the common case).
  • SerialChain         — a capability genuinely depends on another capability's
                          output (the dependency gate above is satisfied).
  • IterativeRepairLoop — output quality needs an evaluate-then-refine loop.

Do NOT use ConditionalRouting / MultiBranchRouting to select among tools — that
routing is already internal to each capability slot. Reserve ConditionalRouting only
for genuine mutually-exclusive PROCESSING logic (different query types needing
different handling), never for tool / endpoint selection.
"""

TOPOLOGY_NAMES: List[str] = [
    TOPOLOGY_SERIAL,
    TOPOLOGY_PARALLEL,
    TOPOLOGY_CONDITIONAL,
    TOPOLOGY_MULTI_BRANCH,
    TOPOLOGY_ITERATIVE,
]


TOPOLOGY_DESCRIPTIONS: Dict[str, str] = {
    TOPOLOGY_SERIAL: (
        "Serial Chain: a single-line forward structure where every node executes "
        "sequentially along one fixed path; no forking, conditional routing, or "
        "feedback loops. N1->N2->N3->...->Nk"
    ),
    TOPOLOGY_PARALLEL: (
        "Parallel Fork-Join: at one point the input is duplicated into multiple "
        "peer, independent branches that execute in parallel and are then merged "
        "into a single output node. Nin->{B1,B2,...,Bm}->Nout"
    ),
    TOPOLOGY_CONDITIONAL: (
        "Conditional Routing: a decision node selects exactly one of several "
        "candidate paths to execute, based on input features or intermediate "
        "state. Router->PathA|PathB|PathC"
    ),
    TOPOLOGY_MULTI_BRANCH: (
        "Multi-Branch Routing: a multi-selector node picks a SUBSET (one or "
        "more) of candidate paths whose preconditions hold; selected paths "
        "execute in parallel and merge at a join node. Like switch-case where "
        "multiple cases can match. MultiRouter->{PathA?,PathB?,PathC?}->Join"
    ),
    TOPOLOGY_ITERATIVE: (
        "Iterative Repair Loop: run the main flow once, then evaluate the result; "
        "if it fails, run a repair step and loop back to a configurable upstream "
        "node, forming a closed-loop iteration. Loop granularity is configurable: "
        "full-chain retry / local retry / tail retry. "
        "Executor->Evaluator->(fail)Repair->retry_from[configurable: full/local/tail]"
    ),
}


# Topology classification criteria (used for classification / matching).
TOPOLOGY_CRITERIA: Dict[str, List[str]] = {
    TOPOLOGY_SERIAL: [
        "Main information flow follows a single path.",
        "No parallel branches.",
        "No conditional 'pick one' paths.",
        "No back-edges to upstream nodes.",
    ],
    TOPOLOGY_PARALLEL: [
        "An explicit fork point exists.",
        "Multiple branches execute concurrently.",
        "Branches are largely independent of one another.",
        "A single merge/join node collects branch outputs.",
    ],
    TOPOLOGY_CONDITIONAL: [
        "An explicit router or classifier node exists.",
        "Downstream offers multiple candidate paths.",
        "At runtime only one path is activated.",
        "The graph is fundamentally about path selection, not parallel execution.",
    ],
    TOPOLOGY_MULTI_BRANCH: [
        "An explicit multi-selector / classifier node exists.",
        "Downstream offers multiple candidate paths.",
        "At runtime a SUBSET (one or more) of paths is activated.",
        "Selected paths execute concurrently and merge at a join node.",
    ],
    TOPOLOGY_ITERATIVE: [
        "A result-evaluation node exists.",
        "On failure, execution returns to an upstream stage.",
        "The graph contains a closed-loop feedback edge.",
        "The structural goal is to converge through repeated iterations.",
    ],
}


# Slot reference: each topology defines several slots filled by the caller with
# actual node-ID lists.
#
# SerialChain
#   chain_nodes : List[str]          ordered nodes connected in sequence (>=1)
#
# ParallelForkJoin
#   fork_node   : str                fork node
#   branch_nodes: List[str]          parallel branch nodes (>=2)
#   merge_nodes : List[str]          join node + serial tail chain after merge (>=1)
#
# ConditionalRouting
#   router_node     : str            router / classifier node
#   route_nodes     : List[str]      conditional branch nodes (>=2)
#   post_route_nodes: List[str]      serial nodes after conditional merge (>=1)
#
# MultiBranchRouting
#   router_node     : str            multi-select router / classifier node
#   route_nodes     : List[str]      candidate branch nodes (>=2, activated at runtime by selected_routes subset)
#   post_route_nodes: List[str]      serial nodes after merge (>=1)
#
# IterativeRepairLoop
#   pre_eval_nodes : List[str]       main-flow serial nodes before evaluation (>=1)
#   evaluator_node : str             evaluator node
#   pass_nodes     : List[str]       pass-branch serial nodes (>=1)
#   fail_nodes     : List[str]       fail-repair-branch serial nodes (>=1)
#   retry_from     : Optional[str]   loop-back target on failure (must be in pre_eval_nodes;
#                                    None defaults to pre_eval_nodes[-1])


# Reserved node IDs no builder may use in business slots.
_RESERVED: frozenset = frozenset({"start", "finish", "end"})


def _validate_slots(
    builder_name: str,
    slots: Dict[str, Any],
    min_counts: Optional[Dict[str, int]] = None,
) -> None:
    """Validate all builder input slots: non-empty string IDs, minimum counts
    (list slots default min 1), no reserved nodes, no within-slot or cross-slot
    duplicate IDs.

    Args:
        builder_name: caller name, for error messages.
        slots:        Dict[slot_name, str | List[str]].
        min_counts:   minimum node count per list slot.
    """
    min_counts = min_counts or {}
    all_ids: List[str] = []

    for slot_name, value in slots.items():
        ids: List[str] = [value] if isinstance(value, str) else list(value)
        min_req = min_counts.get(slot_name, 1 if isinstance(value, list) else 0)

        # 0. node ID type and content
        for x in ids:
            if not isinstance(x, str):
                raise TypeError(
                    f"{builder_name}: node ID in slot '{slot_name}' must be a string, "
                    f"got {type(x).__name__}: {x!r}"
                )
            if not x.strip():
                raise ValueError(
                    f"{builder_name}: empty-string node ID found in slot '{slot_name}'"
                )

        # 1. non-empty / minimum count
        if isinstance(value, list) and len(ids) < min_req:
            raise ValueError(
                f"{builder_name}: slot '{slot_name}' requires at least {min_req} nodes, "
                f"got {len(ids)}"
            )

        # 2. reserved nodes
        reserved_hit = _RESERVED & set(ids)
        if reserved_hit:
            raise ValueError(
                f"{builder_name}: slot '{slot_name}' must not contain reserved nodes "
                f"{sorted(reserved_hit)}"
            )

        # 3. within-slot duplicates
        if len(ids) != len(set(ids)):
            seen: set = set()
            dups: set = set()
            for x in ids:
                if x in seen:
                    dups.add(x)
                seen.add(x)
            raise ValueError(
                f"{builder_name}: duplicate node IDs within slot '{slot_name}' "
                f"{sorted(dups)}"
            )

        all_ids.extend(ids)

    # 4. cross-slot duplicates
    if len(all_ids) != len(set(all_ids)):
        seen = set()
        dups = set()
        for x in all_ids:
            if x in seen:
                dups.add(x)
            seen.add(x)
        raise ValueError(
            f"{builder_name}: duplicate node IDs across different slots {sorted(dups)}"
        )


# Static node ID -> (executor_kind, node_role) for known non-tool, non-code_ nodes.
_STATIC_NODE_ROLES: Dict[str, Tuple[str, str]] = {
    "start":                ("boundary", "start"),
    "finish":               ("boundary", "end"),
    "end":                  ("boundary", "end"),
    "question_classifier":  ("llm", "classifier"),
    "if_else":              ("control", "if_else"),
    "variable_aggregator":  ("control", "aggregator"),
    "template":             ("template", "custom"),
    "answer":               ("llm", "answer"),
    "loop":                 ("control", "loop"),
}


# Descriptive LLM IDs -> semantic role, so llm_plan / llm_extract / ... load distinct
# prompt presets instead of all falling back to "custom".
_LLM_ID_TO_ROLE: Dict[str, str] = {
    "llm_plan":      "task_splitter",
    "llm_extract":   "extractor",
    "llm_reason":    "reasoner",
    "llm_synth":     "synthesizer",
    "llm_summarize": "summarizer",
    "llm_generate":  "generator",
    "llm_eval":      "judge",
    "llm_refine":    "refiner",
}


def _tool_base_id(nid: str) -> Optional[str]:
    """If ``nid`` is an enumerated tool instance (e.g. tool_retrieval_2) whose base
    ID is a registered TOOL_SPECS entry, return that base ID; else None."""
    if "_" not in nid:
        return None
    base, tail = nid.rsplit("_", 1)
    if not tail.isdigit():
        return None
    try:
        from src.nodes.definitions.tool_specs import TOOL_SPECS
        return base if base in TOOL_SPECS else None
    except ImportError:
        return None


def _node_type_info(nid: str) -> Tuple[str, str]:
    """Return (executor_kind, node_role) for a node ID.

    Lookup order: static mapping -> code_* prefix -> TOOL_SPECS -> enumerated
    tool instance (tool_base_N) -> default llm. Descriptive LLM IDs (llm_plan /
    llm_extract / ...) map to their semantic role.
    """
    if nid in _STATIC_NODE_ROLES:
        return _STATIC_NODE_ROLES[nid]
    if nid.startswith("code_"):
        return ("code", "custom")
    try:
        from src.nodes.definitions.tool_specs import TOOL_SPECS
        if nid in TOOL_SPECS:
            return ("tool", "custom")
    except ImportError:
        pass
    if _tool_base_id(nid) is not None:
        return ("tool", "custom")
    return ("llm", _LLM_ID_TO_ROLE.get(nid, "custom"))


def _make_workflow(topology: str, query: str) -> WFGraph:
    """Empty workflow skeleton with standard metadata (incl. start + finish nodes).

    Two metadata layers: g.meta holds top-level attrs (name/description/query);
    g.metadata holds operational extras (topology/variant/generator/...) under
    g.meta["metadata"]. Accessed via different keys; they don't overwrite each other.
    """
    g = WFGraph(meta={
        "name": f"Candidate-Workflow-{topology}",
        "description": TOPOLOGY_DESCRIPTIONS[topology],
        "query": query,
    })
    g.metadata.update({
        "variant": "diversity_candidate",
        "topology": topology,
        "generator": "topology_template",
    })
    g.add_node("start", "boundary", "start")
    g.add_node("finish", "boundary", "end")
    return g


def _get_node_spec(nid: str) -> Dict[str, Any]:
    """Look up a node's full spec (incl. prompt/config) from the registry; return empty dict if not found."""
    from src.nodes.definitions import NODE_REGISTRY, LLM_PROMPT_PRESETS
    if nid in NODE_REGISTRY:
        spec, _ = NODE_REGISTRY[nid]
        return dict(spec)
    try:
        from src.nodes.definitions.tool_specs import TOOL_SPECS
        if nid in TOOL_SPECS:
            return dict(TOOL_SPECS[nid])
        base = _tool_base_id(nid)
        if base is not None:
            spec = dict(TOOL_SPECS[base])
            spec["node_id"] = nid
            return spec
    except ImportError:
        pass
    # Non-registry nodes (dynamic LLMs, etc.): load preset by node_role.
    ek, nr = _node_type_info(nid)
    if ek == "llm":
        if nr in LLM_PROMPT_PRESETS:
            base = dict(NODE_REGISTRY.get("llm", ({},))[0])
            base.update(LLM_PROMPT_PRESETS[nr])
            return base
    return {}


def _add_nodes(g: WFGraph, node_ids: List[str]) -> None:
    """Batch-add nodes (skipping existing ones), auto-loading spec from the registry as config."""
    for nid in node_ids:
        if g.get_node(nid) is None:
            ek, nr = _node_type_info(nid)
            spec = _get_node_spec(nid)
            g.add_node(nid, ek, nr, config=spec)


def _add_serial_chain(g: WFGraph, node_ids: List[str]) -> None:
    """Connect the node list end to end: n0->n1->n2->... (nodes must already exist in g)."""
    for i in range(len(node_ids) - 1):
        g.add_edge(node_ids[i], node_ids[i + 1])


def build_serial_chain(
    query: str,
    chain_nodes: List[str],
) -> WFGraph:
    """Serial Chain — all nodes connected sequentially.

      start -> chain_nodes[0] -> ... -> chain_nodes[-1] -> finish

    Args:
        chain_nodes: ordered list of node IDs (tool / LLM, >=1).
    """
    _validate_slots("build_serial_chain", {"chain_nodes": chain_nodes})

    g = _make_workflow(TOPOLOGY_SERIAL, query)
    _add_nodes(g, chain_nodes)
    _add_serial_chain(g, ["start"] + chain_nodes + ["finish"])
    return g


def build_parallel_fork_join(
    query: str,
    fork_node: str,
    branch_nodes: List[str],
    merge_nodes: List[str],
) -> WFGraph:
    """Parallel Fork-Join — fork into parallel branches (>=2) + serial after merge.

      start -> fork_node -+-> branch[0] -+
                          +-> branch[1] -+-> merge[0] -> ... -> finish
                          +-> branch[k] -+

    Args:
        fork_node:    fork node ID.
        branch_nodes: list of parallel branch node IDs (>=2).
        merge_nodes:  join node + its serial tail chain (merge_nodes[0] is the join, >=1).
    """
    _validate_slots(
        "build_parallel_fork_join",
        {
            "fork_node": fork_node,
            "branch_nodes": branch_nodes,
            "merge_nodes": merge_nodes,
        },
        min_counts={"branch_nodes": 2},
    )

    g = _make_workflow(TOPOLOGY_PARALLEL, query)
    _add_nodes(g, [fork_node] + branch_nodes + merge_nodes)

    g.add_edge("start", fork_node)
    for b in branch_nodes:
        g.add_edge(fork_node, b, kind="parallel")
        g.add_edge(b, merge_nodes[0])
    _add_serial_chain(g, merge_nodes + ["finish"])

    g.control_blocks["cb_parallel"] = ParallelBlock(
        id="cb_parallel",
        entry=fork_node,
        members=[fork_node] + branch_nodes + [merge_nodes[0]],
        branches=list(branch_nodes),
        join=merge_nodes[0],
    )
    return g


def build_conditional_routing(
    query: str,
    router_node: str,
    route_nodes: List[str],
    post_route_nodes: List[str],
) -> WFGraph:
    """Conditional Routing — pick one path by condition + serial after merge.
    Only one path activates at runtime. Route labels (case_0, ...) align with
    ConditionalBlock.branches keys.

      start -> router -+-[case_0]-> route[0] -+
                       +-[case_1]-> route[1] -+-> post[0] -> ... -> finish
                       +-[case_k]-> route[k] -+

    Args:
        router_node:      router / classifier node ID.
        route_nodes:      list of conditional branch node IDs (>=2).
        post_route_nodes: list of serial node IDs after merge (>=1).
    """
    _validate_slots(
        "build_conditional_routing",
        {
            "router_node": router_node,
            "route_nodes": route_nodes,
            "post_route_nodes": post_route_nodes,
        },
        min_counts={"route_nodes": 2},
    )

    g = _make_workflow(TOPOLOGY_CONDITIONAL, query)
    _add_nodes(g, [router_node] + route_nodes + post_route_nodes)

    # Inject the routing table so branch gating recognizes the router. condition_desc
    # is filled later (_annotate_tool_router_descs at init / generate_condition_spec
    # during MCTS expand).
    initial_cases = [
        {"route": f"case_{i}", "condition_desc": "", "label": r}
        for i, r in enumerate(route_nodes)
    ]
    router_wfn = g.nodes[router_node]
    new_cfg = dict(router_wfn.config or {})
    new_cfg["router_targets"] = list(route_nodes)
    new_cfg["cases"] = initial_cases
    router_wfn.config = new_cfg
    # Force node_role=router if the original spec did not mark it.
    if router_wfn.node_role not in ("router",):
        from src.nodes.base_node import WFNode as _WFNode
        g._g.nodes[router_node]["wfnode"] = _WFNode(
            id=router_wfn.id, name=router_wfn.name,
            executor_kind=router_wfn.executor_kind,
            node_role="router",
            config=new_cfg, meta=dict(router_wfn.meta),
            executor_type=router_wfn.executor_type,
        )

    g.add_edge("start", router_node)
    for i, r in enumerate(route_nodes):
        g.add_edge(router_node, r, kind="branch", route=f"case_{i}")
        g.add_edge(r, post_route_nodes[0])
    _add_serial_chain(g, post_route_nodes + ["finish"])

    g.control_blocks["cb_conditional"] = ConditionalBlock(
        id="cb_conditional",
        entry=router_node,
        members=[router_node] + route_nodes + [post_route_nodes[0]],
        branches={f"case_{i}": r for i, r in enumerate(route_nodes)},
        join=post_route_nodes[0],
    )
    return g


def build_multi_branch_routing(
    query: str,
    router_node: str,
    route_nodes: List[str],
    post_route_nodes: List[str],
) -> WFGraph:
    """Multi-Branch Routing — router selects a subset (>=1) run in parallel + serial
    after merge. At runtime the router outputs ``<router>_selected_routes``; matched
    branches run in parallel and merge at post[0]. Route labels align with
    MultiBranchBlock.branches keys.

      start -> router -+-[case_0]-> route[0] -+
                       +-[case_1]-> route[1] -+-> post[0] -> ... -> finish
                       +-[case_k]-> route[k] -+

    Args:
        router_node:      multi-select router node ID.
        route_nodes:      list of candidate branch node IDs (>=2).
        post_route_nodes: list of serial node IDs after merge (>=1).
    """
    _validate_slots(
        "build_multi_branch_routing",
        {
            "router_node": router_node,
            "route_nodes": route_nodes,
            "post_route_nodes": post_route_nodes,
        },
        min_counts={"route_nodes": 2},
    )

    g = _make_workflow(TOPOLOGY_MULTI_BRANCH, query)
    _add_nodes(g, [router_node] + route_nodes + post_route_nodes)

    # Inject the routing table; select_mode="multi" distinguishes this from
    # ConditionalRouting's single-select semantics.
    initial_cases = [
        {"route": f"case_{i}", "condition_desc": "", "label": r}
        for i, r in enumerate(route_nodes)
    ]
    router_wfn = g.nodes[router_node]
    new_cfg = dict(router_wfn.config or {})
    new_cfg["router_targets"] = list(route_nodes)
    new_cfg["cases"] = initial_cases
    new_cfg["select_mode"] = "multi"
    router_wfn.config = new_cfg
    if router_wfn.node_role != "multi_router":
        from src.nodes.base_node import WFNode as _WFNode
        g._g.nodes[router_node]["wfnode"] = _WFNode(
            id=router_wfn.id, name=router_wfn.name,
            executor_kind=router_wfn.executor_kind,
            node_role="multi_router",
            config=new_cfg, meta=dict(router_wfn.meta),
            executor_type=router_wfn.executor_type,
        )

    g.add_edge("start", router_node)
    for i, r in enumerate(route_nodes):
        g.add_edge(router_node, r, kind="branch", route=f"case_{i}")
        g.add_edge(r, post_route_nodes[0])
    _add_serial_chain(g, post_route_nodes + ["finish"])

    g.control_blocks["cb_multi_branch"] = MultiBranchBlock(
        id="cb_multi_branch",
        entry=router_node,
        members=[router_node] + route_nodes + [post_route_nodes[0]],
        branches={f"case_{i}": r for i, r in enumerate(route_nodes)},
        join=post_route_nodes[0],
    )
    return g


def build_iterative_repair_loop(
    query: str,
    pre_eval_nodes: List[str],
    evaluator_node: str,
    pass_nodes: List[str],
    fail_nodes: List[str],
    retry_from: Optional[str] = None,
) -> WFGraph:
    """Iterative Repair Loop — main chain -> evaluate -> pass exit / fail loop.

      start -> pre[0] -> ... -> pre[-1] -> evaluator -+-[true]->  pass[0] -> ... -> finish
                          ^                            +-[false]-> fail[0] -> ... -> fail[-1]
                          +------------------------------------------------[loop/retry]

    The fail chain loops back to retry_from via kind="loop". retry_from controls loop
    granularity (pre[0] full-chain / pre[mid] local / pre[-1] tail, the default when
    None). metadata.has_feedback_semantics=True so the DAG acyclicity check is skipped.
    RetryBlock.members is only the looping subset: pre[retry_idx:] + evaluator + fail.

    Args:
        pre_eval_nodes: serial node IDs in the main flow before evaluation (>=1).
        evaluator_node: evaluator node ID.
        pass_nodes:     serial node IDs in the pass branch (>=1).
        fail_nodes:     serial node IDs in the fail repair branch (>=1).
        retry_from:     loop-back target (must be in pre_eval_nodes); None = pre_eval_nodes[-1].
    """
    _validate_slots(
        "build_iterative_repair_loop",
        {
            "pre_eval_nodes": pre_eval_nodes,
            "evaluator_node": evaluator_node,
            "pass_nodes": pass_nodes,
            "fail_nodes": fail_nodes,
        },
    )

    # Validate the loop-back target.
    if retry_from is not None:
        if retry_from not in pre_eval_nodes:
            raise ValueError(
                f"build_iterative_repair_loop: retry_from '{retry_from}' "
                f"must be in pre_eval_nodes {pre_eval_nodes}"
            )
        feedback_target = retry_from
    else:
        feedback_target = pre_eval_nodes[-1]

    g = _make_workflow(TOPOLOGY_ITERATIVE, query)
    g.metadata["has_feedback_semantics"] = True

    all_ids = pre_eval_nodes + [evaluator_node] + pass_nodes + fail_nodes
    _add_nodes(g, all_ids)

    # start -> pre_eval serial -> evaluator
    _add_serial_chain(g, ["start"] + pre_eval_nodes + [evaluator_node])

    # pass branch (true) -> finish
    g.add_edge(evaluator_node, pass_nodes[0], kind="branch", route="true")
    _add_serial_chain(g, pass_nodes + ["finish"])

    # fail branch (false) -> fail serial -> loop back to feedback_target
    g.add_edge(evaluator_node, fail_nodes[0], kind="branch", route="false")
    _add_serial_chain(g, fail_nodes)
    g.add_edge(fail_nodes[-1], feedback_target, kind="loop", route="retry")

    # RetryBlock.members = only the looping subset, starting at feedback_target.
    retry_idx = pre_eval_nodes.index(feedback_target)
    loop_body_pre = pre_eval_nodes[retry_idx:]

    g.control_blocks["cb_retry"] = RetryBlock(
        id="cb_retry",
        entry=evaluator_node,
        members=loop_body_pre + [evaluator_node] + fail_nodes,
        body=feedback_target,           # entry of the retried body
        success_exit=pass_nodes[0],     # pass exit
        fail_exit=None,                 # no separate terminal fail exit (iterate until pass)
    )
    return g


# Default node names auto-filled by build_topology_workflow(); it rejects tool_set
# entries that collide with these (call build_xxx() directly to customize slots).
_DEFAULT_ROLE_NODES: frozenset = frozenset({
    # control / processing nodes
    "question_classifier", "if_else", "variable_aggregator",
    "template", "answer",
    # generic LLM instances (descriptive IDs)
    "llm_plan", "llm_extract", "llm_reason", "llm_synth",
    "llm_summarize", "llm_generate", "llm_eval", "llm_refine",
    # padding placeholder nodes (role_ prefix)
    "role_Parallel_A", "role_Parallel_B",
    "role_Route_A", "role_Route_B",
})


def _default_serial(query: str, tool_set: List[str]) -> WFGraph:
    """Default SerialChain: llm_plan -> tools -> llm_extract -> llm_reason -> llm_synth"""
    chain = ["llm_plan"] + list(tool_set) + ["llm_extract", "llm_reason", "llm_synth"]
    return build_serial_chain(query, chain)


def _default_parallel(query: str, tool_set: List[str]) -> WFGraph:
    """Default ParallelForkJoin: llm_plan -> tools in parallel -> variable_aggregator
    -> llm_reason -> llm_synth. Pads with role_ placeholders when fewer than 2 tools.
    """
    tools = list(tool_set)
    if len(tools) >= 2:
        branches = tools
    elif len(tools) == 1:
        branches = tools + ["role_Parallel_B"]
    else:
        branches = ["role_Parallel_A", "role_Parallel_B"]
    return build_parallel_fork_join(
        query,
        fork_node="llm_plan",
        branch_nodes=branches,
        merge_nodes=["variable_aggregator", "llm_reason", "llm_synth"],
    )


def _default_conditional(query: str, tool_set: List[str]) -> WFGraph:
    """Default ConditionalRouting: question_classifier -> pick one tool -> llm_extract
    -> llm_reason -> llm_synth. Pads with role_ placeholders when fewer than 2 tools.
    """
    tools = list(tool_set)
    if len(tools) >= 2:
        routes = tools
    elif len(tools) == 1:
        routes = tools + ["role_Route_B"]
    else:
        routes = ["role_Route_A", "role_Route_B"]
    return build_conditional_routing(
        query,
        router_node="question_classifier",
        route_nodes=routes,
        post_route_nodes=["llm_extract", "llm_reason", "llm_synth"],
    )


def _default_multi_branch(query: str, tool_set: List[str]) -> WFGraph:
    """Default MultiBranchRouting: question_classifier -> multi-select tools in parallel
    -> llm_extract -> llm_reason -> llm_synth. Pads with role_ placeholders if < 2 tools.
    """
    tools = list(tool_set)
    if len(tools) >= 2:
        routes = tools
    elif len(tools) == 1:
        routes = tools + ["role_Route_B"]
    else:
        routes = ["role_Route_A", "role_Route_B"]
    return build_multi_branch_routing(
        query,
        router_node="question_classifier",
        route_nodes=routes,
        post_route_nodes=["llm_extract", "llm_reason", "llm_synth"],
    )


def _default_iterative(query: str, tool_set: List[str]) -> WFGraph:
    """Default IterativeRepairLoop: main chain -> if_else -> pass: template /
    fail: llm_refine -> llm_generate. retry_from=None (tail retry from pre[-1]); for
    full-chain retry call build_iterative_repair_loop(..., retry_from="llm_plan").
    """
    if tool_set:
        pre = ["llm_plan"] + list(tool_set) + ["llm_summarize", "llm_synth"]
    else:
        pre = ["llm_reason", "llm_synth"]

    return build_iterative_repair_loop(
        query,
        pre_eval_nodes=pre,
        evaluator_node="if_else",
        pass_nodes=["template"],
        fail_nodes=["llm_refine", "llm_generate"],
    )


# Topology name -> default builder function.
_DEFAULT_BUILDERS: Dict[str, Callable[[str, List[str]], WFGraph]] = {
    TOPOLOGY_SERIAL: _default_serial,
    TOPOLOGY_PARALLEL: _default_parallel,
    TOPOLOGY_CONDITIONAL: _default_conditional,
    TOPOLOGY_MULTI_BRANCH: _default_multi_branch,
    TOPOLOGY_ITERATIVE: _default_iterative,
}


def build_topology_workflow(
    topology: str,
    query: str,
    tool_set: List[str],
) -> WFGraph:
    """Auto-fill default nodes by topology name + tool_set and build the workflow.
    For custom node assignment, call the individual build_xxx functions directly.

    Args:
        topology: must be one of TOPOLOGY_NAMES.
        query:    user query.
        tool_set: available tool node IDs.

    Raises:
        ValueError: unknown topology, or tool_set collides with default role nodes.
    """
    builder = _DEFAULT_BUILDERS.get(topology)
    if builder is None:
        raise ValueError(
            f"Unknown topology type: {topology}, available: {TOPOLOGY_NAMES}"
        )

    conflict = _DEFAULT_ROLE_NODES & set(tool_set)
    if conflict:
        raise ValueError(
            f"build_topology_workflow: nodes {sorted(conflict)} in tool_set "
            f"conflict with default role nodes; please rename the tools or call build_xxx() directly to customize slots"
        )

    return builder(query, tool_set)
