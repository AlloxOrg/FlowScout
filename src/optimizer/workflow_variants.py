"""Workflow orchestration variants used during MCTS expansion.

build_initial_plus_chain builds an initial-plus-chain WFGraph used by LLM-guided
workflow construction utilities.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.nodes.definitions import get_addable_chain_nodes, get_initial_tool_set
from src.workflow.wf_graph import WFGraph


def build_initial_plus_chain(
    query: str,
    info: Dict[str, Any],
    chain: List[str],
    tool_set: Optional[List[str]] = None,
    llm_specs: Optional[Dict[str, Dict[str, Any]]] = None,
    branches: Optional[List[str]] = None,
    condition_specs_override: Optional[Dict[str, Dict[str, Any]]] = None,
    branch_specs: Optional[Dict[str, Dict[str, str]]] = None,
) -> WFGraph:
    """Insert chain nodes between synthesizer and finish on the round0 initial graph.

    Structure: start -> splitter -> [tools] (parallel) -> synthesizer -> chain... -> finish.
    A node in ``branches`` gets a diamond inserted:
        at_id -> cond --true--> original_next -> merge -> downstream
                      --false-> false -> merge
    """
    from src.nodes.definitions.tool_specs import TOOL_SPECS
    from src.nodes.definitions.dataset_config import get_active_dataset_config
    _cfg = get_active_dataset_config()
    _splitter = _cfg.splitter_node_id
    _synthesizer = _cfg.synthesizer_node_id

    tools = list(tool_set or get_initial_tool_set())
    llm_specs = llm_specs or {}
    branch_set = set(branches or [])
    condition_specs_override = condition_specs_override or {}
    branch_specs = branch_specs or {}

    # Tool nodes and their paramfill_ wrappers belong to the parallel fork region, not
    # the serial chain. mutable_chain() can pull them in under routing topologies;
    # filter them out here or build raises "node cannot be added" (they are rebuilt by
    # the tools section / prepare_workflow).
    _tool_ids = set(tools)

    def _is_fork_region_node(nid: str) -> bool:
        return (
            nid in _tool_ids
            or nid in TOOL_SPECS
            or nid.startswith("tbapi_")
            or nid.startswith("paramfill_")
        )

    chain = [nid for nid in chain if not _is_fork_region_node(nid)]

    # Diamond node IDs for each branch node.
    diamonds: Dict[str, Dict[str, str]] = {}
    for at_id in branch_set:
        if at_id in branch_specs:
            diamonds[at_id] = branch_specs[at_id]
        else:
            diamonds[at_id] = {
                "cond_id": f"cond_{at_id}",
                "false_id": f"false_{at_id}",
                "merge_id": f"merge_{at_id}",
            }

    g = WFGraph(meta={
        "name": "Workflow-Initial+Chain",
        "description": (
            "start -> split -> " + "|".join(tools) + " (parallel) -> synthesize -> "
            + ("->".join(chain) + " -> " if chain else "") + "finish"
        ),
        "query": query,
    })
    g.meta.update({"variant": "initial_plus_chain", "generator": "workflow_variants",
                    "tool_set": tools, "chain": list(chain)})
    from src.nodes.definitions.dataset_config import get_available_node_ids
    allowed_chain_ids = set(get_available_node_ids()) | set(get_addable_chain_nodes()) | set(llm_specs.keys()) | set(condition_specs_override.keys())

    from src.workflow.topology_templates import _get_node_spec, _node_type_info

    def _add_with_spec(nid: str, type_override: Optional[tuple] = None, cfg_override: Optional[Dict] = None):
        ek, nr = type_override or _node_type_info(nid)
        spec = _get_node_spec(nid)
        if cfg_override:
            spec.update(cfg_override)
        g.add_node(nid, ek, nr, config=spec if spec else None)

    _add_with_spec("start")
    if _splitter:
        _add_with_spec(_splitter)
    for nid in tools:
        _add_with_spec(nid)
    if _synthesizer:
        _add_with_spec(_synthesizer)
    for nid in chain:
        if nid not in allowed_chain_ids:
            raise ValueError(f"node cannot be added: {nid}")
        if nid in condition_specs_override:
            type_override = ("control", "if_else")
        elif nid in TOOL_SPECS:
            type_override = ("tool", "custom")
        else:
            type_override = None  # inferred by _node_type_info from the registry
        # Tool nodes skip llm_specs config (avoids prompt_template polluting tool_name lookup).
        if type_override == ("tool", "custom"):
            cfg_extra = {}
        else:
            cfg_extra = dict(llm_specs.get(nid) or condition_specs_override.get(nid) or {})
        _add_with_spec(nid, type_override=type_override, cfg_override=cfg_extra if cfg_extra else None)
        if nid in diamonds:
            d = diamonds[nid]
            cond_cfg = dict(condition_specs_override.get(d["cond_id"]) or {})
            false_cfg = dict(llm_specs.get(d["false_id"]) or {})
            merge_cfg = dict(llm_specs.get(d["merge_id"]) or {})
            _add_with_spec(d["cond_id"], type_override=("control", "if_else"), cfg_override=cond_cfg if cond_cfg else None)
            _add_with_spec(d["false_id"], cfg_override=false_cfg if false_cfg else None)
            _add_with_spec(d["merge_id"], cfg_override=merge_cfg if merge_cfg else None)
    _add_with_spec("finish")

    # tools section: start/splitter → tools → synthesizer/next. Empty splitter/
    # synthesizer (e.g. ToolBench has no splitter) connect through directly.
    fork_src = _splitter or "start"
    if _splitter:
        g.add_edge("start", _splitter)
    join_dst = _synthesizer or (chain[0] if chain else "finish")
    for nid in tools:
        g.add_edge(fork_src, nid)
        g.add_edge(nid, join_dst)
    if not tools and not _splitter:
        g.add_edge("start", join_dst)  # no tools/splitter: start → downstream

    # chain-section edges (including diamond insertion). With no synthesizer, tools are
    # already wired to chain[0]/finish, so prev takes the corresponding anchor.
    prev = _synthesizer or (chain[0] if chain else "finish")
    # Skip chain[0] when prev already equals it, to avoid a duplicate edge.
    if not _synthesizer and chain and prev == chain[0]:
        chain = chain[1:]
    i = 0
    while i < len(chain):
        nid = chain[i]
        if nid in diamonds:
            d = diamonds[nid]
            cond_id = d["cond_id"]
            false_id = d["false_id"]
            merge_id = d["merge_id"]
            g.add_edge(prev, nid)
            g.add_edge(nid, cond_id)

            if i + 1 < len(chain):
                # cond --true--> original_next → merge
                original_next = chain[i + 1]
                g.add_edge(cond_id, original_next, kind="branch", route="true")
                g.add_edge(original_next, merge_id)
                i += 2
            else:
                # at_id is the last chain node: true goes straight to merge
                g.add_edge(cond_id, merge_id, kind="branch", route="true")
                i += 1

            g.add_edge(cond_id, false_id, kind="branch", route="false")
            g.add_edge(false_id, merge_id)

            prev = merge_id
        else:
            g.add_edge(prev, nid)
            prev = nid
            i += 1

    # Edge case: with no synthesizer and an empty chain, tools already connect to finish and prev is finish
    if prev != "finish":
        g.add_edge(prev, "finish")
    return g


