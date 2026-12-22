"""Tool node specifications: node id → tool name, label, input/output vars, etc.

Tool nodes only query/read data (no computation — use a code node for that).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from src.nodes.toolbench_domain_nodes import (
    build_toolbench_api_spec,
    build_toolbench_domain_specs,
    toolbench_api_node_id,
)

def _spec(
    node_id: str,
    label: str,
    tool_name: str,
    tool_description: str,
    description: str,
    input_vars: List[str],
    output_vars: List[str],
) -> Dict[str, Any]:
    return {
        "node_id": node_id,
        "executor_kind": "tool",
        "node_role": "custom",
        "label": label,
        "tool_name": tool_name,
        "tool_description": tool_description,
        "description": description,
        "input_vars": input_vars,
        "output_vars": output_vars,
    }


TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    # Dynamic dispatch: at runtime locates+calls an API in context["available_apis"]
    # by params["api_name"], writing to context[params["output_key"] or "tool_result"].
    "tool_dispatch": _spec(
        "tool_dispatch",
        "Dynamic API Dispatch",
        "api_dispatch",
        "Locate and invoke an API by api_name from the query-attached available_apis "
        "(the tool set is supplied per query).",
        "Dynamic tool dispatch node: for datasets where the tool set varies per query "
        "(e.g. ToolBench).",
        ["query", "available_apis"],
        ["tool_result"],
    ),
    # Tool retrieval: picks the best-matching concrete API from available_apis by query
    # (+capability_hint) at runtime. One node = a tool capability slot not bound to a concrete
    # API, so the same workflow transfers to unseen tool sets.
    "tool_retrieval": _spec(
        "tool_retrieval",
        "Tool Retrieval",
        "tool_retrieval",
        "Pick and invoke the most relevant API for the current query from the "
        "available tool catalog (query-driven, not bound to a fixed API).",
        "Domain-level tool retrieval node: at execution time selects the concrete "
        "API matching the query (and optional capability_hint) from "
        "context['available_apis'], then dispatches it.",
        ["query", "available_apis"],
        ["tool_result"],
    ),
}

TOOL_SPECS.update(build_toolbench_domain_specs(_spec))


# Process-level tool whitelist (by tool_name). When not None, only whitelisted APIs are
# registered. Used for train/test tool splits; covers all registration paths.
_TOOL_WHITELIST: Optional[Set[str]] = None


def set_tool_whitelist(names: Optional[Set[str]]) -> None:
    """Set/clear the process-level tool whitelist (by tool_name). None = no restriction."""
    global _TOOL_WHITELIST
    _TOOL_WHITELIST = set(names) if names is not None else None


def get_tool_whitelist() -> Optional[Set[str]]:
    """Return the current process-level tool whitelist (None = no restriction)."""
    return _TOOL_WHITELIST


# Process-level domain API catalog. Split files carry no api_list, so sample_to_input falls
# back to this as available_apis, giving tool_retrieval a full tool pool to choose from.
_DOMAIN_API_CATALOG: List[Dict[str, Any]] = []


def set_domain_api_catalog(apis: List[Dict[str, Any]]) -> None:
    """Stash the full API catalog of the current domain (already filtered by whitelist)."""
    global _DOMAIN_API_CATALOG
    _DOMAIN_API_CATALOG = list(apis or [])


def get_domain_api_catalog() -> List[Dict[str, Any]]:
    """Return the stashed full API catalog of the current domain."""
    return _DOMAIN_API_CATALOG


def register_toolbench_api_specs(apis: List[Dict[str, Any]]) -> List[str]:
    """Register concrete ToolBench API nodes for the current process.

    If the process-level tool whitelist is not None, skip APIs whose tool_name is not in the whitelist.
    """
    node_ids: List[str] = []
    for api in apis or []:
        if not isinstance(api, dict):
            continue
        if _TOOL_WHITELIST is not None and str(api.get("tool_name", "")) not in _TOOL_WHITELIST:
            continue
        node_id = toolbench_api_node_id(api)
        if node_id not in TOOL_SPECS:
            TOOL_SPECS[node_id] = build_toolbench_api_spec(api, _spec)
        if node_id not in node_ids:
            node_ids.append(node_id)
    return node_ids
