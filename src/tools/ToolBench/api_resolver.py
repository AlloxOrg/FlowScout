"""ToolBench API resolver: locate a full spec by api_name within the query's
available_apis (the LLM node only sees api_name + api_params at execution time)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def resolve_api_spec(
    available_apis: List[Dict[str, Any]],
    api_name: str,
) -> Optional[Dict[str, Any]]:
    """Resolve a unique bare or provider-qualified name; reject ambiguous names."""
    if not api_name or not available_apis:
        return None

    matches = [s for s in available_apis if s.get("api_name") == api_name]
    if matches:
        return matches[0] if len(matches) == 1 else None
    matches = [s for s in available_apis if api_name in (
        f"{s.get('tool_name')}.{s.get('api_name')}",
        f"{s.get('category_name') or s.get('category')}.{s.get('tool_name')}.{s.get('api_name')}")]
    return matches[0] if len(matches) == 1 else None


def format_api_catalog(available_apis: List[Dict[str, Any]]) -> str:
    """Render available_apis into LLM-readable catalog text for the Synthesizer prompt.
    Handles both official ToolBench JSON and the mock format."""
    lines: List[str] = []
    for spec in available_apis or []:
        category = spec.get("category") or spec.get("category_name") or "?"
        tool = spec.get("tool_name") or "?"
        name = spec.get("api_name") or "?"
        desc = (spec.get("description") or spec.get("api_description") or "").strip() or "(no description)"
        # params: dict (mock) or list of {"name", "type"} (real ToolBench).
        raw_params = (
            spec.get("parameters")
            or spec.get("required_parameters")
            or []
        )
        if isinstance(raw_params, dict):
            param_keys = list(raw_params.keys())
        elif isinstance(raw_params, list):
            param_keys = [p.get("name", str(p)) if isinstance(p, dict) else str(p) for p in raw_params]
        else:
            param_keys = []
        lines.append(f"- {category}.{tool}.{name}: {desc} | params={param_keys}")
    return "\n".join(lines) if lines else "(no APIs provided)"
