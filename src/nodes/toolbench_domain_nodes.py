"""ToolBench domain-scoped tool node definitions (metadata only; runtime exec lives in src/tools/ToolBench)."""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List


TOOLBENCH_DOMAINS: List[str] = [
    "Advertising",
    "Artificial_Intelligence_Machine_Learning",
    "Business",
    "Business_Software",
    "Commerce",
    "Communication",
    "Cryptography",
    "Customized",
    "Cybersecurity",
    "Data",
    "Database",
    "Devices",
    "eCommerce",
    "Education",
    "Email",
    "Energy",
    "Entertainment",
    "Events",
    "Finance",
    "Financial",
    "Food",
    "Gaming",
    "Health_and_Fitness",
    "Jobs",
    "Location",
    "Logistics",
    "Mapping",
    "Media",
    "Medical",
    "Monitoring",
    "Movies",
    "Music",
    "News_Media",
    "Other",
    "Payments",
    "Reward",
    "Science",
    "Search",
    "SMS",
    "Social",
    "Sports",
    "Storage",
    "Text_Analysis",
    "Tools",
    "Translation",
    "Transportation",
    "Travel",
    "Video_Images",
    "Visual_Recognition",
    "Weather",
]


def toolbench_node_id(domain: str) -> str:
    """Return the canonical workflow node id for a ToolBench domain."""
    return f"toolbench_{domain.lower()}"


TOOLBENCH_DOMAIN_NODE_IDS: List[str] = [
    toolbench_node_id(domain) for domain in TOOLBENCH_DOMAINS
]


def build_toolbench_domain_spec(
    domain: str,
    spec_factory: Callable[
        [str, str, str, str, str, List[str], List[str]],
        Dict[str, Any],
    ],
) -> Dict[str, Any]:
    """Build one ToolBench domain tool-node spec.

    ``spec_factory`` is injected by ``definitions.tool_specs`` so the node shape
    stays identical to the rest of the tool registry.
    """
    node_id = toolbench_node_id(domain)
    output_key = f"{node_id}_result"
    readable = domain.replace("_", " ")
    return {
        **spec_factory(
            node_id,
            f"ToolBench {readable}",
            "api_dispatch",
            f"Call ToolBench APIs in the {readable} domain that are available for the current query.",
            (
                f"Domain-scoped ToolBench node. It filters context['available_apis'] "
                f"to category_name={domain!r} and records mock API-call results for that domain."
            ),
            ["query", "available_apis"],
            [output_key],
        ),
        "tool_params": {
            "category_name": domain,
            "output_key": output_key,
        },
    }


def build_toolbench_domain_specs(
    spec_factory: Callable[
        [str, str, str, str, str, List[str], List[str]],
        Dict[str, Any],
    ],
) -> Dict[str, Dict[str, Any]]:
    """Build all ToolBench domain tool-node specs keyed by node id."""
    return {
        toolbench_node_id(domain): build_toolbench_domain_spec(domain, spec_factory)
        for domain in TOOLBENCH_DOMAINS
    }


def _slug(text: Any, max_len: int = 48) -> str:
    value = re.sub(r"[^0-9A-Za-z]+", "_", str(text or "").strip().lower())
    value = re.sub(r"_+", "_", value).strip("_")
    return (value or "unknown")[:max_len].strip("_") or "unknown"


def toolbench_api_node_id(api_spec: Dict[str, Any]) -> str:
    """Return a stable workflow node id for one concrete ToolBench API."""
    category = api_spec.get("category") or api_spec.get("category_name") or "toolbench"
    tool_name = api_spec.get("tool_name") or "tool"
    api_name = api_spec.get("api_name") or "api"
    return f"tbapi_{_slug(category, 24)}__{_slug(tool_name, 36)}__{_slug(api_name, 48)}"


def toolbench_api_output_key(node_id: str) -> str:
    """Return the context output key for a ToolBench API node."""
    return f"{node_id}_result"


def build_toolbench_api_spec(
    api_spec: Dict[str, Any],
    spec_factory: Callable[
        [str, str, str, str, str, List[str], List[str]], Dict[str, Any]
    ],
) -> Dict[str, Any]:
    """Build a concrete ToolBench API node spec from a query-provided API spec."""
    node_id = toolbench_api_node_id(api_spec)
    output_key = toolbench_api_output_key(node_id)
    category = api_spec.get("category") or api_spec.get("category_name") or ""
    tool_name = api_spec.get("tool_name") or ""
    api_name = api_spec.get("api_name") or ""
    label = f"{tool_name}.{api_name}" if tool_name else api_name
    description = api_spec.get("api_description") or api_spec.get("description") or ""
    return {
        **spec_factory(
            node_id,
            label,
            "api_dispatch",
            f"Call ToolBench API {label}.",
            description or f"Concrete ToolBench API node for {category}.{label}.",
            ["query", "available_apis"],
            [output_key],
        ),
        "tool_params": {
            "category_name": category,
            "tool_name": tool_name,
            "api_name": api_name,
            "output_key": output_key,
            "api_spec": {
                "category_name": category,
                "tool_name": tool_name,
                "api_name": api_name,
                "api_description": description,
                "required_parameters": api_spec.get("required_parameters") or [],
                "optional_parameters": api_spec.get("optional_parameters") or [],
                "method": api_spec.get("method") or "",
            },
        },
    }
