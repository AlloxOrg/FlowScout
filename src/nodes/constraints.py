"""Node type system: ExecutorKind (mechanism) + NodeRole (semantic role) + ROLE_CONSTRAINTS (edge/routing rules).

Must not import base_node / wf_graph to avoid circular dependencies.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Set, Tuple

ExecutorKind = Literal[
    "boundary",   # boundary nodes (start / end)
    "llm",        # LLM inference
    "tool",       # external tool invocation
    "code",       # code execution (computation / logic transformation)
    "template",   # template rendering (Jinja2)
    "control",    # control-flow node (performs no business computation itself)
]

NodeRole = Literal[
    # boundary
    "start",
    "end",
    "passthrough",
    # llm
    "reasoner",
    "task_splitter",
    "extractor",
    "generator",
    "summarizer",
    "synthesizer",
    "judge",
    "refiner",
    "classifier",
    "custom",
    # control
    "if_else",
    "loop",
    "aggregator",
    "fork",
    # output
    "answer",
]

VALID_ROLE_EXECUTOR_PAIRS: Set[Tuple[str, str]] = {
    # boundary
    ("boundary", "start"),
    ("boundary", "end"),
    ("boundary", "passthrough"),
    # llm
    ("llm", "reasoner"),
    ("llm", "task_splitter"),
    ("llm", "extractor"),
    ("llm", "generator"),
    ("llm", "summarizer"),
    ("llm", "synthesizer"),
    ("llm", "judge"),
    ("llm", "refiner"),
    ("llm", "classifier"),
    ("llm", "answer"),
    ("llm", "custom"),
    # tool
    ("tool", "custom"),
    # code
    ("code", "custom"),
    # template
    ("template", "custom"),
    ("template", "answer"),
    # control
    ("control", "if_else"),
    ("control", "loop"),
    ("control", "aggregator"),
    ("control", "fork"),
}


# Preset -> NodeRole mapping (LLM nodes only; the preset name is the semantic role).
PRESET_TO_ROLE: Dict[str, str] = {
    "task_splitter": "task_splitter",
    "extractor":     "extractor",
    "reasoner":      "reasoner",
    "generator":     "generator",
    "summarizer":    "summarizer",
    "synthesizer":   "synthesizer",
    "judge":         "judge",
    "refiner":       "refiner",
    "custom":        "custom",
}

ROLE_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "start": {
        "allowed_executor": {"boundary"},
        "min_in_degree": 0,
        "max_in_degree": 0,
        "min_out_degree": 1,
        "allow_routes": False,
    },
    "end": {
        "allowed_executor": {"boundary"},
        "min_in_degree": 1,
        "min_out_degree": 0,
        "max_out_degree": 0,
    },
    "classifier": {
        "allowed_executor": {"llm"},
        "min_out_degree": 2,
        "require_route_labels": True,
        "route_set_mode": "free_unique",
    },
    "if_else": {
        "allowed_executor": {"control"},
        "min_out_degree": 2,
        "require_route_labels": True,
        "allowed_routes": {"true", "false", "default"},
        "allow_elif_prefix": True,
    },
    "loop": {
        "allowed_executor": {"control"},
        "require_loop_config": True,
    },
    "aggregator": {
        "allowed_executor": {"control"},
        "min_in_degree": 2,
        "max_out_degree": 1,
    },
    "fork": {
        "allowed_executor": {"control"},
        "min_out_degree": 2,
    },
    "answer": {
        "allowed_executor": {"template", "llm"},
        "max_out_degree": 1,
    },
}


def validate_node_pair(executor_kind: str, node_role: str) -> bool:
    """Check whether (executor_kind, node_role) is a valid combination."""
    return (executor_kind, node_role) in VALID_ROLE_EXECUTOR_PAIRS


def validate_graph(graph: Any) -> List[str]:
    """Validate node/edge constraints across the whole graph; return a list of violation descriptions (empty = pass).

    The graph argument must provide the .nodes (Dict[str, WFNode]), .edges (List[WFEdge]),
    .predecessors(nid), and .successors(nid) interfaces (i.e. WFGraph).
    """
    violations: List[str] = []
    nodes = graph.nodes

    start_nodes = [n for n in nodes.values() if n.node_role == "start"]
    end_nodes = [n for n in nodes.values() if n.node_role == "end"]

    if len(start_nodes) == 0:
        violations.append("Global: missing start node")
    elif len(start_nodes) > 1:
        violations.append(f"Global: more than 1 start node ({[n.id for n in start_nodes]})")
    if len(end_nodes) == 0:
        violations.append("Global: missing end node")

    for nid, wfn in nodes.items():
        ek = getattr(wfn, "executor_kind", "") or ""
        nr = getattr(wfn, "node_role", "") or ""

        if not ek or not nr:
            continue

        if not validate_node_pair(ek, nr):
            violations.append(
                f"Node '{nid}': invalid combination executor_kind='{ek}', node_role='{nr}'"
            )

        rc = ROLE_CONSTRAINTS.get(nr)
        if not rc:
            continue

        allowed_exec = rc.get("allowed_executor")
        if allowed_exec and ek not in allowed_exec:
            violations.append(
                f"Node '{nid}': node_role='{nr}' requires executor_kind in {allowed_exec}, "
                f"but got '{ek}'"
            )

        in_deg = len(graph.predecessors(nid))
        out_deg = len(graph.successors(nid))

        min_in = rc.get("min_in_degree")
        max_in = rc.get("max_in_degree")
        min_out = rc.get("min_out_degree")
        max_out = rc.get("max_out_degree")

        if min_in is not None and in_deg < min_in:
            violations.append(
                f"Node '{nid}' (role={nr}): in-degree={in_deg} < minimum required {min_in}"
            )
        if max_in is not None and in_deg > max_in:
            violations.append(
                f"Node '{nid}' (role={nr}): in-degree={in_deg} > maximum limit {max_in}"
            )
        if min_out is not None and out_deg < min_out:
            violations.append(
                f"Node '{nid}' (role={nr}): out-degree={out_deg} < minimum required {min_out}"
            )
        if max_out is not None and out_deg > max_out:
            violations.append(
                f"Node '{nid}' (role={nr}): out-degree={out_deg} > maximum limit {max_out}"
            )

        if rc.get("require_route_labels"):
            out_edges = [e for e in graph.edges if e.source == nid]
            routes = [e.route for e in out_edges]
            if any(r == "" for r in routes):
                violations.append(
                    f"Node '{nid}' (role={nr}): out-edge missing route label"
                )
            allowed_routes = rc.get("allowed_routes")
            if allowed_routes:
                allow_elif = rc.get("allow_elif_prefix", False)
                for r in routes:
                    if r not in allowed_routes:
                        if allow_elif and r.startswith("elif:"):
                            continue
                        violations.append(
                            f"Node '{nid}' (role={nr}): "
                            f"route='{r}' not in the allowed set {allowed_routes}"
                        )

    return violations
