"""Registry-driven node factory: create nodes via create_node(node_id, **overrides)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from src.nodes.constraints import PRESET_TO_ROLE
from src.nodes.code_node import CodeNode
from src.nodes.condition_node import ConditionNode
from src.nodes.end_node import EndNode
from src.nodes.llm_node import LLMNode
from src.nodes.start_node import StartNode
from src.nodes.template_node import TemplateNode
from src.nodes.tool_node import ToolNode
from src.nodes.variable_aggregator_node import VariableAggregatorNode

from .llm_specs import LLM_SPECS, LLM_PROMPT_PRESETS
from .tool_specs import TOOL_SPECS
from .node_specs import (
    CODE_SPECS, TEMPLATE_SPECS,
    IF_ELSE_SPECS, AGGREGATOR_SPECS, LOOP_SPECS, ANSWER_SPECS,
)

from src.nodes.definitions.dataset_config import get_active_dataset_config as _get_cfg


def get_addable_chain_nodes() -> List[str]:
    """Abstract node vocabulary MCTS may add via mutations.

    Concrete runtime API nodes (tbapi_*) are excluded: workflows stay abstract,
    concrete API selection happens at runtime inside the ToolUseBlock (spec §3/§14).
    """
    return list(_get_cfg().addable_chain_nodes)

def get_initial_tool_set() -> List[str]:
    """Dynamically get the initial tool set for the current dataset."""
    return _get_cfg().initial_tool_set



# Layer 1: NODE_REGISTRY — fixed ID -> (spec_dict, node_class)
NODE_REGISTRY: Dict[str, Tuple[Dict[str, Any], type]] = {
    # boundary
    "start":  ({}, StartNode),
    "finish": ({}, EndNode),
    # tool
    **{tid: (tspec, ToolNode) for tid, tspec in TOOL_SPECS.items()},
    # code
    **{cid: (cspec, CodeNode) for cid, cspec in CODE_SPECS.items()},
    # template
    **{tid: (tspec, TemplateNode) for tid, tspec in TEMPLATE_SPECS.items()},
    # variable_aggregator
    "variable_aggregator": (AGGREGATOR_SPECS["variable_aggregator"], VariableAggregatorNode),
    # answer — user-facing LLM terminal that formats the Synthesizer result.
    "answer": (ANSWER_SPECS["answer"], LLMNode),
    # if_else (ConditionNode — semantic matching)
    "if_else": (IF_ELSE_SPECS["if_else"], ConditionNode),
    # loop (ConditionNode executor with kind "loop")
    "loop": (LOOP_SPECS["loop"], ConditionNode),
    # llm / question_classifier
    **{lid: (lspec, LLMNode) for lid, lspec in LLM_SPECS.items()},
}


# Layer 2: PREFIX_REGISTRY — prefix -> factory function
def _create_dynamic_code(node_id: str, **overrides: Any) -> CodeNode:
    """Create a dynamic code node (code_ prefix); input/output vars must be declared."""
    input_vars = overrides.get("input_vars")
    output_vars = overrides.get("output_vars")
    if not input_vars or not output_vars:
        raise ValueError(
            f"Dynamic code node '{node_id}' must explicitly specify input_vars and output_vars, "
            f"to prevent unconstrained expansion of the node space."
        )
    node = CodeNode.create(
        node_id=node_id,
        label=overrides.pop("label", node_id),
        description=overrides.pop("description", ""),
        code=overrides.pop("code", ""),
        language=overrides.pop("language", "python3"),
        input_vars=overrides.pop("input_vars", None),
        output_vars=overrides.pop("output_vars", None),
    )
    node.data["executor_kind"] = "code"
    node.data["node_role"] = "custom"
    return node


PREFIX_REGISTRY: Dict[str, Callable] = {
    "code_": _create_dynamic_code,
}


def create_llm_node(
    spec_id: str,
    llm_specs_override: Optional[Dict[str, Dict[str, Any]]] = None,
    preset: Optional[str] = None,
    **overrides: Any,
) -> LLMNode:
    """
    Create an LLM node.

    Args:
        spec_id:   node ID (usually "llm" or "question_classifier").
        llm_specs_override: externally provided spec overrides (e.g. MCTS dynamic generation).
        preset:    optional; load a preset prompt template from LLM_PROMPT_PRESETS
                   (such as "reasoner", "extractor").
        **overrides: other spec field overrides.
    """
    spec = dict(LLM_SPECS.get(spec_id, {}))
    if preset and preset in LLM_PROMPT_PRESETS:
        spec.update(LLM_PROMPT_PRESETS[preset])
    spec["node_id"] = spec_id
    if llm_specs_override and spec_id in llm_specs_override:
        spec.update(llm_specs_override[spec_id])
    spec.update(overrides)
    node = LLMNode.create_from_spec(spec)
    ek = spec.get("executor_kind", "llm")
    nr = spec.get("node_role") or PRESET_TO_ROLE.get(preset or "", "custom")
    node.data["executor_kind"] = ek
    node.data["node_role"] = nr
    return node


def create_node(
    node_id: str,
    llm_specs_override: Optional[Dict[str, Dict[str, Any]]] = None,
    condition_specs_override: Optional[Dict[str, Dict[str, Any]]] = None,
    preset: Optional[str] = None,
    **overrides: Any,
):
    """
    Create the corresponding node based on node_id (registry-driven).

    Routing priority:
      NODE_REGISTRY → PREFIX_REGISTRY
      → dynamic LLM fallback → dynamic condition fallback → raises

    Args:
        node_id:   node ID.
        llm_specs_override: LLM spec overrides (used for MCTS dynamic nodes).
        condition_specs_override: condition node spec overrides.
        preset:    LLM-node specific; load a preset from LLM_PROMPT_PRESETS.
        **overrides: other override fields.
    """
    if node_id in NODE_REGISTRY:
        spec, cls = NODE_REGISTRY[node_id]

        if cls is StartNode:
            node = StartNode.create()
            node.data["executor_kind"] = "boundary"
            node.data["node_role"] = "start"
            return node
        if cls is EndNode:
            node = EndNode.create()
            node.data["executor_kind"] = "boundary"
            node.data["node_role"] = "end"
            return node

        if cls is LLMNode:
            return create_llm_node(
                node_id,
                llm_specs_override=llm_specs_override,
                preset=preset,
                **overrides,
            )

        # ConditionNode (if_else / loop) uses .create() rather than .create_from_spec().
        if cls is ConditionNode:
            merged = dict(spec)
            merged.update(overrides)
            node = ConditionNode.create(
                node_id=node_id,
                label=merged.get("label", node_id),
                condition_expr=merged.get("condition_expr", "true"),
                condition_description=merged.get("description", ""),
                description=merged.get("description", ""),
                true_label=merged.get("true_label", "yes"),
                false_label=merged.get("false_label", "no"),
                input_vars=merged.get("input_vars"),
            )
            node.data["executor_kind"] = merged.get("executor_kind", "control")
            node.data["node_role"] = merged.get("node_role", "if_else")
            return node

        # Generic path (ToolNode / CodeNode / TemplateNode / VariableAggregatorNode).
        merged = dict(spec)
        merged.update(overrides)
        node = cls.create_from_spec(merged)
        node.data["executor_kind"] = merged.get("executor_kind", "") or "llm"
        node.data["node_role"] = merged.get("node_role", "") or "custom"
        return node

    if node_id in TOOL_SPECS:
        merged = dict(TOOL_SPECS[node_id])
        merged.update(overrides)
        node = ToolNode.create_from_spec(merged)
        node.data["executor_kind"] = merged.get("executor_kind", "tool")
        node.data["node_role"] = merged.get("node_role", "custom")
        return node

    for prefix, factory in PREFIX_REGISTRY.items():
        if node_id.startswith(prefix):
            return factory(node_id, **overrides)

    # Dynamic LLM node (MCTS-generated, not among the predefined specs).
    if llm_specs_override and node_id in llm_specs_override:
        return create_llm_node(
            node_id,
            llm_specs_override=llm_specs_override,
            preset=preset,
            **overrides,
        )

    if condition_specs_override and node_id in condition_specs_override:
        spec = condition_specs_override[node_id]
        node = ConditionNode.create(
            node_id=node_id,
            label=spec.get("label", node_id),
            condition_expr=spec.get("condition_expr", "true"),
            condition_description=spec.get("condition_description", ""),
            description=spec.get("description", ""),
            true_label=spec.get("true_label", "yes"),
            false_label=spec.get("false_label", "no"),
            input_vars=spec.get("input_vars"),
        )
        node.data["executor_kind"] = spec.get("executor_kind", "control")
        node.data["node_role"] = spec.get("node_role", "if_else")
        return node

    raise ValueError(f"Unknown node id: {node_id}")


__all__ = [
    "get_addable_chain_nodes",
    "get_initial_tool_set",
    "NODE_REGISTRY",
    "PREFIX_REGISTRY",
    "LLM_SPECS",
    "LLM_PROMPT_PRESETS",
    "TOOL_SPECS",
    "CODE_SPECS",
    "TEMPLATE_SPECS",
    "IF_ELSE_SPECS",
    "AGGREGATOR_SPECS",
    "LOOP_SPECS",
    "ANSWER_SPECS",
    "create_node",
    "create_llm_node",
]
