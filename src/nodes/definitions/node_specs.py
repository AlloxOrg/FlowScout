"""Specs for non-LLM / non-Tool nodes: code, template, if_else, variable_aggregator, loop, answer."""
from __future__ import annotations

from typing import Any, Dict


CODE_SPECS: Dict[str, Dict[str, Any]] = {
    # Generic compute node: pure transform, no external API. Default body is a pass-through;
    # the LLM generates the concrete body per task during MCTS expansion.
    "code_compute": {
        "node_id": "code_compute",
        "executor_kind": "code",
        "node_role": "custom",
        "label": "Compute",
        "description": (
            "Pure arithmetic / logic transform node. Define a main(...) function "
            "that derives values from upstream outputs without calling any external "
            "API. The concrete code body is generated per task during expansion."
        ),
        "language": "python3",
        "code": "def main(value=None):\n    return {'result': value}\n",
        "input_vars": ["value"],
        "output_vars": ["result"],
    },
}


TEMPLATE_SPECS: Dict[str, Dict[str, Any]] = {
    "template": {
        "node_id": "template",
        "executor_kind": "template",
        "node_role": "custom",
        "label": "Template Formatter",
        "description": (
            "Format and combine upstream variables using a Jinja2 template. "
            "Suitable for Markdown/JSON structured output and lightweight field assembly."
        ),
        "input_vars": ["content", "template_str"],
        "output_vars": ["formatted"],
    },
}


IF_ELSE_SPECS: Dict[str, Dict[str, Any]] = {
    "if_else": {
        "node_id": "if_else",
        "executor_kind": "control",
        "node_role": "if_else",
        "label": "Conditional Branch",
        "description": (
            "Branch on explicit variable conditions to choose an IF / ELIF / ELSE path. "
            "Suitable for budget-threshold checks, candidate-count checks, and "
            "status-flag routing."
        ),
        "input_vars": ["condition_var"],
        "conditions": [],          # filled in from config at runtime
        "true_label": "yes",
        "false_label": "no",
    },
}


AGGREGATOR_SPECS: Dict[str, Dict[str, Any]] = {
    "variable_aggregator": {
        "node_id": "variable_aggregator",
        "executor_kind": "control",
        "node_role": "aggregator",
        "label": "Variable Aggregator",
        "description": (
            "Merge same-typed variables coming from conditional branches or different "
            "parallel paths into a single variable referenceable by downstream nodes."
        ),
        "input_vars": [],          # populated at runtime from actual branch outputs
        "output_var": "aggregated",
    },
}


LOOP_SPECS: Dict[str, Dict[str, Any]] = {
    "loop": {
        "node_id": "loop",
        "executor_kind": "control",
        "node_role": "loop",
        "label": "Loop",
        "description": (
            "Iteratively execute an inner sub-flow (e.g. generate → judge → revise). "
            "Combine with if_else, llm, and variable_assigner to build a converging loop."
        ),
    },
}


ANSWER_SPECS: Dict[str, Dict[str, Any]] = {
    "answer": {
        "node_id": "answer",
        "executor_kind": "llm",
        "node_role": "answer",
        "label": "Final Answer",
        "description": (
            "User-facing final-answer formatter: rewrite the integrated upstream result into "
            "a clear, well-structured answer for the user. Presentation only — never alters facts."
        ),
        "prompt_template": (
            "Rewrite the following integrated result into the final answer shown to the user.\n\n"
            "Integrated result:\n{{synthesized}}\n\n"
            "Produce a clear, directly readable, well-structured answer. Output the answer only — "
            "no preamble, no meta commentary."
        ),
        "input_vars": ["synthesized"],
        "output_vars": ["formatted_answer"],
        "system_prompt": (
            "You format an already-correct integrated result into a polished, user-facing final "
            "answer. Only reorganize, clarify, and improve readability. NEVER add, remove, recompute, "
            "relabel, or alter any factual value, number, name, date, or claim — every concrete value "
            "must come verbatim from the input. If the input states something could not be found, "
            "preserve that statement. Do not introduce information that is not in the input."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 1200,
    },
}
