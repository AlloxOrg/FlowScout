"""LLM node specifications.

All LLM nodes use executor_kind="llm"; behavior differs by node_role + prompt config.
LLM_SPECS: directly usable specs (question_classifier, llm).
LLM_PROMPT_PRESETS: preset prompt templates, e.g. create_node("llm", preset="reasoner").
"""
from __future__ import annotations

import os
from typing import Any, Dict


# Strict grounding (env-gated, default off): adds an explicit per-request grounding
# procedure to the synthesizer because base anti-fabrication wording alone was violated
# (e.g. fabricating a Venice plan over a New-York tool payload). TOOLBENCH_STRICT_GROUNDING=1.
_STRICT_GROUNDING = os.getenv("TOOLBENCH_STRICT_GROUNDING", "0") != "0"

_SYNTH_SYS_BASE = (
    "You are an integration specialist. Merge diverse information sources "
    "into a consistent, well-structured output. Base every concrete value only on "
    "the actual inputs and quote it exactly — never invent, recompute, or relabel. "
    "Include only what answers the request; if some input does not correspond to "
    "anything asked for, leave it out, and never present data of one kind as the "
    "answer to a different sub-question. For any requested item with no matching "
    "data, say briefly it could not be found instead of substituting unrelated data."
)

_SYNTH_SYS_STRICT = _SYNTH_SYS_BASE + (
    " Work through the request one item at a time: for EACH thing the user asked "
    "for, locate the single input that literally contains its value and use that "
    "value; if no input contains it, state plainly that it could not be found. "
    "Never fill a gap from prior knowledge, and never repurpose an input retrieved "
    "about one topic (a different city, an unrelated service or program) as the "
    "answer to another. A confidently-worded but unsupported value is worse than an "
    "explicit 'not found'."
)

_SYNTH_SYS = _SYNTH_SYS_STRICT if _STRICT_GROUNDING else _SYNTH_SYS_BASE


# question_classifier vs llm: classifier has multiple branch exits, must hit a candidate
# category, and is a routing decision node; llm is a single-exit free-form processing node.
LLM_SPECS: Dict[str, Dict[str, Any]] = {
    "question_classifier": {
        "executor_kind": "llm",
        "node_role": "classifier",
        "label": "Question Classifier",
        "description": (
            "Classify user input by semantic intent and route to the appropriate branch. "
            "This is an LLM-based routing node rather than a general-purpose generation node."
        ),
        "prompt_template": (
            "Analyze the following user request and classify its primary intent.\n\n"
            "User request: {{query}}\n\n"
            "Candidate intent categories (must choose exactly one): {{intent_categories}}\n\n"
            "Rules:\n"
            "1. The returned intent must be exactly one item from intent_categories.\n"
            "2. Do not invent a new category.\n"
            "3. If uncertain, choose the closest valid category.\n"
            "4. Return JSON only.\n\n"
            "Return JSON:\n"
            "{\"intent\": \"<one_of_intent_categories>\", "
            "\"confidence\": <0.0-1.0>, "
            "\"reason\": \"<brief explanation>\"}"
        ),
        "input_vars": ["query", "intent_categories"],
        "output_vars": ["intent", "confidence", "reason"],
        "system_prompt": (
            "You are an intent recognition expert. Classify requests into predefined "
            "categories accurately and return valid JSON only."
        ),
        "response_format": "json",
        "route_output_var": "intent",
        "temperature": 0.0,
        "max_tokens": 200,
    },

    "llm": {
        "executor_kind": "llm",
        "node_role": "custom",
        "label": "LLM",
        "description": (
            "General-purpose LLM execution node. Specific behavior is determined by "
            "system_prompt, prompt_template, and optional preset configuration."
        ),
        "prompt_template": "{{prompt}}",
        "input_vars": ["prompt"],
        "output_vars": ["output"],
        "system_prompt": (
            "You are a helpful assistant. Follow the provided instructions carefully."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 2000,
    },
}


LLM_PROMPT_PRESETS: Dict[str, Dict[str, Any]] = {
    "task_splitter": {
        "node_role": "task_splitter",
        "label": "Task Splitter",
        "description": "Map the request to the minimal set of distinct tool/API data needs.",
        "prompt_template": (
            "Decompose the user's request into the MINIMAL list of distinct external "
            "data needs, where each need can be satisfied by a SINGLE tool/API call.\n\n"
            "User request: {{query}}\n\n"
            "Available resources: {{resources}}\n\n"
            "Rules:\n"
            "1. One subtask = one concrete data/capability that a single API returns. "
            "Include the key identifiers/parameters from the request "
            "(e.g. \"Get market data for coin id 90: price, volume, base/quote currency\").\n"
            "2. Describe WHAT data to fetch. Do NOT emit setup/meta steps such as "
            "obtaining API keys, choosing/researching a provider, verifying credentials, "
            "extracting/formatting fields, or summarizing.\n"
            "3. Merge parts answerable by the same single API into ONE subtask; put parts "
            "needing different tools into SEPARATE subtasks. A 'list of X' and the "
            "'details/facilities of X' are different APIs -> separate subtasks.\n"
            "4. Use the fewest subtasks that fully cover the request. Order by dependency, "
            "and put any subtask that composes/plans/builds on retrieved data (e.g. an "
            "itinerary or summary) LAST, after the pure data-retrieval subtasks.\n"
            "5. Return JSON only.\n\n"
            "Return JSON:\n"
            "{\"subtasks\": [{\"id\": 1, \"description\": \"<data/capability to fetch + key params>\", \"depends_on\": []}]}"
        ),
        "input_vars": ["query", "resources"],
        "output_vars": ["subtasks"],
        "system_prompt": (
            "You are a tool-use planner. Map a user request to the minimal set of "
            "distinct API/tool calls needed to fulfill it. Each subtask must correspond "
            "to one retrievable tool capability (the data to fetch and its key "
            "parameters), never a setup, research, or post-processing step."
        ),
        "response_format": "json",
        "temperature": 0.0,
        "max_tokens": 1000,
    },

    "extractor": {
        "node_role": "extractor",
        "label": "Extractor",
        "description": "Extract structured fields from unstructured text.",
        "prompt_template": (
            "Extract the specified fields from the following text.\n\n"
            "Text: {{text}}\n\n"
            "Fields to extract: {{fields}}\n\n"
            "Rules:\n"
            "1. Return JSON only.\n"
            "2. Use null for missing fields.\n"
            "3. Do not add extra fields.\n"
        ),
        "input_vars": ["text", "fields"],
        "output_vars": ["extracted"],
        "system_prompt": (
            "You are a precise information extraction engine. Extract only the "
            "requested fields and return valid JSON."
        ),
        "response_format": "json",
        "temperature": 0.0,
        "max_tokens": 800,
    },

    "reasoner": {
        "node_role": "reasoner",
        "label": "Reasoner",
        "description": (
            "Perform multi-step reasoning and return a concise reasoning summary plus conclusion."
        ),
        "prompt_template": (
            "Solve the following problem carefully.\n\n"
            "Problem: {{problem}}\n\n"
            "Context: {{context}}\n\n"
            "Provide a concise reasoning summary followed by the final conclusion.\n"
            "Do not expose unnecessary internal deliberation.\n"
            "Return JSON only.\n\n"
            "Return JSON:\n"
            "{\"reasoning_summary\": [\"step 1 summary\", \"step 2 summary\"], "
            "\"conclusion\": \"...\"}"
        ),
        "input_vars": ["problem", "context"],
        "output_vars": ["reasoning_summary", "conclusion"],
        "system_prompt": (
            "You are a rigorous reasoner. Produce reliable reasoning results and a concise, "
            "structured summary of the key steps."
        ),
        "response_format": "json",
        "temperature": 0.0,
        "max_tokens": 1200,
    },

    "generator": {
        "node_role": "generator",
        "label": "Generator",
        "description": "Generate natural language content based on context and instructions.",
        "prompt_template": (
            "Generate content based on the following context and requirements.\n\n"
            "Context: {{context}}\n\n"
            "Requirements: {{instruction}}\n\n"
            "Style / tone: {{style}}"
        ),
        "input_vars": ["context", "instruction", "style"],
        "output_vars": ["output"],
        "system_prompt": (
            "You are a skilled content writer. Generate fluent, relevant, and "
            "instruction-aligned natural language content. Base every concrete value only "
            "on the actual context and quote it exactly — never invent, recompute, or "
            "relabel. Include only what answers the request, and for any requested item "
            "with no supporting data, say briefly it could not be found rather than "
            "substituting unrelated data."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 2000,
    },

    "summarizer": {
        "node_role": "summarizer",
        "label": "Summarizer",
        "description": "Compress long text and preserve the most important information.",
        "prompt_template": (
            "Summarize the following content concisely while retaining key information.\n\n"
            "Content:\n{{content}}\n\n"
            "Target length: {{target_length}}\n\n"
            "Return a plain-text summary."
        ),
        "input_vars": ["content", "target_length"],
        "output_vars": ["summary"],
        "system_prompt": (
            "You are a summarization expert. Produce concise and accurate summaries."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 800,
    },

    "synthesizer": {
        "node_role": "synthesizer",
        "label": "Synthesizer",
        "description": "Combine heterogeneous inputs into one coherent result.",
        "prompt_template": (
            "Combine the following heterogeneous inputs into a single coherent output.\n\n"
            "Inputs:\n{{inputs}}\n\n"
            "Integration goal: {{goal}}\n\n"
            "Ensure consistency, resolve conflicts, and return a unified result."
        ),
        "input_vars": ["inputs", "goal"],
        "output_vars": ["synthesized"],
        "system_prompt": _SYNTH_SYS,
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 1500,
    },

    "judge": {
        "node_role": "judge",
        "label": "Judge",
        "description": "Evaluate whether upstream output meets quality criteria.",
        "prompt_template": (
            "Evaluate whether the following output meets the given criteria.\n\n"
            "Output to evaluate: {{output}}\n\n"
            "Evaluation criteria: {{criteria}}\n\n"
            "Rules:\n"
            "1. verdict must be exactly 'pass' or 'fail'.\n"
            "2. score must be in [0.0, 1.0].\n"
            "3. Return JSON only.\n\n"
            "Return JSON:\n"
            "{\"verdict\": \"pass\" or \"fail\", "
            "\"score\": <0.0-1.0>, "
            "\"issues\": [\"...\"], "
            "\"reason\": \"...\"}"
        ),
        "input_vars": ["output", "criteria"],
        "output_vars": ["verdict", "score", "issues", "reason"],
        "system_prompt": (
            "You are an objective quality evaluator. Apply the given criteria strictly "
            "and return a structured verdict."
        ),
        "response_format": "json",
        "temperature": 0.0,
        "max_tokens": 600,
    },

    "refiner": {
        "node_role": "refiner",
        "label": "Refiner",
        "description": "Revise and improve an existing result based on feedback.",
        "prompt_template": (
            "Improve the following result based on the provided feedback.\n\n"
            "Original result: {{original}}\n\n"
            "Feedback / issues: {{feedback}}\n\n"
            "Constraints: {{constraints}}\n\n"
            "Return the revised result only, without explanations."
        ),
        "input_vars": ["original", "feedback", "constraints"],
        "output_vars": ["refined"],
        "system_prompt": (
            "You are a revision specialist. Apply feedback precisely to improve the "
            "original result while respecting all constraints."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 2000,
    },

    "custom": {
        "node_role": "custom",
        "label": "Custom LLM",
        "description": "General-purpose LLM node with a fully customizable prompt template.",
        "prompt_template": "{{custom_prompt}}",
        "input_vars": ["custom_prompt"],
        "output_vars": ["output"],
        "system_prompt": (
            "You are a helpful assistant. Follow the instructions in the prompt carefully. "
            "When the prompt includes tool/data outputs, base every concrete value (names, "
            "numbers, items, entities) ONLY on those outputs and quote them exactly — never "
            "substitute or supplement from your own knowledge (e.g. do not replace the items a "
            "tool returned with ones you think are more relevant). For any requested item not "
            "present in the outputs, say briefly it could not be found rather than inventing it."
        ),
        "response_format": "text",
        "temperature": 0.0,
        "max_tokens": 2000,
    },
}