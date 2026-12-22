# Workflow Optimizer Prompts

[Node prompts](llm_node_prompts.md) · [All-Agent prompts](all_agent_prompts.md) · [MCTS implementation](../src/optimizer/mcts.py)

FlowScout uses one optimizer implementation, `MCTS` in `src/optimizer/mcts.py`. The CLI entry is `python main.py <opt.jsonl> -m optimize --dev-file <dev.jsonl>`; pipeline runs call this same entry.

## Search and refinement

Each iteration selects a candidate using its accumulated Opt reward and the cosine-annealed exploration coefficient, then asks for a complete refinement plan. A plan contains 1–32 ordered edits applied as one candidate. The executor evaluates that candidate on Opt and Dev: Opt supplies mutation feedback and backpropagated rewards, while Dev selects the saved workflow and controls early stopping.

Each tree node has at most three children. Invalid or duplicate plans are returned with validation errors for up to three total proposal attempts. `--search-algorithm beam` uses a width-three beam; `none` evaluates only the initial workflow; `--no-miner` starts from a planner/synthesizer skeleton. These ablations share the same execution and evaluation pipeline.

## System prompt

Source: [src/optimizer/refinement_plan.py](../src/optimizer/refinement_plan.py#L171)

```text
You refine tool-integrated workflow graphs from execution feedback. Return ONLY JSON {"reason":"...","edits":[...]} with 1–8 focused edits.
Never return the entire workflow, template table, or unchanged configurations.
Keep the reason short and include only changed config fields. Supported edits:
{"op":"add_node","id":"new_id","template":"reasoner|extractor|verifier|llm|tool_retrieval|if_else|variable_aggregator","config":{...}}
{"op":"replace_node","id":"existing_id","template":"...","config":{...}}
{"op":"update_node","id":"existing_id","config":{"system_prompt":"...","prompt_template":"..."}}
{"op":"remove_node","id":"..."}
{"op":"add_edge","source":"...","target":"...","kind":"normal|branch|parallel|loop","route":"..."}
{"op":"remove_edge","source":"...","target":"..."}
{"op":"set_control_block","id":"...","block":{"kind":"retry|parallel|conditional|multi_branch", ...}}
{"op":"remove_control_block","id":"..."}
Apply edits in order as ONE candidate. Keep boundary nodes, a query-to-answer path,
and valid control blocks. Tool nodes use tool_retrieval, never fixed provider IDs.
Prompts must generalize, not copy historical answers. Preserve input_vars/output_vars contracts.
Existing nodes must keep their input_vars and output_vars exactly, including tool_result.
For tool_retrieval nodes refine capability_hint; system_prompt/prompt_template are LLM-only fields.
Retry loops require a retry control block with positive max_retries; all other edges are acyclic.
The workflow may use shared_node_configs_v1: nodes[id] references node_templates.
Copy that template, shallow-merge the node's config overrides, remove any listed
remove_config_keys, and apply other node overrides. The node name defaults to id.
Edges are [source,target,kind?,route?,meta?], with defaults normal, empty route, {}.
All nodes, control blocks, configurations and edges are present. Edit the original
node IDs using the schema above; never edit the shared template table itself.
Shared keys such as n0 or n7 are serialization references, NOT edit template names.
For add_node/replace_node use a named edit template from the list above.
```

## User payload

The host serializes the following JSON structure. The angle-bracket values below describe runtime objects; they are not literal instructions. Validation/test feedback is excluded from this payload.

```json
{
  "workflow": "<current WFGraph object>",
  "optimization_feedback": {
    "metrics": "<runtime value or null>",
    "optimization_examples": "<runtime value or null>",
    "failure_summary": "<runtime value or null>",
    "sample_fail_reasons": "<runtime value or null>"
  },
  "previous_invalid_plans": [
    "<prior validation errors; empty on first attempt>"
  ]
}
```

## Generated node prompts

A plan may insert or replace a node from the [node template library](llm_node_prompts.md), or update its `system_prompt`, `prompt_template`, inputs and outputs. The resulting node configuration is saved with the workflow. Prompt edits must preserve the variable contract and generalize beyond individual historical answers.
