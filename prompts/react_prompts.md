# ReAct Prompts

[History-based ReAct prompts](history_react_prompts.md) · [Baseline runners](../baselines/README.md)

These are the prompts assembled by the ToolBench ReAct runner, `python scripts/run_baseline.py react`. The implementation is [ReAct.run](../src/baselines/react.py); this file documents its prompt text and message sequence. The runner constructs the messages in Python.

## System prompt

The following text is sent as the first `system` message. History-based ReAct uses the same system prompt.

```text
Solve the query by alternating tool actions and observations. Return JSON only: {"action":{"tool_name":"...","api_name":"...","params":{...}}} or {"final_answer":"..."}. Choose only documented APIs; never invent observations.
```

## Current query and available tools

The next `user` message is a JSON object containing the current query and the allowed API shortlist. The structure below uses angle-bracket placeholders for runtime values:

```text
{"query": <current query as a JSON string>, "available_tools": <API documentation as a JSON array>}
```

Each API entry contains `tool_name`, `api_name`, `api_description`, `required_parameters`, and `optional_parameters`, taken from the selected domain's API catalog. The environment first restricts the catalog to the requested seen- or unseen-tool split. The runner ranks those entries by token overlap with the query and supplies up to **20 APIs**. The model must select a `(tool_name, api_name)` pair from this shortlist.

ReAct receives the current query and tool documentation. History-based ReAct inserts its [historical-demonstration message](history_react_prompts.md#historical-demonstration-message) before this current-task message.

## Action and observation messages

An assistant reply requests one tool invocation or supplies a final answer:

```json
{"action":{"tool_name":"<allowed tool>","api_name":"<allowed API>","params":{"<argument name>":"<argument value>"}}}
```

```json
{"final_answer":"<answer to the current query>"}
```

The argument names, values, and JSON types must match the selected API. Each parsed reply is appended as an `assistant` message. For an allowed action, the environment performs exact local response replay, and the next `user` message contains:

```text
Tool observation: <invocation result as JSON>
```

The invocation result includes `tool_name`, `api_name`, `params`, and `result`. A successful replay records its response; an unmatched invocation reports `exact_cache_miss`. These returned values become the observations available to later turns.

An action outside the shortlist receives this exact `user` message and consumes a turn:

```text
Action rejected: choose a tool/API from the allowed shortlist.
```

The runner requires a JSON object in each model reply. Malformed JSON raises an error during parsing.

## Final-answer prompt

If the model has not returned `final_answer` within the action budget, the runner appends this `user` message and makes one final model call:

```text
Action budget exhausted. Return JSON final_answer using only the observed results.
```

## Default settings

The shared defaults for `react` and `history-react` are **GPT-4o-mini**, temperature **0**, at most **6 turns**, and **700 output tokens per model call**. A final-answer call is added only when the loop exhausts its turn budget. `--workflow-llm`, `--temperature`, and `--max-steps` override the corresponding defaults. The CLI uses a 20-API shortlist for both methods.

The entry point and tool-observation contract are documented in [scripts/run_baseline.py](../scripts/run_baseline.py) and [ToolEnvironment](../src/baselines/common.py). The benchmark-specific prompts distributed with the upstream ReAct project remain in [baselines/ReAct/prompts](../baselines/ReAct/prompts).
