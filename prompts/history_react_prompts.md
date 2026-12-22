# History-based ReAct Prompts

[ReAct prompts](react_prompts.md) · [Baseline runners](../baselines/README.md)

## FlowScout ToolBench runner

`python scripts/run_baseline.py history-react` uses the [same ReAct implementation](../src/baselines/react.py) as `react`, with an additional user message containing retrieved historical demonstrations. Its system prompt, current-query/API message, action and observation format, rejection message, final-answer prompt, and execution defaults are documented in [ReAct Prompts](react_prompts.md).

### History selection

The runner retrieves up to **three demonstrations from the domain's Opt split** using BM25 over query text, with `k1 = 1.5` and `b = 0.75`. Query normalization applies Unicode NFKC normalization, case folding, and whitespace normalization; retrieval tokenizes the result into lowercase alphanumeric terms. Records with the same normalized query as the current task are excluded, and ties preserve the source-record order.

The history pool remains Opt for both seen- and unseen-tool evaluation. Each selected demonstration contributes its historical query, ordered validated tool invocations, and reference answer. The current test task's reference trace and answer are reserved for evaluation.

### Historical-demonstration message

This `user` message follows the shared system prompt and precedes the current-query/API message. Its literal prefix is:

```text
Historical demonstrations (not the current task):
```

The prefix is followed by the selected demonstrations serialized as a JSON array. The schematic example below shows one array item; runtime values come from the selected Opt record:

```json
[
  {
    "query": "<historical query>",
    "validated_calls": [
      {
        "tool_name": "<historical tool>",
        "api_name": "<historical API>",
        "params": {"<argument name>": "<argument value>"}
      }
    ],
    "reference_answer": "<historical reference answer>"
  }
]
```

`validated_calls` preserves invocation order, repeated calls, and argument values and types. Its fields are extracted by `reference_trace`; `reference_answer` retains the value returned by the corresponding record accessor. The current runner serializes the full selected demonstrations without a separate history-size cap.

The resulting message order is:

1. Shared ReAct system prompt.
2. Retrieved historical demonstrations as one user message.
3. Current query and allowed API shortlist as one user message.
4. Assistant actions followed by tool observations or action-rejection messages.
5. A final-answer instruction if the turn budget is exhausted.

Historical examples provide context for choosing actions. The current task's API shortlist determines the allowed calls, and tool observations are supplied by the current run.

## Copied WorkflowGeneration implementation

The source copy under [baselines/react_with_history](../baselines/react_with_history/README.md) has its own prompt protocol. It uses `Thought` / `Action` / `Finish` replies and historical API-label annotations. The literal prompts below are from [_prompt](../baselines/react_with_history/history_agent.py) and [history_context](../baselines/react_with_history/history_cv.py). The unified `history-react` command uses the JSON protocol described above.

### System prompt

The following is the source prompt with the default `steps = 6`:

```text
You are a tool-using ReAct agent. Solve the current request using only the listed APIs. Training history below is GT PROXY ANNOTATION, not real execution observations: tool names/order are labels and contain no verified parameters, results, or failures. Use historical examples only as hints. Never claim they are observations for this request. Only actual tool responses produced during this run are evidence. History cannot add tools to the current allowed shortlist.

Reply with exactly one of:
Thought: <brief reasoning>
Action: {"tool_name":"<exact allowed tool>","api_name":"<exact allowed API>","params":{...}}
or Thought: <brief reasoning>
Finish: <complete answer from actual observations>.
Fill required arguments from the current request; do not invent results. You have at most 6 action/reasoning turns plus one final answer call.
```

### User message and history header

The source assembles one `user` message using this structure; bracketed placeholders stand for its runtime arguments:

```text
Historical GT proxy annotations (reference only; NOT observations):
<historical_gt_proxy>
<history context>
</historical_gt_proxy>

Current user query:
<current query>

Allowed APIs for THIS run:
<formatted allowed API shortlist>
```

The history context begins with this literal instruction:

```text
Training-only API annotations, not execution logs. They contain no observations, parameter values, verified call order, or final answers. Use them as hints; call only currently available APIs and infer parameters from the current request.
```

It then contains one JSON object per retrieved case, including `training_query_id`, `query`, and `annotated_apis`, with optional API descriptions in `api_notes`. This source-copy protocol retrieves three Opt examples and caps the history context at **3,000 UTF-8 bytes**. It shortens query text and omits excess API annotations when needed, recording `omitted_api_count` while preserving complete API identifiers.

### Observations and protocol feedback

Actual tool results are returned as user messages with this structure:

```text
Observation: <formatted tool result>
```

An invalid tool/API pair or parameter container receives:

```text
Protocol feedback (NO tool was called): action must use an exact allowed (tool_name, api_name) pair and an object params. Historical annotations do not expand the allowed list.
```

An unrecognized reply format receives:

```text
Protocol feedback (NO tool was called): return one Action: {...} or Finish: <answer>.
```

### Final-answer prompt

When the action-turn limit is reached or the remaining completion budget requires a final call, the source appends:

```text
No more tool actions are allowed. Now output Finish: <final answer> based only on the actual observations collected in this run. State plainly what could not be retrieved.
```

The copied implementation's runtime requirements and commands are described in its [original README](../baselines/react_with_history/README.md).
