# FlowScout with three GPT agents

This experiment gives each FlowScout module a distinct GPT-backed role:

1. `WorkflowMinerAgent` reads optimization-only task/API history and proposes the
   initial abstract `WFGraph` coordination skeleton.
2. `WorkflowExecutorAgent` chooses one currently ready graph node at every runtime
   step. The shared `WorkflowExecutor` then runs that node; tool retrieval still uses
   the shared ToolBench integration to select concrete APIs, generate arguments, and
   execute calls. The agent's node choices are recorded in prediction artifacts.
3. `WorkflowOptimizerAgent` revises the graph from development execution feedback.
   The best development-scoring graph is frozen before seen-query and unseen-tool tests.

All three agents use the repository LLM client with `gpt-4o` by default. Calls,
responses, and errors are saved under each run's `agents/` directory. Runtime
ground-truth fields are stripped by the existing evaluator before workflow execution.

Run one domain:

```bash
python -m src.experiments.flowscout_agents.run_baseline \
  --domain Finance \
  --out-dir outputs/ab_test/flowscout_three_agents_finance \
  --model gpt-4o --rounds 30 --dev-limit 10
```

For a prompt smoke run, cap the mining history and dev examples, then skip test splits:

```bash
python -m src.experiments.flowscout_agents.run_baseline \
  --domain Finance --out-dir outputs/ab_test/flowscout_three_agents_smoke \
  --model gpt-4o --miner-record-limit 8 --rounds 1 --dev-limit 2 --skip-tests
```

The Executor Agent is called at every graph scheduling step, including when only one
node is ready. This makes the executor role explicit and auditable, with additional
GPT-4o latency and token cost per executed node.
