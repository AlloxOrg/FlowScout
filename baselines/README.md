# Baseline runners

These entry points run five baselines with the same ToolBench environment and
evaluation. All input splits must include reference answers and recorded traces.
The bundled domain splits contain 2,611 reference records and use the exact
response snapshot by default. Use an empty output directory for each run.

Install the repository-root `requirements.txt` for all five runners. It includes
the AFlow ToolBench adapter's dependencies and applies the exact transitive pins
in `requirements.lock`. The vendored projects' own requirements files describe
their upstream environments; do not install them over the FlowScout environment.

| Baseline | Entry point | Provenance / explicit choices |
|---|---|---|
| ReAct | `scripts/run_baseline.py react` | JSON action/observation adapter; source-derived six turns, 20-API shortlist, one final synthesis call, 700 output tokens per call. |
| History-based ReAct | `scripts/run_baseline.py history-react` | Top-3 Opt demonstrations with source-derived BM25 and normalized exact-query exclusion. Uses actual reference records instead of the source's API-label proxies. |
| PM4Py | `scripts/run_baseline.py pm4py` | Installed PM4Py inductive miner, concrete activities, reconstructed executor. Required arguments come from explicit `name=value` / `name: value` query fields or documented defaults; XOR uses lexical relevance, AND serializes, loops retry on errors up to three attempts. No LLM planning or fabricated result. These policies were not recovered from the original experiment. |
| AFlow | `baselines/AFlow/run_toolbench.py` | Vendored optimizer unchanged; new ToolBench I/O, reference-aware judge, seed workflow and Dev selector. LLM-only workflows; TC is null. |
| All-Agent | `scripts/run_baseline.py all-agent` | Default `workflowgeneration` backend adapts recovered WFGraph role-agent prompts, current compiled runtime and Opt-only feedback. Optional `simple` DAG backend and external bridge. Recovered source uses GPT, not Codex. |

The [ReAct prompt documentation](../prompts/react_prompts.md) covers the shared
system instruction and action/observation loop. The [History-based ReAct prompt documentation](../prompts/history_react_prompts.md)
covers retrieved demonstrations and the separate prompt protocol of the
copied WorkflowGeneration implementation. Full copies are also available beside
the baseline sources: [ReAct/prompts.md](ReAct/prompts.md) and
[react_with_history/prompts.md](react_with_history/prompts.md).

All-Agent's Miner, Executor, Optimizer, evidence-summary, optional simple-backend,
and bridge instructions are collected in [All_agent/prompts.md](All_agent/prompts.md).
The unified runner reads the [central All-Agent prompt file](../prompts/all_agent_prompts.md).

## Original WorkflowGeneration implementations

The original implementations are also included as source copies:

| Method | Copied implementation | Original directory in WorkflowGeneration |
|---|---|---|
| All-Agent (three roles) | [All_agent/](All_agent/README.md), especially [agents.py](All_agent/agents.py) and [run_baseline.py](All_agent/run_baseline.py) | `src/experiments/flowscout_agents/` |
| History-based ReAct | [react_with_history/](react_with_history/README.md), including the [history agent](react_with_history/history_agent.py), [BM25 retrieval/coordinator](react_with_history/history_cv.py), and [worker](react_with_history/history_cv_worker.py) | `baselines/react_with_history/` |

Both copies preserve the source files and original READMEs byte-for-byte from
WorkflowGeneration.
The three-role All-Agent implementation
uses `WorkflowMinerAgent`, `WorkflowExecutorAgent`, and `WorkflowOptimizerAgent`;
its original shared helpers live in WorkflowGeneration's `baselines/all_agent/`.

The commands inside the copied READMEs use the original WorkflowGeneration
runtime and directory layout. Full runs require its data, model configuration, and, for history CV,
its frozen selection/history manifests. Their original scoring and feedback
policies are preserved. For the datasets and evaluation protocol bundled with
this repository, use the unified `scripts/run_baseline.py` commands below.

## Run with the current FlowScout environment

Commands below invoke model APIs, including the judge for PM4Py. Default
execution/optimization/judge models are GPT-4o-mini / GPT-4o / GPT-5.4.

```bash
python scripts/run_baseline.py react --data data/domain_split/Finance --out outputs/react
python scripts/run_baseline.py history-react --data data/domain_split/Finance --out outputs/history_react
python scripts/run_baseline.py pm4py --data data/domain_split/Finance --out outputs/pm4py
# Optional recovered alpha-miner/frequent-variant execution policy:
python scripts/run_baseline.py pm4py --pm4py-policy source-alpha --data data/domain_split/Finance --out outputs/pm4py_alpha
python scripts/run_baseline.py all-agent --data data/domain_split/Finance --out outputs/all_agent --rounds 30
python baselines/AFlow/run_toolbench.py --data data/domain_split/Finance --out outputs/aflow --rounds 30
```

All-Agent and AFlow optimize on Opt and select on Dev; test references never
enter the runtime inputs. All-Agent's selector uses `(TC+ES)/2`; AFlow uses ES
because it has no real tool invocations. `--rounds 30` allows 30 optimization
iterations plus the initial workflow. AFlow retains upstream failure behavior,
so failed iterations can yield fewer candidates; `selection.json` records the
actual evaluated candidates. Runners stop on unrecoverable
model/format errors rather than inventing successful predictions.

The four tool-executing runners use the same fixed catalog and whitelist, with
exact local response replay and explicit cache misses. AFlow receives the same
documentation but generates LLM responses without invoking these tools. Its
adapter evaluates queries sequentially and records runtime excluding judging.
Judge calls and local file reads use synchronous operations inside the async
adapter.

## Frozen transfer

ReAct variants use `--side unseen` directly. All-Agent and AFlow must reuse the
selected workflow to avoid retraining for unseen tools:

```bash
python scripts/run_baseline.py all-agent --data data/domain_split/Finance \
  --workflow outputs/all_agent/optimized_workflow.json --side unseen --out outputs/all_agent_unseen
python baselines/AFlow/run_toolbench.py --data data/domain_split/Finance \
  --frozen-run outputs/aflow --side unseen --out outputs/aflow_unseen
```

For backbone replacement, use the same frozen-workflow options with
`--workflow-llm DeepSeek-V3.2` or `--workflow-llm Qwen3-32B` and a separate output
directory. Historical demonstrations remain from Opt.

## Codex CLI with GPT-4o for All-Agent

[All-Agent prompts](../prompts/all_agent_prompts.md) contains the Miner,
Executor, Optimizer, Miner summary, optional simple-backend instructions and
Codex output contract. Both backends and the bridge read this Markdown file
directly. Default role instructions are adapted from WorkflowGeneration to use
Opt feedback; per-run requests are recorded for verification.
The built-in bridge invokes an installed **real Codex CLI** using the configured
GPT-4o endpoint/key from `config.yaml`. The selected endpoint must support
streaming `/v1/responses` and structured outputs. Chat Completions support alone
does not establish compatibility. No separate `gpt-4o-codex` model is assumed.
The default transport remains `direct`; select `codex` explicitly.

```bash
# Offline: inspect CLI flags/model/key presence, without printing the key.
python scripts/codex_agent_bridge.py --check

# Optional: one small real request; this uses API credits.
python scripts/codex_agent_bridge.py --smoke-test --model gpt-4o \
  --artifact-dir outputs/codex_probe

# All three roles (and miner summaries) use GPT-4o through Codex.
python scripts/run_baseline.py all-agent \
  --data data/domain_split/Weather \
  --out outputs/all_agent_codex --agent-transport codex --codex-model gpt-4o \
  --workflow-llm gpt-4o-mini --rounds 30
```

The bundled response snapshot is selected by default. Set
`STABLETOOLBENCH_REPLAY_FILE` to override it. Cache misses still fail.

`--codex-model` controls role agents, while `--workflow-llm` controls content
generation in the default WFGraph backend; `--judge-llm` still controls evaluation.
In `simple`, the executor role itself generates content. `--optimizer-llm` is the
direct transport's optimizer model; Codex uses `--codex-model` for every role.
Repeat the Codex flags when running a frozen workflow with `--workflow` and
`--side unseen`.
Do not combine direct-transport results and Codex results under one method label.

The CLI uses a fresh temporary directory and ephemeral sessions, ignores personal
config, runs read-only, and disables shell, app, web, memory, hook and subagent
features. ToolBench calls remain in the host runtime and retain its whitelist.
Role instructions go through `model_instructions_file`. A strict JSON envelope
contains a JSON string for the variable WFGraph schema; the bridge unwraps it
before existing host validation. There is no fallback to another model or a
direct Chat Completions call. A failed CLI request aborts with diagnostics.

`out/agents/` holds adapted role requests/responses. `out/codex/` holds per-call
CLI events, stderr and metadata including version, resolved/requested models,
usage, request hash and failures; credentials are redacted. A server's actual
model identity is **not independently verified** by CLI events. Codex's sampling
temperature is recorded as null because this adapter cannot set it;
`--temperature` only affects host LLM nodes. Native CLI calls are audited here
separately from the host's in-process cost tracker.

Verified with installed CLI **0.167.0** against a local SSE fixture using a fake
key. It sent `model=gpt-4o` to `/v1/responses`, consumed the structured response,
and completed the role request. This is a protocol test, not a paid GPT-4o run.
The CLI reports missing built-in GPT-4o metadata and uses fallback metadata;
real endpoint acceptance and model quality still need the smoke test above.

Official interface references: [non-interactive Codex](https://learn.chatgpt.com/docs/non-interactive-mode),
[provider configuration](https://learn.chatgpt.com/docs/config-file/config-reference),
and [GPT-4o API model](https://developers.openai.com/api/docs/models/gpt-4o).

For another bridge, `--agent-command` accepts a quoted command and arguments,
parsed without a shell. It is mutually exclusive with `--agent-transport`.

```bash
python scripts/run_baseline.py all-agent --data data/domain_split/Finance \
  --out outputs/all_agent_custom --agent-command 'python /path/to/bridge.py'
```

Each subprocess receives one JSON object on stdin:

```json
{"role":"miner","model":"gpt-4o","instructions":"role prompt","input":{}}
```

It must return one JSON object on stdout (diagnostics belong on stderr). The
default WFGraph backend returns `{"workflow": <complete WFGraph>, "rationale": "..."}`
for miner/optimizer, and `{"next_node": "<ready node ID>"}` for executor. Its
`miner_summary` role returns a compact evidence summary; structural optimization
must cite two actual Opt query IDs in `evidence_query_ids`.

For `--all-agent-backend simple`, miner
and optimizer return `{"steps":[{"id":"...","kind":"tool|llm", "instruction":"...", "depends_on":[]}]}`.
Executor returns either `{"step_id":"...","action":{"tool_name":"...","api_name":"...","params":{}}}`
or `{"step_id":"...","output":"..."}` for a ready node. The host validates
dependencies and invokes tools.

Dataset provenance is recorded in
[`data/domain_split/`](../data/domain_split).

## Third-party sources and licenses

The root Apache-2.0 license covers FlowScout's original code. Vendored code and
third-party datasets retain the notices and licenses distributed with them.

| Component | Upstream source | Bundled license | Role in this repository |
|---|---|---|---|
| AFlow | [FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow) | [MIT](AFlow/LICENSE), FoundationAgents | `AFlow/` contains upstream search code and benchmark assets. FlowScout adds `run_toolbench.py`, `benchmarks/toolbench.py`, and the ToolBench evaluator registration. The runner imports this vendored code. |
| ReAct | [ysymyth/ReAct](https://github.com/ysymyth/ReAct) | [MIT](ReAct/LICENSE), Shunyu Yao | `ReAct/` retains upstream notebooks, prompts, and benchmark data for reference. FlowScout's ToolBench runners are `src/baselines/react.py` and `scripts/run_baseline.py`; they do not execute those notebooks. |
| PM4Py | [process-intelligence-solutions/pm4py](https://github.com/process-intelligence-solutions/pm4py) | [AGPL-3.0-or-later](pm4py/LICENSE), as stated in [the source header](pm4py/pm4py/meta.py) | `pm4py/` is an upstream reference tree identifying itself as **2.7.23**. FlowScout imports the installed **2.7.22.5** package pinned in the root requirements; the reference tree is not added to `sys.path`. |
| ToolBench | [OpenBMB/ToolBench](https://github.com/OpenBMB/ToolBench) | [Apache-2.0 license supplied with ToolBench](../data/domain_split/LICENSE.ToolBench) | Domain records, upstream tool descriptions, and file-backed evidence retain source paths and hashes. Captured third-party API payloads also retain their provider provenance; the ToolBench license does not replace provider-specific data terms. |

The notebooks, examples,
tests, and benchmark datasets inside these trees belong to their respective
upstream projects and are separate from FlowScout's four-domain evaluation inputs.
PM4Py also includes its own [dependency notices](pm4py/third_party/LICENSES_TRANSITIVE.md).

The MIT and AGPL entries above identify source-code licenses. Benchmark data in
`ReAct/data/` and the example/test logs under `pm4py/` retain their upstream
dataset-specific terms; this repository does not assign those datasets a new
Apache-2.0 license.

### Supplementary data attribution

The response snapshot and tool metadata identify each provider, request, and
capture time. The evidence archive preserves original source bytes; file sizes
and SHA-256 hashes are recorded in the [evidence manifest](../data/evidence/package_manifest.json).

| Provider / data source | Attribution and terms |
|---|---|
| Open-Meteo geocoding / GeoNames | Location data from [GeoNames](https://www.geonames.org/), accessed through [Open-Meteo geocoding](https://open-meteo.com/en/docs/geocoding-api); CC BY 4.0. |
| Open-Meteo air quality / CAMS | Atmospheric data from the Copernicus Atmosphere Monitoring Service, accessed through [Open-Meteo air quality](https://open-meteo.com/en/docs/air-quality-api); Open-Meteo data is provided under CC BY 4.0. Acknowledgement includes the [CAMS ENSEMBLE data providers](https://confluence.ecmwf.int/spaces/CKB/pages/202173092/CAMS+Regional+European+air+quality+analysis+and+forecast+data+documentation), as specified in the API documentation. |
| OpenStreetMap via Overpass | © OpenStreetMap contributors. Data is available under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright). |
| Wikidata | Structured entity data is available under [CC0](https://www.wikidata.org/wiki/Wikidata:Licensing). |
| Sunrise-Sunset.org | Solar-event observations from [Sunrise-Sunset.org](https://sunrise-sunset.org/api); retain this provider attribution. |
| PublicNode Ethereum | Ethereum JSON-RPC observations supplied by [PublicNode](https://ethereum.publicnode.com/); request provenance is stored with each response. |
| Math.js | Expression-evaluation observations supplied by the [Math.js web service](https://api.mathjs.org/); the recorded expression and response identify the calculation. |
