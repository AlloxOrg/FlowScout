# FlowScout: Execution-guided generation of tool-integrated agentic workflows.

## Introduction

FlowScout automatically builds domain-specific agentic workflows from historical task-solving records, instead of hand-crafting them. It represents a workflow as a directed graph over LLM nodes, tool-calling nodes, and dependency edges, mines an initial workflow from execution logs, and refines its topology with Monte Carlo Tree Search under execution feedback.

This repository contains the implementation, domain datasets, prompts, baseline runners, and offline evidence package for FlowScout.

<!-- <p align="left">
  <img src="assets/overview.png" width="35%" alt="FlowScout overview" />
</p> -->


## Supplementary materials

### Human evaluation

Human evaluation assesses the quality of generated answers along four dimensions: **correctness**, **completeness**, **relevance**, and **clarity**. The protocol first calibrates the annotators' scoring standards on a small shared sample, then collects independent quality ratings and compares them with G-Eval.

The human evaluation questionnaire and its statistical results are available in [data/Human_Evaluation.xlsx](data/Human_Evaluation.xlsx).

#### Annotator calibration

Two annotators independently score a small shared batch of answers using the same **1–5 quality rubric**. They inspect the user query, generated answer, reference result, and available tool observations. Correctness concerns factual support, completeness concerns coverage of the request, relevance concerns task focus, and clarity concerns comprehensibility. Higher scores indicate better answer quality.

Calibration uses **weighted Cohen's κ**, the form specified in the paper, calculated only from the two annotators' independent scores for the same answers and quality dimensions, before any adjudication. Identical scores receive full agreement credit, while larger score differences receive less credit. The observed weighted agreement $p_o$ is the average credit across the paired ratings. The chance agreement $p_e$ uses the same weights, with each score pair's expected frequency calculated from the product of the annotators' respective score proportions. The coefficient is $\kappa=(p_o-p_e)/(1-p_e)$. The paper does not specify whether linear or quadratic weights were used.

A third reviewer adjudicates disagreements and helps clarify the scoring anchors. If κ does not exceed 0.85, the two annotators repeat independent calibration using the clarified rubric. Full annotation begins once **κ > 0.85**. The third reviewer's decisions do not enter the κ calculation or replace the original independent ratings used to compute it.

#### Independent annotation

After calibration, the annotators score the evaluation answers independently using the agreed rubric. G-Eval scores remain hidden from all reviewers until human ratings are finalized, so the automated evaluator does not influence the human judgments. The annotations record answer quality in each dimension. For cases with conflicting ratings, the third reviewer adjudicates the final human score used in the comparison with G-Eval.

#### Comparison with G-Eval

The finalized human ratings are paired with the corresponding G-Eval scores by answer ID and quality dimension. To calculate Spearman's ρ, rank the human scores and G-Eval scores separately from lowest to highest, assigning tied values their average rank. Then compute the Pearson correlation between the two rank vectors while preserving the original pairings. This measures how similarly human and automated scores order answer quality.

The Spearman correlation between the finalized human ratings and G-Eval scores is **ρ = 0.78**, indicating a strong positive association between human judgments and G-Eval scores. κ checks agreement between annotators during calibration; ρ compares the finalized human ratings with the automated evaluator.

The existing synthetic scoring workbook contains constructed A/B ratings rather than paired human and G-Eval scores, so it cannot be used to verify this human–G-Eval correlation.

### Sensitivity Analysis

This experiment examines FlowScout's sensitivity to incomplete historical task-solving records across Finance, Sports, Travel, and Weather, following the historical-record-quality evaluation described in the paper.

#### Experimental procedure

Starting from manually validated historical tool-orchestration logs, we use the complete logs as the **0% baseline** and construct incomplete-log conditions by deleting tool invocations from **5%, 10%, and 15% of historical traces**. The percentage denotes the proportion of traces made incomplete: for example, the 10% condition contains missing invocation records in 10% of the historical traces.

Workflow generation and evaluation follow the paper's main protocol. FlowScout mines an initial workflow from historical records, refines it through MCTS using the optimization set, selects the candidate with the best validation score, and evaluates the selected workflow on the held-out test queries. The paper's common configuration uses **GPT-4o for workflow optimization**, a maximum budget of **30 optimization iterations**, and **GPT-4o-mini for workflow execution**.

For each incompleteness setting, the paper reports **ten runs per domain**. The domain columns summarize the mean TC and ES over these runs, and **“Avg.”** is the arithmetic mean across the four domains. Higher values are better for both metrics. Performance retention is calculated by dividing each incomplete-log setting's average score by the corresponding complete-log baseline score.

#### Results and analysis

| Proportion of Incomplete Traces | Metric | Finance | Sports | Travel | Weather | Avg. |
|---|---|---:|---:|---:|---:|---:|
| 0% | TC | 0.6583 | 0.7160 | 0.8028 | 0.8289 | 0.7515 |
| 0% | ES | 0.7349 | 0.6944 | 0.7528 | 0.7701 | 0.7381 |
| 5% | TC | 0.6388 | 0.6914 | 0.7340 | 0.7935 | 0.7144 |
| 5% | ES | 0.7090 | 0.6757 | 0.6945 | 0.6515 | 0.6827 |
| 10% | TC | 0.6570 | 0.6722 | 0.7268 | 0.7256 | 0.6954 |
| 10% | ES | 0.6937 | 0.6617 | 0.6710 | 0.6771 | 0.6759 |
| 15% | TC | 0.6478 | 0.6568 | 0.6696 | 0.7051 | 0.6698 |
| 15% | ES | 0.6944 | 0.6685 | 0.6493 | 0.6522 | 0.6661 |

Average TC and ES decrease as more traces become incomplete. At 15%, FlowScout retains **89.13% of its complete-log TC** and **90.25% of its complete-log ES**, suggesting tolerance to the tested omissions. A plausible explanation is that the Miner aggregates frequent coordination patterns across traces: a tool call missing from one trace may still appear in others, preserving evidence for recurring tool dependencies. This redundancy can mitigate the effect of incomplete logs on the mined workflow structure. Travel and Weather show larger decreases than Finance and Sports, indicating that sensitivity varies across domains.

### Prompts

The prompt files document the instructions used for workflow execution, graph refinement, and the ReAct, History-based ReAct, and All-Agent baselines:

| Prompt collection | Contents and role |
|---|---|
| [LLM-node prompts](prompts/llm_node_prompts.md) | System prompts and user templates for planning, extraction, reasoning, synthesis, judging, and other node types; input/output variables; and ToolBench-specific grounding and answer-presentation instructions. |
| [Workflow optimizer prompts](prompts/optimizer_prompts.md) | Instructions for proposing graph edits, the feedback payload supplied to the optimizer, and constraints on node, edge, and prompt changes. Opt execution feedback guides refinement; Dev selects the workflow. |
| [ReAct prompts](prompts/react_prompts.md) | System instruction, query/API context, JSON action and observation messages, rejection feedback, and final-answer prompt for the ToolBench runner. |
| [History-based ReAct prompts](prompts/history_react_prompts.md) | Opt-only demonstration retrieval, historical-query/call/answer format, and message ordering for the ToolBench runner; the copied WorkflowGeneration implementation's prompts are documented separately in the same file. |
| [All-Agent role prompts](prompts/all_agent_prompts.md) · [Baseline copy](baselines/All_agent/prompts.md) | Miner, Executor, Optimizer, and Miner Evidence Summary instructions for the All-Agent baseline, together with the optional simple-backend prompts and bridge output contract. |

Node-template placeholders are filled from the runtime context. Optimization can refine node prompts, so the saved workflow records the prompts used by that generated workflow. The All-Agent runner reads the marked instruction blocks directly from its prompt file.

## Repository structure

The three key modules of FlowScout are organized under `src/`:

- **Workflow Miner** (`src/miner/`) — mines a reusable *tool coordination skeleton* from validated orchestration logs (process mining via PM4Py) and augments it with planning/synthesizing LLM nodes into an initial workflow `G⁰`.
- **Workflow Executor** (`src/executor/`) — compiles a candidate workflow into executable Python, runs it on historical queries, and collects node-level execution feedback.
- **Workflow Optimizer** (`src/optimizer/`) — refines the workflow topology with **Monte Carlo Tree Search** (selection / expansion / simulation / backpropagation), where an LLM proposes graph edits guided by execution feedback.

| Directory | Contents |
|-----------|----------|
| `prompts/` | [Prompt collections](#prompts) for LLM nodes, workflow optimization, ReAct, History-based ReAct, and All-Agent |
| `data/` | Domain splits (`domain_split/`), active tool metadata (`tools/`), recorded responses (`tool_response_cache/`), and source evidence (`evidence/`) |
| `config/` | Default settings and MCTS defaults |
| `baselines/` | [Five baseline runners and third-party source information](baselines/README.md) |
| `src/miner/` | Workflow Miner — coordination-skeleton mining (PM4Py) + initial workflow `G⁰` |
| `src/executor/` | Workflow Executor — compiles a workflow to executable Python, collects execution feedback |
| `src/optimizer/` | Workflow Optimizer — MCTS loop + LLM-driven mutation operators |
| `src/evaluation/` | Dataset adapters + scoring (Tool Invocation Correctness / Execution Score) |
| `src/workflow/` | Workflow graph model (nodes, edges, serialization) |
| `src/nodes/` | Node definitions + dataset/tool configuration |
| `src/tools/` | Tool-calling layer and tool invocation |
| `src/llm/` | LLM client and call wrappers |
| `src/mermaid/` | Mermaid diagram rendering of workflows |
| `src/cli/` | CLI argument parsing and run orchestration |


## Getting started


### 1. Set up the environment

```bash
# Run all commands from the repository root.
# Create the validated Python environment.
conda create -n FlowScout -c conda-forge python=3.10.20 pip=26.1.2
conda activate FlowScout

# Install exact direct and transitive dependency versions.
python -m pip install -r requirements.txt
python -m pip check
```

Alternatively, `conda env create -f environment.yml` uses the same Python and pip versions and installs the same requirements. The pins in [requirements.txt](requirements.txt) and [requirements.lock](requirements.lock) cover FlowScout and all five ToolBench baseline runners, and are validated on Linux x86_64 with CPython 3.10.20. Upstream notebooks for unrelated benchmarks have separate environments described in their own READMEs.

### 2. Configure API keys

```bash
cp config.yaml.example config.yaml
```

Edit `config.yaml` and fill in `base_url` / `api_key` for each model you use. The default execution, optimization, and judge models are `gpt-4o-mini`, `gpt-4o`, and `gpt-5.4`. `MOCK_LLM=true` provides deterministic mock responses for development.

### 3. Use the domain datasets

The bundled datasets are under `data/domain_split/{Finance,Sports,Travel,Weather}`. Select a domain:

```bash
DATA=data/domain_split/Finance
```

Each domain contains `opt.jsonl`, `dev.jsonl`, `test_seen_query.jsonl`, `test_unseen_tool.jsonl`, `available_apis.json`, and `tool_split.json`. Opt supplies mining and optimization records; Dev selects the workflow; the two test sets evaluate seen and unseen tools. Records contain `query_id`, `query`, `reference_answer`, and `reference_trace` with ordered tool/API names and exact arguments.

The bundled datasets are ready to use. Continue with steps 4–5, or use the [full per-domain pipeline](#alternative-run-the-full-per-domain-pipeline).

#### Optional: prepare your own dataset

To prepare a **separate dataset**, supply your own reference pool, reviewed tool pairs, and API catalog. The input paths below are examples for files you provide. Use a new output directory:

```bash
python scripts/build_domain_split.py \
    --domain Finance \
    --pool data/raw/Finance.jsonl \
    --tool-pairs data/raw/Finance_pairs.json \
    --catalog data/domain_split/Finance/available_apis.json \
    --out outputs/prepared_splits/Finance
```

The pairs file is a JSON list with `seen_tool`, `unseen_tool`, `approved: true`, `reviewer`, and `rationale`. The builder partitions seen-tool queries 5:2:3, samples an equally sized unseen-tool test set, and refuses to overwrite existing split files. To run this separate dataset, set `DATA=outputs/prepared_splits/Finance`.

### 4. Optimize a workflow

Mine an initial workflow from `opt.jsonl` and refine it with MCTS, scoped to the domain's seen tools. This writes `optimized_workflow.json` (the best workflow `W*`) into `outputs/workflow_optimized/<timestamp>/`:

```bash
python main.py -m optimize -d toolbench -r 30 -B 0 \
    --dev-file "$DATA/dev.jsonl" \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/opt.jsonl"
```

See `python main.py --help` for the full flag list. Each candidate is evaluated on the full Opt set, so `-B` must be `0`. Resume an interrupted run with `-R "outputs/workflow_optimized/<timestamp>"`, substituting the actual run directory, and the same data and execution settings.

### 5. Test the optimized workflow

Run the frozen `W*` (mode `run`, `-w`) over the held-out test sets — the seen-tools set under the `:train` whitelist, and the unseen-tools set under `:test` for generalization:

```bash
# Replace <timestamp> with the run directory printed by the optimizer.
W_STAR="outputs/workflow_optimized/<timestamp>/optimized_workflow.json"

# seen-tools test
python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_seen \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/test_seen_query.jsonl"

# unseen-tools test (generalization)
python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_unseen \
    --tool-whitelist "$DATA/tool_split.json:test" "$DATA/test_unseen_tool.jsonl"
```

Optimization writes candidate evaluations and the selected workflow under its run directory. Test evaluations go to the explicit `-o` directories above. Use fresh output directories for separate experiments.

### Alternative: run the full per-domain pipeline

After completing steps 1–3, you can use `run_pipeline.py` as an alternative to the manual commands in steps 4–5. It runs the complete sequence for a domain: Init → Opt + Dev-select `W*` → Test-seen + Test-unseen.

```bash
python run_pipeline.py --domain Finance --split-root "$DATA"
```


## License

FlowScout's original code is released under [Apache License 2.0](LICENSE). Third-party components retain their own licenses: AFlow and ReAct use MIT, and the bundled PM4Py source uses AGPL-3.0-or-later. The ToolBench license is included with the data. See [third-party sources, versions, and data attribution](baselines/README.md#third-party-sources-and-licenses) for the scope of each component and the supplementary providers' attribution.

