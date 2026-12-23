<div align="center">

# FlowScout

**Execution-guided generation of tool-integrated agentic workflows.**

[![ICSE 2027](https://img.shields.io/badge/ICSE-2027%20Accepted-0B5FFF?style=flat-square&logo=ieee&logoColor=white)](https://conf.researchr.org/home/icse-2027)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-2E8B57?style=flat-square&logo=apache&logoColor=white)](LICENSE)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/AlloxOrg/FlowScout)

[English](README.md) · [中文](README_zh.md)

[Highlights](#highlights) ·
[Structure](#repository-structure) ·
[Getting Started](#getting-started) ·
[Supplementary](#supplementary-materials) ·
[Citation](#citation)

</div>

FlowScout automatically builds domain-specific agentic workflows from historical task-solving records, instead of hand-crafting them. It represents a workflow as a directed graph over LLM nodes, tool-calling nodes, and dependency edges; mines an initial workflow from execution logs; and refines its topology with **Monte Carlo Tree Search** under execution feedback.

<p align="center">
  <img src="assets/overview.png" width="90%" alt="FlowScout overview: Miner, Executor, and Optimizer" />
</p>

This repository contains the implementation, domain datasets, prompts, baseline runners, and offline evidence package for FlowScout.

## Highlights

- **Workflow Miner** — mines a reusable tool-coordination skeleton from validated orchestration logs (PM4Py) and augments it with planning/synthesizing LLM nodes into an initial workflow `G⁰`
- **Workflow Executor** — compiles a candidate workflow into executable Python, runs it on historical queries, and collects node-level execution feedback
- **Workflow Optimizer** — refines topology with **MCTS** (selection / expansion / simulation / backpropagation), where an LLM proposes graph edits guided by execution feedback
- Four ToolBench-derived domains (Finance, Sports, Travel, Weather), five baseline runners, and a reproducible offline evidence package

## Repository structure

| Directory | Contents |
|-----------|----------|
| `src/miner/` | Workflow Miner — coordination-skeleton mining + initial workflow `G⁰` |
| `src/executor/` | Workflow Executor — compile to Python, collect execution feedback |
| `src/optimizer/` | Workflow Optimizer — MCTS loop + LLM-driven mutation operators |
| `src/evaluation/` | Dataset adapters + scoring (TC / ES) |
| `src/workflow/` · `src/nodes/` | Workflow graph model and node definitions |
| `src/tools/` · `src/llm/` | Tool-calling layer and LLM client |
| `src/mermaid/` · `src/cli/` | Mermaid rendering and CLI orchestration |
| `prompts/` | [Prompt collections](#prompts) for nodes, optimizer, and baselines |
| `data/` | Domain splits, tool metadata, response cache, and evidence |
| `config/` | Default settings and MCTS defaults |
| `baselines/` | [Five baseline runners and third-party attribution](baselines/README.md) |
| `doc/` | [Human evaluation](doc/human_evaluation.md) and [sensitivity analysis](doc/sensitivity_analysis.md) |

## Getting started

### 1. Set up the environment

```bash
# Run all commands from the repository root.
conda create -n FlowScout -c conda-forge python=3.10.20 pip=26.1.2
conda activate FlowScout

python -m pip install -r requirements.txt
python -m pip check
```

Alternatively, `conda env create -f environment.yml` uses the same Python and pip versions and installs the same requirements. The pins in [requirements.txt](requirements.txt) and [requirements.lock](requirements.lock) cover FlowScout and all five ToolBench baseline runners, and are validated on Linux x86_64 with CPython 3.10.20.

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

Each domain contains `opt.jsonl`, `dev.jsonl`, `test_seen_query.jsonl`, `test_unseen_tool.jsonl`, `available_apis.json`, and `tool_split.json`. Opt supplies mining and optimization records; Dev selects the workflow; the two test sets evaluate seen and unseen tools.

#### Optional: prepare your own dataset

```bash
python scripts/build_domain_split.py \
    --domain Finance \
    --pool data/raw/Finance.jsonl \
    --tool-pairs data/raw/Finance_pairs.json \
    --catalog data/domain_split/Finance/available_apis.json \
    --out outputs/prepared_splits/Finance
```

The pairs file is a JSON list with `seen_tool`, `unseen_tool`, `approved: true`, `reviewer`, and `rationale`. The builder partitions seen-tool queries 5:2:3, samples an equally sized unseen-tool test set, and refuses to overwrite existing split files. Then set `DATA=outputs/prepared_splits/Finance`.

### 4. Optimize a workflow

Mine an initial workflow from `opt.jsonl` and refine it with MCTS. This writes `optimized_workflow.json` (the best workflow `W*`) into `outputs/workflow_optimized/<timestamp>/`:

```bash
python main.py -m optimize -d toolbench -r 30 -B 0 \
    --dev-file "$DATA/dev.jsonl" \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/opt.jsonl"
```

See `python main.py --help` for the full flag list. Each candidate is evaluated on the full Opt set, so `-B` must be `0`. Resume with `-R "outputs/workflow_optimized/<timestamp>"` and the same data and execution settings.

### 5. Test the optimized workflow

```bash
W_STAR="outputs/workflow_optimized/<timestamp>/optimized_workflow.json"

# seen-tools test
python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_seen \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/test_seen_query.jsonl"

# unseen-tools test (generalization)
python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_unseen \
    --tool-whitelist "$DATA/tool_split.json:test" "$DATA/test_unseen_tool.jsonl"
```

### Alternative: full per-domain pipeline

After steps 1–3, `run_pipeline.py` runs Init → Opt + Dev-select `W*` → Test-seen + Test-unseen:

```bash
python run_pipeline.py --domain Finance --split-root "$DATA"
```

## Supplementary materials

### Human evaluation

Answer quality is rated on **correctness**, **completeness**, **relevance**, and **clarity**. After annotator calibration (weighted Cohen's **κ > 0.85**), independent ratings are compared with G-Eval (**Spearman's ρ = 0.78**).

- Questionnaire and statistics: [data/Human_Evaluation.xlsx](data/Human_Evaluation.xlsx)
- Summary and figures: [doc/human_evaluation.md](doc/human_evaluation.md)
- Full calibration / adjudication protocol: [doc/human_evaluation_protocol.md](doc/human_evaluation_protocol.md)

### Sensitivity analysis

Under incomplete historical logs (5% / 10% / 15% of traces with deleted tool invocations), FlowScout at 15% incompleteness retains **89.13%** of complete-log TC and **90.25%** of complete-log ES (ten runs per domain × four domains). Full procedure, tables, and discussion: [doc/sensitivity_analysis.md](doc/sensitivity_analysis.md).

### Prompts

| Prompt collection | Role |
|---|---|
| [LLM-node prompts](prompts/llm_node_prompts.md) | Planning, extraction, reasoning, synthesis, judging, and ToolBench grounding |
| [Workflow optimizer prompts](prompts/optimizer_prompts.md) | Graph-edit proposals and feedback constraints |
| [ReAct prompts](prompts/react_prompts.md) | ToolBench ReAct runner |
| [History-based ReAct prompts](prompts/history_react_prompts.md) | Opt demonstration retrieval and message ordering |
| [All-Agent role prompts](prompts/all_agent_prompts.md) · [Baseline copy](baselines/All_agent/prompts.md) | Miner / Executor / Optimizer instructions for the All-Agent baseline |

Node-template placeholders are filled from the runtime context. Optimization can refine node prompts; the saved workflow records the prompts used by that generated workflow.

## Authors

Shuo Hao<sup>1</sup>, You Lu<sup>1,†</sup>, Yao Hou<sup>2</sup>, Bihuan Chen<sup>1</sup>, Mingfei Chen<sup>3</sup>, Kun Zhang<sup>1</sup>, Xinyu Huang<sup>1</sup>, Shenglin Bao<sup>4</sup>, Xin Peng<sup>1</sup>

1. College of Computer Science and Artificial Intelligence, Fudan University, Shanghai, China  
2. School of Computer Science and Engineering, University of Electronic Science and Technology of China, Chengdu, China  
3. School of Computing and Information Systems, Singapore Management University, Singapore  
4. East China Institute of Computing Technology, Shanghai, China  

<sup>†</sup> Corresponding author

## Citation

If you use FlowScout in your research, please cite:

```bibtex
@inproceedings{hao2027flowscout,
  title     = {FlowScout: Execution-guided Generation of Tool-integrated Agentic Workflows},
  author    = {Hao, Shuo and Lu, You and Hou, Yao and Chen, Bihuan and Chen, Mingfei
               and Zhang, Kun and Huang, Xinyu and Bao, Shenglin and Peng, Xin},
  booktitle = {Proceedings of the 49th IEEE/ACM International Conference on Software Engineering (ICSE)},
  year      = {2027},
  note      = {To appear}
}
```

## License

FlowScout's original code is released under [Apache License 2.0](LICENSE). Third-party components retain their own licenses: AFlow and ReAct use MIT, and the bundled PM4Py source uses AGPL-3.0-or-later. The ToolBench license is included with the data. See [third-party sources, versions, and data attribution](baselines/README.md#third-party-sources-and-licenses).
