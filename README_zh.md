<div align="center">

# FlowScout

**执行反馈驱动的工具集成智能体工作流生成。**

[![ICSE 2027](https://img.shields.io/badge/ICSE-2027%20录用-0B5FFF?style=flat-square&logo=ieee&logoColor=white)](https://conf.researchr.org/home/icse-2027)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-2E8B57?style=flat-square&logo=apache&logoColor=white)](LICENSE)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/AlloxOrg/FlowScout)

[English](README.md) · [中文](README_zh.md)

[核心模块](#核心模块) ·
[仓库结构](#仓库结构) ·
[快速开始](#快速开始) ·
[补充材料](#补充材料摘要) ·
[引用](#引用)

</div>

FlowScout 从历史任务求解记录中自动构建领域专用的智能体工作流，而无需手工编排。它将工作流表示为由 LLM 节点、工具调用节点与依赖边组成的有向图：先从执行日志挖掘初始工作流，再在执行反馈引导下用**蒙特卡洛树搜索（MCTS）**精炼拓扑结构。

<p align="center">
  <img src="assets/overview.png" width="90%" alt="FlowScout 概览：Miner、Executor 与 Optimizer" />
</p>

本仓库包含 FlowScout 的实现、领域数据集、提示词、基线运行脚本以及离线证据包。

## 核心模块

- **Workflow Miner**：从已校验的编排日志中挖掘可复用的工具协同骨架（PM4Py），并补充规划/综合类 LLM 节点，得到初始工作流 `G⁰`
- **Workflow Executor**：将候选工作流编译为可执行 Python，在历史查询上运行并收集节点级执行反馈
- **Workflow Optimizer**：以 **MCTS**（选择 / 扩展 / 模拟 / 回传）精炼拓扑，由 LLM 在执行反馈引导下提出图编辑

另含四个 ToolBench 衍生领域（Finance、Sports、Travel、Weather）、五类基线运行器，以及可复现的离线证据包。

## 仓库结构

| 目录 | 内容 |
|------|------|
| `src/miner/` | 工作流挖掘：协同骨架 + 初始工作流 `G⁰` |
| `src/executor/` | 工作流执行：编译为 Python，收集执行反馈 |
| `src/optimizer/` | 工作流优化：MCTS + LLM 驱动的变异算子 |
| `src/evaluation/` | 数据适配与评分（TC / ES） |
| `prompts/` | 节点、优化器与基线提示词 |
| `data/` | 领域划分、工具元数据、响应缓存与证据 |
| `baselines/` | [五类基线与第三方说明](baselines/README.md) |
| `doc/` | [人工评估](doc/human_evaluation.md)、[敏感性分析](doc/sensitivity_analysis.md) |

更完整的目录说明见 [英文 README](README.md#repository-structure)。

## 快速开始

### 1. 环境

```bash
conda create -n FlowScout -c conda-forge python=3.10.20 pip=26.1.2
conda activate FlowScout
python -m pip install -r requirements.txt
python -m pip check
```

也可使用 `conda env create -f environment.yml`。依赖钉扎见 [requirements.txt](requirements.txt) 与 [requirements.lock](requirements.lock)，已在 Linux x86_64 + CPython 3.10.20 上验证。

### 2. 配置 API Key

```bash
cp config.yaml.example config.yaml
```

在 `config.yaml` 中填写各模型的 `base_url` / `api_key`。默认执行 / 优化 / 评判模型分别为 `gpt-4o-mini`、`gpt-4o`、`gpt-5.4`。开发可用 `MOCK_LLM=true`。

### 3. 选择领域数据

```bash
DATA=data/domain_split/Finance
```

每个领域含 `opt.jsonl`、`dev.jsonl`、`test_seen_query.jsonl`、`test_unseen_tool.jsonl`、`available_apis.json`、`tool_split.json`。自建数据可用 `scripts/build_domain_split.py`（详见英文 README）。

### 4. 优化工作流

```bash
python main.py -m optimize -d toolbench -r 30 -B 0 \
    --dev-file "$DATA/dev.jsonl" \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/opt.jsonl"
```

结果写入 `outputs/workflow_optimized/<timestamp>/optimized_workflow.json`（最优工作流 `W*`）。完整参数见 `python main.py --help`。

### 5. 测试

```bash
W_STAR="outputs/workflow_optimized/<timestamp>/optimized_workflow.json"

python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_seen \
    --tool-whitelist "$DATA/tool_split.json:train" "$DATA/test_seen_query.jsonl"

python main.py -m run -d toolbench -w "$W_STAR" -o outputs/test_unseen \
    --tool-whitelist "$DATA/tool_split.json:test" "$DATA/test_unseen_tool.jsonl"
```

一键流水线：

```bash
python run_pipeline.py --domain Finance --split-root "$DATA"
```

## 补充材料（摘要）

- **人工评估**：正确性 / 完整性 / 相关性 / 清晰度；标定加权 Cohen's **κ > 0.85**，与 G-Eval 的 Spearman **ρ = 0.78**。详见 [doc/human_evaluation.md](doc/human_evaluation.md) 与 [data/Human_Evaluation.xlsx](data/Human_Evaluation.xlsx)。
- **敏感性分析**：历史日志不完整（5% / 10% / 15%）时，15% 条件下仍保留完整日志 **89.13%** 的 TC 与 **90.25%** 的 ES。详见 [doc/sensitivity_analysis.md](doc/sensitivity_analysis.md)。
- **提示词**：见 [prompts/](prompts/) 与英文 README 中的 [Prompts](README.md#prompts) 表。

## 作者

Shuo Hao<sup>1</sup>, You Lu<sup>1,†</sup>, Yao Hou<sup>2</sup>, Bihuan Chen<sup>1</sup>, Mingfei Chen<sup>3</sup>, Kun Zhang<sup>1</sup>, Xinyu Huang<sup>1</sup>, Shenglin Bao<sup>4</sup>, Xin Peng<sup>1</sup>

1. 复旦大学 计算机科学与人工智能学院，上海  
2. 电子科技大学 计算机科学与工程学院，成都  
3. 新加坡管理大学 计算与信息系统学院，新加坡  
4. 华东计算技术研究所，上海  

<sup>†</sup> 通讯作者

## 引用

若在研究中使用 FlowScout，请引用：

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

## 许可证

FlowScout 原创代码采用 [Apache License 2.0](LICENSE)。第三方组件保留各自许可证（AFlow / ReAct：MIT；随附 PM4Py：AGPL-3.0-or-later）。ToolBench 许可证随数据提供。详见 [第三方来源与数据归属](baselines/README.md#third-party-sources-and-licenses)。
