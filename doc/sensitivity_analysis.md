# Sensitivity Analysis

This experiment examines FlowScout's sensitivity to incomplete historical task-solving records across Finance, Sports, Travel, and Weather, following the historical-record-quality evaluation described in the paper.

## Experimental procedure

Starting from manually validated historical tool-orchestration logs, we use the complete logs as the **0% baseline** and construct incomplete-log conditions by deleting tool invocations from **5%, 10%, and 15% of historical traces**. The percentage denotes the proportion of traces made incomplete: for example, the 10% condition contains missing invocation records in 10% of the historical traces.

Workflow generation and evaluation follow the paper's main protocol. FlowScout mines an initial workflow from historical records, refines it through MCTS using the optimization set, selects the candidate with the best validation score, and evaluates the selected workflow on the held-out test queries. The paper's common configuration uses **GPT-4o for workflow optimization**, a maximum budget of **30 optimization iterations**, and **GPT-4o-mini for workflow execution**.

For each incompleteness setting, the paper reports **ten runs per domain**. The domain columns summarize the mean TC and ES over these runs, and **“Avg.”** is the arithmetic mean across the four domains. Higher values are better for both metrics. Performance retention is calculated by dividing each incomplete-log setting's average score by the corresponding complete-log baseline score.

## Results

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

## Analysis

Average TC and ES decrease as more traces become incomplete. At 15%, FlowScout retains **89.13% of its complete-log TC** and **90.25% of its complete-log ES**, suggesting tolerance to the tested omissions. A plausible explanation is that the Miner aggregates frequent coordination patterns across traces: a tool call missing from one trace may still appear in others, preserving evidence for recurring tool dependencies. This redundancy can mitigate the effect of incomplete logs on the mined workflow structure. Travel and Weather show larger decreases than Finance and Sports, indicating that sensitivity varies across domains.
