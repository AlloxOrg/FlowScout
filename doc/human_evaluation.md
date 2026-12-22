# Human Evaluation

We supplemented the automated evaluation with an independent human assessment and a separate comparison of human ratings with the automated evaluation.

## Sample and independent quality assessment

| Setting | Details |
|---|---|
| Test population | 3,060 traces |
| Sample | 342 traces, randomly selected without stratification by domain or approach |
| Sampling target | 95% confidence level and a five-percentage-point margin of error for proportion estimation |
| Annotators | Two annotators, working independently |
| Evidence | User query and reference result; G-Eval scores were hidden during this assessment |
| Quality dimensions | Correctness, completeness, relevance, and clarity |

The supplied protocol does not specify a numeric scale or score anchors for these initial quality ratings.

### Validation results

| Measure | Comparison | Result |
|---|---|---:|
| Weighted Cohen's κ | Agreement between the annotators' independent ratings | **0.85** |
| Spearman's ρ | Average human ratings compared with corresponding G-Eval scores | **0.78** |

These results provide complementary evidence for the judge while acknowledging potential bias in reference-based TC and the LLM judge.

## Agreement with the automated evaluation

After finalizing their independent quality ratings, the annotators assessed agreement with the automated evaluation across these dimensions:

| Evaluation track | Rated dimensions |
|---|---|
| Tool Invocation Correctness (TC) | Tool selection; argument correctness; call coverage and order |
| Execution Score (ES) | Correctness; completeness; relevance; clarity; overall quality |

Agreement used a five-level ordered scale. This scale applies to the agreement assessment above, not to the initial quality ratings.

| Score | Rating |
|---:|---|
| 1 | Totally Not Match |
| 2 | Mostly Not Match |
| 3 | Partially Match |
| 4 | Mostly Match |
| 5 | Totally Match |

For each dimension and domain, **“≥4”** is the percentage of ratings scored 4 or 5:

\[
\text{“≥4” percentage} = \frac{\text{number of ratings scored 4 or 5}}{\text{total ratings}} \times 100\%.
\]

The figure shows the rating distributions for Finance, Sports, Travel, and Weather.

![Human evaluation agreement-rating distributions across Finance, Sports, Travel, and Weather](../data/human_evaluation.png)

*Figure 1. Agreement-rating distributions by evaluation dimension and domain. Percentages labeled “≥4” combine “Mostly Match” and “Totally Match.” [Open the original PDF](../data/human_evaluation.pdf).*
