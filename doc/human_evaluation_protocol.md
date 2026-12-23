# Human Evaluation Protocol

Human evaluation assesses the quality of generated answers along four dimensions: **correctness**, **completeness**, **relevance**, and **clarity**. The protocol first calibrates the annotators' scoring standards on a small shared sample, then collects independent quality ratings and compares them with G-Eval.

The human evaluation questionnaire and its statistical results are available in [data/Human_Evaluation.xlsx](../data/Human_Evaluation.xlsx). A summary of sampling and headline metrics is in [human_evaluation.md](human_evaluation.md).

## Annotator calibration

Two annotators independently score a small shared batch of answers using the same **1–5 quality rubric**. They inspect the user query, generated answer, reference result, and available tool observations. Correctness concerns factual support, completeness concerns coverage of the request, relevance concerns task focus, and clarity concerns comprehensibility. Higher scores indicate better answer quality.

Calibration uses **weighted Cohen's κ**, the form specified in the paper, calculated only from the two annotators' independent scores for the same answers and quality dimensions, before any adjudication. Identical scores receive full agreement credit, while larger score differences receive less credit. The observed weighted agreement $p_o$ is the average credit across the paired ratings. The chance agreement $p_e$ uses the same weights, with each score pair's expected frequency calculated from the product of the annotators' respective score proportions. The coefficient is $\kappa=(p_o-p_e)/(1-p_e)$. The paper does not specify whether linear or quadratic weights were used.

A third reviewer adjudicates disagreements and helps clarify the scoring anchors. If κ does not exceed 0.85, the two annotators repeat independent calibration using the clarified rubric. Full annotation begins once **κ > 0.85**. The third reviewer's decisions do not enter the κ calculation or replace the original independent ratings used to compute it.

## Independent annotation

After calibration, the annotators score the evaluation answers independently using the agreed rubric. G-Eval scores remain hidden from all reviewers until human ratings are finalized, so the automated evaluator does not influence the human judgments. The annotations record answer quality in each dimension. For cases with conflicting ratings, the third reviewer adjudicates the final human score used in the comparison with G-Eval.

## Comparison with G-Eval

The finalized human ratings are paired with the corresponding G-Eval scores by answer ID and quality dimension. To calculate Spearman's ρ, rank the human scores and G-Eval scores separately from lowest to highest, assigning tied values their average rank. Then compute the Pearson correlation between the two rank vectors while preserving the original pairings. This measures how similarly human and automated scores order answer quality.

The Spearman correlation between the finalized human ratings and G-Eval scores is **ρ = 0.78**, indicating a strong positive association between human judgments and G-Eval scores. κ checks agreement between annotators during calibration; ρ compares the finalized human ratings with the automated evaluator.

The existing synthetic scoring workbook contains constructed A/B ratings rather than paired human and G-Eval scores, so it cannot be used to verify this human–G-Eval correlation.
