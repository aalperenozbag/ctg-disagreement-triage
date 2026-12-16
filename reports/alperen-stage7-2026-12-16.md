# Stage 7 handoff · 16 December 2026

Alperen reported supervisor approval for primary A and supplementary B. The grouped XGBoost and five-seed ensemble runs cover 3,701 segments in 1,357 source groups, with 15 held-out folds per rotation. All 44,412 prediction rows matched the shared test assignments. Each segment contributes once per repeat per rotation.

| XGBoost run | MAE | RMSE | Spearman | AP |
| --- | ---: | ---: | ---: | ---: |
| A | 0.461 | 0.636 | 0.974 | 0.950 |
| B, doctor 1 | 0.367 | 0.551 | 0.984 | 0.964 |
| B, doctor 2 | 0.549 | 0.790 | 0.980 | 0.954 |
| B, doctor 3 | 0.457 | 0.745 | 0.990 | 0.984 |
| B, reader mean | 0.458 | 0.696 | 0.985 | 0.967 |

A estimates sample SD. B estimates disagreement with a known first reader. The targets differ, so these rows cannot establish superiority of one scenario over the other. A mean MAE had a 95% group-bootstrap interval of 0.448–0.475. The largest mean absolute TreeSHAP contributions in A were FHR coefficient of variation, minimum and range. These associations require feature provenance review and external validation.

## Deliveries and open items

* [Table 2](../results/2026-12-16/alperen-stage7-report/table2.md) summarizes available outputs. [Coverage](../results/2026-12-16/alperen-stage7-report/coverage.csv) tracks all four rotations. The [protocol](../docs/stage7-alperen.md) documents settings, reproduction, the M1 thread sensitivity check and handoff formats.
* [Training manifest](../results/2026-12-16/alperen-stage7/run.json) and [A predictions](../results/2026-12-16/alperen-stage7/A/predictions.csv.gz) are accompanied by separate B-doctor1, B-doctor2 and B-doctor3 directories. S4 uses the preselected Stage 7 fit. The original M1 reference remains separate.
* Each report directory includes S0 selection weights, S1–S5 scores, oracle, reliability data and TreeSHAP figures. S5 and probabilities come from independent integration runs pending Mine's delivery. A mean fold Brier was 0.058 in this check. Replace these inputs with team submissions before finalizing budget comparisons.
* Ceyda's complete RF/CNN predictions are outstanding. Confirm B control definitions with the team. Alperen can refresh the report with the team files and repeat the coverage check before M4. No incomplete model is counted as delivered.
