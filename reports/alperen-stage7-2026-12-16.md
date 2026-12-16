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
* Turn 3 is complete for Scenario A. The shared table includes 11 rows with 15 folds each. Ceyda's RF and CNN predictions and Mine's Ridge, Ridge_Raters and Logistic predictions each cover 11,103 test rows. The A handoff uses Mine's S5 and probabilities. Mean fold Brier was 0.0580. Model estimates and intervals were checked against the submitted summaries.
* B linear checks remain provisional and B RF/CNN submissions are outstanding. Confirm B controls and the [budget rounding rule](../docs/stage7-alperen.md) before M4. Scenario A and B have separate targets and delivery status.
