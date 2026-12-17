# Integrated Statistical Review and Reproducibility

## Objective

Verify that the submitted model predictions, statistical tables and budget results follow the shared experimental protocol, and document limitations relevant to interpretation and manuscript preparation. This review checks the saved predictions and statistical outputs; it does not establish independent retraining or clinical validation.

## Verification summary

| Scope | Verified evidence |
| --- | --- |
| Feasibility | Full-grid M1/K2 paired comparison; 2,000 valid draws |
| Scenario A | 11 configurations and 165 model-fold results in the integrated table |
| Scenario B | 18 model-reader combinations; 270 model-fold results; 199,854 held-out prediction rows |
| Grouped validation | Prediction keys, group separation, targets, reader-specific labels and input checksums |
| Model metrics | MAE, RMSE, Spearman, AP and synchronized reader-mean CIs agree with official submitted predictions |
| Review budgets | 60 corrected S1 rotation-fold checks; 2,520 fold results; 210 point-estimate combinations across three metrics; 630 CIs; 360 paired tests; 180 ratios |
| Budget tests | 21/21 passed locally after integration; 2,000/2,000 valid bootstrap draws |
| H4 | 30 outer model results; 22,206 predictions; 540 inner-search rows; 2,000 valid draws per reported metric |
| Alternative target | 33,309 predictions; 270 inner-search rows; 135 model-fold-threshold records |
| Threshold sensitivity | 135 fold metrics; 9 AP estimates and 3 AP contrasts; all 2,000 draws valid |
| Budget sensitivity | 6,930 fold metrics; 1,638 estimates; 936 contrasts; 468 ratios; all saved statistics recalculated |
| CNN checks | Relevant channel-ablation and resume-equivalence checks passed (11 tests; 12 nested CV ablation conditions) |

The full model tables and budget results are documented in the corresponding topical reports. Official local Logistic results are retained because small numerical differences were observed across software environments. The integrated model review uses the saved predictions from `97970c7`; budget inputs were finalized in `596eaed`, and the official Mine statistical outputs were merged in `4b992a6` ([PR #29](https://github.com/aalperenozbag/ctg-disagreement-triage/pull/29)). The recorded XGBoost thread-count comparison recovered different configurations on one fold; M1 and XGBoost are not independent model families.

## CNN convergence and device reproducibility

| Scenario | Inner runs | Best epoch range | Latest stopping epoch |
| --- | ---: | ---: | ---: |
| A | 45 | 14–75 | 90 |
| B — Doctor 1 | 45 | 8–54 | 69 |
| B — Doctor 2 | 45 | 21–84 | 99 |
| B — Doctor 3 | 45 | 19–67 | 82 |

All 180 inner runs stopped 15 epochs after their best epoch; none reached the 100-epoch cap. This supports retaining the recorded cap and patience for these experiments, not a universal optimum. Earlier MPS forward checks passed, while some gradient and parameter-update equivalence criteria were not met.

Ceyda's supplementary single-fold CPU/MPS training comparison used Scenario A, repeat 1, outer fold 1, seed 42, the same initial weights and partitions. Reported results:

| Metric | CPU | MPS |
| --- | ---: | ---: |
| MAE | 1.462704 | 1.465041 |
| RMSE | 1.919558 | 2.032672 |
| Spearman ρ | 0.818175 | 0.831994 |
| AP | 0.775940 | 0.780413 |
| Training time (seconds) | 2756.64 | 333.20 |

MPS was 8.27× faster in the measured training workload, but RMSE was 5.89% higher. There was no predefined equivalence margin, and identical stochastic minibatch and augmentation streams were not established. This is practical, hardware-specific evidence from one fold, not numerical/statistical equivalence. The official CNN results remain unchanged. Source: [CPU/MPS findings](../../reports/cpu_mps_validation/findings.md).

## Bias correction and sensitivity findings

Training-only reader bias adjustment reduced mean outer-evaluation disagreement by 80.11% (95% CI 79.25–80.76%). Residual prediction remained strong but AP, Spearman and relative error skill decreased; H4 is partially supported. In Scenario A, the direct XGBoost model retains a positive AP advantage over K2 for D_SD and D_range at each of the three label thresholds. Budget sensitivity likewise preserves the direction of S4/S5 versus S1/S2 across all 936 exploratory contrasts, with Holm adjustment within 39 separate families. See [H4](bias-correction-h4.md) and [sensitivity](sensitivity-analysis.md). Saved-result checks do not establish external generalization or simultaneous inference across all definitions.

## Study limitations

- Single-center dataset, only three expert readers, no external validation and no clinical outcome validation (e.g. pH/Apgar). Disagreement prioritization does not establish clinical risk or diagnostic accuracy.
- Source-record groups are not verified patient identifiers. Repeated held-out predictions do not represent independent patients. STV estimation from 1 Hz signals is approximate.
- Bootstrap inference is conditional on saved fitted predictions, not full model retraining. Descriptive model rankings alone do not establish statistically significant superiority or causal relationships. Budget inference uses nominal CIs and family-specific Holm adjustment.
- Scenario A and B use different targets; cross-scenario metric differences cannot establish the incremental contribution of the first-reader score.
- The high tree-based performance warrants continued leakage assessment despite the successful partition/target checks. No claim of complete absence of leakage or external generalization is made.
- In the independent Scenario B verification, 88 unbounded Ridge predictions of Doctor 3 scores exceeded 100 in the Doctor 1/2 first-reader rotations. Post hoc clipping would change the evaluation protocol; retain original predictions and disclose this limitation.
- Exact cross-environment and cross-device training reproducibility remains unestablished.

## Remaining integration and reporting

The Mine budget outputs are merged and available to the team. Final Table 3 and Figure 3 must be checked against the official estimates, confidence intervals, strategy definitions, S0 CI estimand, reader aggregation and budget capacities. H4 residual model evaluation and alternative-target/threshold sensitivity experiments are complete; the individual sensitivity results and reports are prepared for integration. Team supporting work on signal-quality association (H3), channel contribution, explainability, error analysis and calibration should be referenced from the respective official reports; this Mine review does not certify their completion.

The final manuscript should present agreement findings, feasibility, model performance, review-budget findings and additional analyses in scientific order, with IMRaD structure and TRIPOD+AI reporting. Report limitations explicitly. Do not claim novelty beyond the documented literature evidence.

**Status:** individual model, budget, H4 and sensitivity statistical review completed; team table/figure reconciliation and manuscript synthesis pending.

[Back to research overview](research-overview.md)
