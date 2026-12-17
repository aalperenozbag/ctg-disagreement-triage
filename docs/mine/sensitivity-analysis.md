# Sensitivity to Disagreement Definitions

## Objective

Assess whether the main conclusions remain in the same direction when disagreement is defined using the range of expert scores rather than sample SD, and when the high-disagreement threshold is changed from the upper 20% to the upper 10% or 30%. This is a robustness requirement, not a new model-selection criterion.

## Definitions and preparation

| Definition | Rule |
| --- | --- |
| `D_SD` | Sample SD of three expert scores; primary target |
| `D_range` | Maximum minus minimum of the three scores; alternative target |
| Upper 10% | Training 90th percentile, including ties |
| Upper 20% | Training 80th percentile, including ties; primary definition |
| Upper 30% | Training 70th percentile, including ties |

Thresholds are fitted separately in each inner or outer training partition and transferred unchanged to the corresponding evaluation partition. Canonical target values are preserved. The same grouped splits and inner-only model-selection rule are required when repeating experiments.

## Completed target diagnostics

Mean `D_range` across the outer training folds is **24.556033** and across the outer evaluation folds is **24.540566**. These values describe the target, not predictive performance.

The following ranges summarize the 15 outer training cutoffs. Positive percentages are pooled over fold observations (not independent patient prevalence). Ties and the held-out distribution can make the achieved fraction differ from the nominal upper percentage.

| Target | Definition | Training cutoff range | Training positives | Evaluation positives |
| --- | --- | --- | --- | --- |
| D_SD | Upper 10% | 15.9509–16.0725 | 10.04% | 10.02% |
| D_SD | Upper 20% | 14.7516–14.8253 | 20.03% | 19.96% |
| D_SD | Upper 30% | 13.8098–13.9559 | 30.03% | 30.06% |
| D_range | Upper 10% | 31.9000–32.1000 | 10.08% | 10.05% |
| D_range | Upper 20% | 29.5000–29.6000 | 20.19% | 20.19% |
| D_range | Upper 30% | 27.6000–27.9000 | 30.09% | 30.11% |

The shared diagnostic output covers 540 target/threshold/partition combinations, including the adjusted target used for [H4](bias-correction-h4.md).

## Remaining sensitivity experiments

Repeat the main signal-based model and budget results with `D_range` and the alternative 10% and 30% high-disagreement definitions, retaining the grouped validation design. Recompute binary labels, relevant AP and review metrics, bootstrap uncertainty and the corresponding strategy comparisons. Compare the direction of results to the primary definition; a different target scale makes raw error magnitude alone an insufficient robustness criterion. Where results differ, describe the discrepancy rather than selecting the most favorable threshold.

**Status:** target construction and threshold diagnostics are complete. The alternative-target model runs and threshold-specific evaluation results remain pending; robustness has not yet been established.

## Reproducibility

Code: [sensitivity infrastructure](../../src/mine_sensitivity.py). Results: [target diagnostics](../../results/2026-12-16/mine-sensitivity/target_diagnostics.csv), [run record](../../results/2026-12-16/mine-sensitivity/target_diagnostics.run.json).

[Back to weekly overview](../mine-week-2.md)
