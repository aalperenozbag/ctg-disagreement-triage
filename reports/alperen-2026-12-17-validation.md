# 17 December 2026 | XGBoost explanations, calibration and reader checks

Alperen · Input revision `0db8b8f` · [Numerical summary](../results/2026-12-17/alperen-validation/summary.csv)

## Figure 4 and dependence plots

For primary A, the three largest mean absolute TreeSHAP contributions were FHR coefficient of variation (0.707), minimum (0.678) and range (0.583), in units of predicted three-reader SD. These describe the fitted model. Correlated features can share attribution, and no causal or clinical interpretation follows.

[Figure 4](../results/2026-12-16/alperen-stage7-report/A/figure4.png) · [Three dependence plots](../results/2026-12-16/alperen-stage7-report/A/dependence.png) · [Feature ranking](../results/2026-12-16/alperen-stage7-report/A/shap.csv)

We used the prespecified Stage 7 XGBoost fits that supply S4. We regenerated the plots in temporary storage and compared every mean absolute contribution with the published rankings across A and all three B rotations. Each of 60 outer models reproduced its own held-out predictions. Contributions including the bias term summed to those predictions within numerical tolerance. The original plots are retained.

## Held-out logistic calibration

Each rotation has 3,701 segments from 1,357 source groups, each tested once per repeat across three repeats. The 11,103 predictions per rotation are dependent. We matched Mine’s probabilities and labels by test assignment, using the training 80th percentile for each target. The curves use ten equal-width bins. Fold Brier weights each of 15 folds equally. Pooled Brier weights each prediction equally.

| Calibration curve | Fold Brier | Pooled Brier | Mean prediction | Event rate | S4 recall at 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A](../results/2026-12-16/alperen-stage7-report/A/calibration.png) | 0.0580 | 0.0581 | 20.02% | 19.96% | 49.58% |
| [B, reader 1](../results/2026-12-16/alperen-stage7-report/B-doctor1/calibration.png) | 0.0506 | 0.0508 | 20.21% | 20.19% | 49.33% |
| [B, reader 2](../results/2026-12-16/alperen-stage7-report/B-doctor2/calibration.png) | 0.0694 | 0.0694 | 20.19% | 20.12% | 49.12% |
| [B, reader 3](../results/2026-12-16/alperen-stage7-report/B-doctor3/calibration.png) | 0.0351 | 0.0353 | 20.04% | 20.10% | 49.92% |
| B reader mean | 0.0517 | 0.0518 | 20.14% | 20.14% | 49.45% |

Overall agreement masks local deviations. In [A](../results/2026-12-16/alperen-stage7-report/A/reliability.csv), predictions in (0.4, 0.5] averaged 45.18% versus 54.85% observed (237 rows). In (0.9, 1.0], the corresponding values were 97.04% and 92.45% (993 rows). We report the submitted probabilities unchanged. No calibrator was selected or fitted using held-out outcomes.

## Separate budget results and reproduction

[Table 3](../results/2026-12-17/alperen-turn5/table3.md) reproduced exactly against the final figure data and paired inference. At 10%, S4 recall was 4.97 times simulated random recall in A and 4.96 times in B using the ratio of reader means. A and B have different targets. The comparison cannot establish a benefit from adding the first reader.

Run `python -m src.dec17_validation --output .venv/dec17-check` with a fresh destination. Add `--checkpoints` to repeat the full TreeSHAP check with the [local fits](../docs/stage7-alperen.md). Without that option the summary reads the published rankings. The full check was run for this report.
