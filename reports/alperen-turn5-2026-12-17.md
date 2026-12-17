# Turn 5 · Review budgets, 17 December 2026

## Scope

[Table 3](../results/2026-12-17/alperen-turn5/table3.md) uses the four shared strategy files from main commit `99dcd0f`. It combines the original estimates with paired source-group bootstrap results. The [run record](../results/2026-12-17/alperen-turn5/run.json) lists the four strategy input hashes and the inference and figure directories.

For the primary scenario A, reviewing 10% of each test fold by direct predicted disagreement (S4) captured 49.58% of high-disagreement segments on average. Simulated random selection (S0) captured 9.97%, a difference of 39.61 percentage points. The rater-based score (S5) captured 44.85%. S1 and S2 captured 6.16% and 5.09%, both below the random reference at this budget. In supplementary B the corresponding reader means for S4, S0 and S5 were 49.45%, 9.96% and 44.76%. A and B have different targets.

## Reproduction

Run `python -m src.turn5_table --output .venv/turn5-review` from the project root with a fresh destination. The command checks the published strategy inputs against the shared folds, targets and submitted predictions. It uses the [agreed definitions](../docs/stage7-alperen.md), including the outer training median for S1. Each of 60 rotation-fold combinations contributes six budgets and seven strategies. The oracle uses observed disagreement and is a retrospective reference.

* [Fold checks](../results/2026-12-17/alperen-turn5/fold_check.csv) include 2,520 rows. S0 uses selection frequencies over 1,000 permutations. Fractional hits are expected. Each permutation has the same capacity and positive count, so averaging the hits before division preserves mean recall and precision.
* [Point estimates](../results/2026-12-17/alperen-turn5/point_estimates.csv) contain recall, precision, mean selected disagreement, percentage-point gain and recall ratio versus S0. The ratio uses mean recalls. A zero baseline leaves it undefined. A fold without positives leaves recall undefined. The aggregation preserves undefined values.
* For each B strategy and budget, average across readers within a matched fold, then across 15 folds. Keep the three reader tables for independent checks. Repeated predictions do not represent additional independent patients.

## Reconciliation

Run `python -m src.turn5_reconcile` from the project root to reproduce the checked-in table from the published fold checks and point estimates. The earlier command reproduces the descriptive preview only. The integration reads [Mine’s inference](../results/2026-12-17/mine-budget-analysis/) and [Ceyda’s final data](turn5_budget_final/) from the checkout at `0ab6829`.

All 2,520 fold rows agreed with Mine. All 210 strategy-budget estimates agreed with Mine across three metrics. The saved 2,000 paired draws reproduced 630 percentile intervals and 360 paired differences with their intervals, centered two-sided tests and Holm adjustments. This check reuses the submitted draws. It does not resample the original groups. S0 intervals target expected random recall (mean fold capacity fraction), shown separately from the simulated baseline.

At 10% review, S4 recall was 49.58% (95% CI 46.38–53.45%) in primary A and 49.45% (46.44–53.40%) in supplementary B. S4 exceeded S1 and S2 by 43.42 and 44.49 percentage points in A and 43.77 and 40.06 in B. All four Holm-adjusted p-values were 0.011994. The adjustment covers 24 contrasts per rotation and metric. The observed S4–S5 gap is descriptive because this contrast was outside the supplied families. These results do not establish clinical benefit.

## Final figure checks

[Figure 3](turn5_budget_final/figure3_scenario_a.pdf) and the [supplementary B plot](turn5_budget_final/scenario_b_budget_recall.pdf) matched Table 3 across 84 plotted estimates and their pointwise 95% intervals. Both figures use expected S0 recall (9.94% at the 10% budget in both scenarios). The permutation means above remain the reference for descriptive gains. The intervals apply to individual points, not entire curves.

All 126 reader-level estimates and intervals, 48 primary recall contrasts and 10 relative-improvement rows at the 10% budget matched the statistical files. The four published PNG and PDF hashes matched the figure manifest.
