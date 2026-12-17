# Turn 5 · Review budgets, 17 December 2026

## Scope

The [Table 3 preview](../results/2026-12-17/alperen-turn5/table3.md) uses the four shared strategy files from main commit `99dcd0f`. It provides point estimates for reconciliation with the statistical analysis. The [run record](../results/2026-12-17/alperen-turn5/run.json) identifies the inputs by SHA-256.

For the primary scenario A, reviewing 10% of each test fold by direct predicted disagreement (S4) captured 49.58% of high-disagreement segments on average. Random selection (S0) captured 9.97%, a difference of 39.61 percentage points. The rater-based score (S5) captured 44.85%. S1 and S2 captured 6.16% and 5.09%, both below the random reference at this budget. In supplementary B the corresponding reader means for S4, S0 and S5 were 49.45%, 9.96% and 44.76%. A and B have different targets.

## Reproduction

Run `python -m src.turn5_table --output .venv/turn5-review` from the project root with a fresh destination. The command checks the published strategy inputs against the shared folds, targets and submitted predictions. It uses the [agreed definitions](../docs/stage7-alperen.md), including the outer training median for S1. Each of 60 rotation-fold combinations contributes six budgets and seven strategies. The oracle uses observed disagreement and is a retrospective reference.

* [Fold checks](../results/2026-12-17/alperen-turn5/fold_check.csv) include 2,520 rows. S0 uses selection frequencies over 1,000 permutations. Fractional hits are expected. Each permutation has the same capacity and positive count, so averaging the hits before division preserves mean recall and precision.
* [Point estimates](../results/2026-12-17/alperen-turn5/point_estimates.csv) contain recall, precision, mean selected disagreement, percentage-point gain and recall ratio versus S0. The ratio uses mean recalls. A zero baseline leaves it undefined. A fold without positives leaves recall undefined. The aggregation preserves undefined values.
* For each B strategy and budget, average across readers within a matched fold, then across 15 folds. Keep the three reader tables for independent checks. Repeated predictions do not represent additional independent patients.

## Pending review

Reconcile the estimates with Mine's paired 2,000-draw source-group bootstrap analysis before adding 95% intervals to Table 3. Recompute capacity and ranking under resampling. The saved S0 frequencies describe the original folds only. Check the paired comparisons and Holm adjustment, then match final table entries with Ceyda's Figure 3. These descriptive figures do not establish statistical significance or clinical benefit.
