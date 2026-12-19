# Reproduction checks | 18 December 2026

## Scope and environment

The latest verification used the study results at `c933cba` (through PR #37). We checked out the local reproduction branch at `e74d2ac` in a fresh directory and added the error delivery tests separately. Only the source workbook was copied into the checkout. The signal cache was regenerated locally. The previously verified environment was reused after another package consistency check.

A new Windows environment used Python 3.11.9 with system site packages disabled. Installation from the 15 pinned [direct requirements](../requirements.txt) succeeded. The package consistency check found no conflicts. The [Windows constraints](../docs/reproduction-windows-py311.txt) record the resolved packages. They were also checked against the installed environment using pip in offline dry-run mode. See the [README](../README.md) for the commands.

## What reproduced

After PR #37 the full discovery run passed 405 tests in 471 seconds. The updated quick check passed all 31 tests, including three new error delivery tests added after discovery started. This gives 408 distinct passing tests across the two runs. The checks below include the original split and baseline validation and the table and figure replays after PR #37.

| Check | Result |
| --- | --- |
| Workbook | 3,701 segments, 1,357 source groups and 1,024 samples per channel. The original benchmark had 278 groups spanning multiple splits. |
| Grouped splits and baseline | All 55,515 outer assignment rows matched exactly, including the inner validation assignments. All 11,103 K0 predictions, labels and targets matched within 1e-10. |
| Configuration | The 90-feature configuration matched the completed Stage 7 manifest. The primary high-disagreement quantile was 0.80. |
| [Table 2](../results/2026-12-16/alperen-stage7-report/table2.md) | Reconstructed the published Markdown and matched 27 supporting tables, including all four rotations and the reader average. |
| [Table 3](../results/2026-12-17/alperen-turn5/table3.md) | Rebuilt 2,520 fold rows and 210 point estimates. The final table matched after checking paired draws, intervals, Holm comparisons and [figure data](turn5_budget_final/plot_data.csv). |
| H4 and sensitivity | Verified 23 submitted file digests, allowing LF or CRLF serialization for CSV only. Recomputed 1,701 estimates from the fold files across H4, target range, threshold and review-budget analyses. |
| Channel ablation | Checked 24 prediction hashes and 266,472 rows against the shared partitions and labels. Recomputed 96 mean metrics across 360 outer folds. |
| [Review-selection errors](../docs/error-analysis-findings.md) | Rebuilt six data tables, Figure 5 and 40 case plots. Verified 88 published artifacts, 120 repeat details, 40 case records and 28 pattern summaries. |

The two Markdown tables matched after reading as text. The supporting numeric tables used an absolute tolerance of 1e-10. Channel ablation MAE and RMSE matched within 1e-10. With round-trip CSV parsing, two FHR-only RF results differed beyond 1e-8. Reader 1 AP differed by 0.000002035 and reader 2 Spearman correlation by 0.000000050. The ranking metrics depend on ties and floating-point parsing. All agreed to four decimal places and within 1e-5. The original team outputs were retained.

## Review-selection errors at 20% capacity

PR #37 uses the full-channel Scenario A Random Forest. It addresses a different model and capacity from the 10% XGBoost example in the README. Within each of 15 test folds we checked the selected count against the floor of one fifth of the fold size.

| Held-out prediction records | Selected | Outside the budget |
| --- | ---: | ---: |
| High disagreement | 1,873 | 343 |
| Below the threshold | 343 | 8,544 |

The totals pool 11,103 repeated predictions. Averaging recall and precision across folds gives 84.72% and 84.46% respectively. The 20 missed-high and 20 false-alarm examples each retained their error category in all three repetitions. Each category spans 20 groups. One group occurs in both categories with different segments.

The six regenerated CSV tables matched with absolute tolerance 1e-10 for floating-point values. All 41 PNG files matched byte for byte. All 41 PDF files matched after excluding the creation timestamp. For the original delivery we checked all hashes and file sizes against the manifest, restoring LF line endings for CSV files on Windows. Binary hashes were checked as submitted.

We joined the [case review](error_analysis_review/rf-scenario-a-budget-20/individual_case_review.csv) to the selected examples and recalculated the [pattern summaries](error_analysis_review/rf-scenario-a-budget-20/error_pattern_summary.csv) for 14 measures per category. The annotations are descriptive. The model and budget choice still await academic approval and the observations await clinical expert assessment.

## Clean-checkout issues

- The initial run lacked the untracked signal cache required by CNN tests. Running `python -m src.load_data` rebuilt it from the workbook. The setup instructions now include this step.
- Windows checkout conversion previously changed the bytes of H3 inputs. The scoped [Git attributes](../.gitattributes) preserve LF for the checksummed text files. The H3 integrity tests passed in the new checkout without modifying reference hashes.
- Pillow, Seaborn and Statsmodels were imported directly but previously installed only as transitive dependencies. Their tested versions are now explicit.

## Limits

This run rebuilt the main results from saved predictions. It used the submitted bootstrap draws for Table 3. It did not retrain all scientific models, regenerate the entire feature pipeline or repeat the earlier [local TreeSHAP checkpoint check](alperen-2026-12-17-validation.md). The test suite includes synthetic and reduced training checks. It verifies the consistency of the submitted review data without making a clinical judgment.
