# Reproduction checks | 18 December 2026

## Scope and environment

The verification used the study results at `0a0c60c` (through PR #36), with the dependency and Git attribute changes at `6891ff3`. The replay command and integration tests were added to the isolated checkout for verification. The original working data and fitted model directories were excluded. Only the source workbook was copied into the checkout.

A new Windows environment used Python 3.11.9 with system site packages disabled. Installation from the 15 pinned [direct requirements](../requirements.txt) succeeded. The package consistency check found no conflicts. The [Windows constraints](../docs/reproduction-windows-py311.txt) record the resolved packages. They were also checked against the installed environment using pip in offline dry-run mode. See the [README](../README.md) for the commands.

## What reproduced

The full discovery run passed all 399 pre-existing tests in 527 seconds after the signal cache was prepared. The six new integration tests passed separately. The 28-test quick check in the README includes those six tests and overlaps with the discovery run. There were 405 distinct passing tests across the runs.

| Check | Result |
| --- | --- |
| Workbook | 3,701 segments, 1,357 source groups and 1,024 samples per channel. The original benchmark had 278 groups spanning multiple splits. |
| Grouped splits and baseline | All 55,515 outer assignment rows matched exactly, including the inner validation assignments. All 11,103 K0 predictions, labels and targets matched within 1e-10. |
| Configuration | The 90-feature configuration matched the completed Stage 7 manifest. The primary high-disagreement quantile was 0.80. |
| [Table 2](../results/2026-12-16/alperen-stage7-report/table2.md) | Reconstructed the published Markdown and matched 27 supporting tables, including all four rotations and the reader average. |
| [Table 3](../results/2026-12-17/alperen-turn5/table3.md) | Rebuilt 2,520 fold rows and 210 point estimates. The final table matched after checking paired draws, intervals, Holm comparisons and [figure data](turn5_budget_final/plot_data.csv). |
| H4 and sensitivity | Verified 23 submitted file digests, allowing LF or CRLF serialization for CSV only. Recomputed 1,701 estimates from the fold files across H4, target range, threshold and review-budget analyses. |
| Channel ablation | Checked 24 prediction hashes and 266,472 rows against the shared partitions and labels. Recomputed 96 mean metrics across 360 outer folds. |

The two Markdown tables matched after reading as text. The supporting numeric tables used an absolute tolerance of 1e-10. Channel ablation MAE and RMSE matched within 1e-10. With round-trip CSV parsing, two FHR-only RF results differed beyond 1e-8. Reader 1 AP differed by 0.000002035 and reader 2 Spearman correlation by 0.000000050. The ranking metrics depend on ties and floating-point parsing. All agreed to four decimal places and within 1e-5. The original team outputs were retained.

## Clean-checkout issues

- The initial run lacked the untracked signal cache required by CNN tests. Running `python -m src.load_data` rebuilt it from the workbook. The setup instructions now include this step.
- Windows checkout conversion previously changed the bytes of H3 inputs. The scoped [Git attributes](../.gitattributes) preserve LF for the checksummed text files. The H3 integrity tests passed in the new checkout without modifying reference hashes.
- Pillow, Seaborn and Statsmodels were imported directly but previously installed only as transitive dependencies. Their tested versions are now explicit.

## Limits

This run rebuilt the main results from saved predictions. It used the submitted bootstrap draws for Table 3. It did not retrain all scientific models, regenerate the entire feature pipeline or repeat the earlier [local TreeSHAP checkpoint check](alperen-2026-12-17-validation.md). The test suite includes synthetic and reduced training checks. It does not certify the outstanding qualitative error review or authorize publication.
