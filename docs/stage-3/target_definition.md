
# Stage 3 — Target Definitions (9 December 2026)

## 1. Objective

Define reproducible disagreement targets for the Fırat CTG study.

Scenario A is the primary experiment, aiming to predict expert disagreement from CTG signal features without using expert scores as model inputs.

Scenario B is a secondary comparison in which each doctor is considered the first reader in turn.

## 2. Fixed Targets

For each segment, let d1, d2 and d3 represent the three expert scores.

| Target | Definition | Purpose |
|---|---|---|
| D_SD | Sample standard deviation (ddof=1) | Primary regression target |
| D_range | Maximum score minus minimum score | Sensitivity analysis |
| doctoravg | Mean of the three expert scores | Reference and auxiliary task |
| D_B_doctor1 | (abs(d1-d2) + abs(d1-d3)) / 2 | First-reader rotation 1 |
| D_B_doctor2 | (abs(d2-d1) + abs(d2-d3)) / 2 | First-reader rotation 2 |
| D_B_doctor3 | (abs(d3-d1) + abs(d3-d2)) / 2 | First-reader rotation 3 |

For scores 40, 50 and 60, the expected D_SD is 10, D_range is 20, and the three D_B values are 15, 10 and 15.

Equal expert scores produce zero disagreement.

## 3. Fixed Target Results

All fixed targets were successfully calculated using the original Fırat CTG dataset.

| Validation | Result |
|---|---:|
| Total segments | 3701 |
| Source record groups | 1357 |
| Unique sequence IDs | 3701 |
| Missing target values | 0 |
| Output columns | 11 |
| Passed unit tests | 11/11 |

### Descriptive Statistics

| Target | Mean | SD | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| doctoravg | 73.943 | 5.603 | 41.667 | 74.167 | 92.767 |
| D_SD | 12.293 | 3.028 | 0.814 | 12.552 | 20.157 |
| D_range | 24.557 | 6.057 | 1.500 | 25.100 | 40.300 |
| D_B_doctor1 | 12.279 | 3.028 | 0.750 | 12.550 | 20.150 |
| D_B_doctor2 | 18.466 | 4.331 | 0.850 | 19.100 | 29.750 |
| D_B_doctor3 | 18.369 | 4.800 | 1.400 | 18.550 | 30.800 |

### Key Findings

- The mean D_SD is 12.293, with a median of 12.552.
- The interquartile range of D_SD extends from 10.787 to 14.350.
- The minimum D_SD is greater than zero, indicating that no segment has complete agreement among the three scores.
- The mean D_range matches the mean difference between Doctor 3 and Doctor 2 obtained in Stage 2.
- Doctor 1 has the lowest mean first-reader disagreement because Doctor 1 consistently scores between Doctor 2 and Doctor 3.
- These findings do not establish the clinical accuracy of any individual doctor.

## 4. Compatibility with Existing Team Work

The existing quality_analysis.py and load_data.py files from Ceyda's branch were reviewed.

- Both implementations use the same Excel dataset and expert score columns.
- The D_SD calculation uses sample standard deviation with ddof=1 in both implementations.
- Ceyda's D_B formula matches D_B_doctor1.
- The shared sequence_id and source_record_group columns are consistent with the target module.

The target module extends the preliminary calculations by adding D_range, all three first-reader rotations and fold-dependent target functions.

Formula-level compatibility was confirmed. A separate row-by-row comparison with Ceyda's generated target values was not performed.

The existing load_scores() function in eda_scores.py is retained because target generation does not require waveform parsing.

## 5. Fold-Dependent Targets

### D_high

The 80th percentile of D_SD is estimated using the training partition only.

The same threshold is applied to the training and evaluation partitions. Values at or above the threshold are classified as positive. Ties may affect the positive fraction.

### D_adj

Each doctor's mean deviation from the segment mean is estimated using the training partition only.

The learned biases are subtracted from the corresponding doctor scores, and sample standard deviation is recalculated. Corrected scores are not clipped.

Both functions have been implemented and tested using controlled examples.

D_high and D_adj are intentionally excluded from the global targets.csv file to prevent data leakage.

Integration with the actual group-based folds remains pending.

## 6. Data Contract and Leakage Prevention

The results/targets.csv file contains one row per sequence_id and the following columns:

- sequence_id
- source_record_group
- doctor1
- doctor2
- doctor3
- doctoravg
- D_SD
- D_range
- D_B_doctor1
- D_B_doctor2
- D_B_doctor3

The target table and signal feature table must be joined by sequence_id using a validated one-to-one merge.

Expert scores, true doctoravg, disagreement targets, identifiers, group identifiers and split labels must not be included in the Scenario A feature matrix.

Scenario B may additionally use the selected first-reader score.

Training and evaluation partitions must not share source record groups.

## 7. Reproducibility

Run the following commands from the repository root:

    python -m unittest discover -s tests -p test_targets.py -v
    python src/targets.py

All 11 unit tests passed successfully.

The generated CSV file was saved, reloaded and verified. All 3701 segment IDs were unique, and no missing target values were detected.

## 8. Completion Status

Completed:

- Fixed target definitions and calculations
- Full-dataset target generation
- CSV validation
- All 11 unit tests
- Formula compatibility review with Ceyda's work
- Fold-dependent target functions
- Leakage prevention tests on controlled examples

Pending:

- Integration with Alperen's actual folds.csv
- Validation of D_high and D_adj across the actual outer and inner folds
- Final team integration checks

The fixed target generation task for 9 December is complete. The remaining fold-dependent integration belongs to the next Stage 3–4 task.
