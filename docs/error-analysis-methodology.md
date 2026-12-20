# Review-Selection Error Analysis Methodology

## 1. Objective and scope

The objective is to characterize cases in which a trained
disagreement prediction model fails to prioritize segments
with high expert disagreement or prioritizes segments that
do not satisfy the fold-specific high-disagreement definition.

This analysis concerns review prioritization rather than
clinical diagnosis or fetal outcome prediction.

The Turn 4 deliverable is the analysis infrastructure.
Scientific execution and interpretation are reserved for
Turn 6.

## 2. Dataset and evaluation structure

The dataset contains:

- 3,701 CTG segments.
- 1,357 source record groups.
- 1,024 samples per signal channel.
- Three expert ratings per segment.
- FHR, UA and AFM channels.

The official repeated nested cross-validation structure
contains three repeats and five outer folds per repeat.

Each complete experiment contains 11,103 held-out
prediction records corresponding to 3,701 unique segments.

The official group-aware folds are preserved.

Source record groups must not be interpreted as confirmed
patient identifiers.

## 3. Scenario definitions

Scenario A predicts disagreement among the three experts,
represented by the official D_SD target.

Scenario B predicts disagreement between the two remaining
experts when one expert rating is available.

The three Scenario B rotations are:

- doctor1: D_B_doctor1
- doctor2: D_B_doctor2
- doctor3: D_B_doctor3

Scenario A is the primary analysis scenario.
Scenario B is supplementary.

Scenario-specific targets must not be treated as
interchangeable measures.

## 4. Prediction eligibility

Only validated held-out regression predictions are used.

Supported model identities are:

- RF
- CNN
- XGBoost
- Ridge
- Ridge_Raters

Support for an experiment identity does not imply that
the corresponding experiment has been trained or approved.

Logistic classification predictions are excluded from
this regression-oriented error analysis.

Prediction validation checks the official segment identities,
source groups, fold assignments, targets and high-disagreement
labels.

No model is fitted or refitted by the error analysis module.

## 5. High-disagreement definition

D_high is inherited from the official fold-specific
high-disagreement definition.

The threshold is determined using the corresponding
outer-training partition rather than the outer-test data.

The error analysis does not estimate a new threshold
from held-out predictions.

A segment's D_high label may differ across repeats
because training-derived thresholds may differ.

## 6. Review budget

Supported review budgets are:

5%, 10%, 15%, 20%, 30% and 50%.

For an outer-test fold containing n segments and a
percentage budget b:

    k = max(1, floor(n * b / 100))

Exactly k segments are selected within each outer fold.

Selection uses descending y_score.

Equal scores are resolved using ascending sequence_id.

The selection decision does not depend on the true
held-out disagreement label.

The final scientific review budget remains to be selected
and documented before Turn 6 execution.

## 7. Error classification

Each held-out prediction is assigned one of four
mutually exclusive categories:

| Category | D_high | Selected |
|---|---:|---:|
| true_positive | 1 | 1 |
| missed_high | 1 | 0 |
| false_alarm | 0 | 1 |
| true_negative | 0 | 0 |

A missed-high case represents a high-disagreement segment
that was not selected within the review budget.

A false-alarm case represents a selected segment that
does not meet the fold-specific high-disagreement label.

These terms describe review-selection errors rather than
clinical diagnostic errors.

Signed regression error is defined as:

    signed_error = y_pred - y_true

Absolute regression error is defined as:

    absolute_error = abs(y_pred - y_true)

## 8. Fold-level summaries

Each outer fold is summarized separately.

The summary includes:

- Fold size.
- Review budget size.
- True-positive count.
- Missed-high count.
- False-alarm count.
- True-negative count.
- Recall at k.
- Precision at k.

Recall at k is the selected high-disagreement count
divided by the total high-disagreement count.

Precision at k is the selected high-disagreement count
divided by the number of selected segments.

Undefined metrics are retained as missing values rather
than replaced with artificial numerical results.

## 9. Repeat-aware segment aggregation

The three held-out predictions for each segment are
aggregated within the same experiment and review budget.

The aggregation records:

- Number of repeats.
- Number of high-disagreement labels.
- Number of review selections.
- Number of missed-high errors.
- Number of false-alarm errors.
- True disagreement.
- Mean prediction.
- Mean prediction score.
- Mean signed error.
- Segment mean absolute error.
- Mean score rank.

Error frequencies are calculated by dividing the
corresponding error count by three.

Repeated predictions are not interpreted as independent
observations.

## 10. Normalized score rank

The normalized score percentile is calculated within
each outer-test fold:

    percentile = 1 - (rank - 1) / max(n - 1, 1)

The highest-ranked segment receives a percentile of one.

For folds containing more than one segment, the
lowest-ranked segment receives a percentile of zero.

The three fold-specific percentiles are averaged for
each segment.

This reduces the influence of differences in outer-fold
sizes when prioritizing examples.

## 11. Proposed error example selection

The proposed protocol selects up to:

- 20 missed-high examples.
- 20 false-alarm examples.

A candidate must exhibit the corresponding error
in at least one repeat.

Missed-high candidates are ordered by:

1. Descending missed-high count.
2. Descending true disagreement.
3. Ascending mean score percentile.
4. Ascending sequence_id.

False-alarm candidates are ordered by:

1. Descending false-alarm count.
2. Ascending true disagreement.
3. Descending mean score percentile.
4. Ascending sequence_id.

By default, at most one segment from each source
record group is selected within each error category.

The source group restriction promotes diversity
but does not establish patient-level independence.

When fewer eligible candidates are available, all
available eligible candidates are retained without
artificial duplication.

A segment may appear in both error categories if
its fold-specific labels and selections vary across
repeats.

The two selected categories must therefore not be
assumed to be independent samples.

The ranking protocol is deterministic but remains
a proposed scientific selection strategy.

## 12. Signal quality and raw signal alignment

Selected segments are matched to their raw signals
using sequence_id.

The following raw missingness measures are attached:

- fhr_missing_ratio
- ua_missing_ratio
- afm_missing_ratio

The raw signal missingness ratios are independently
compared with the stored quality features.

The comparison uses an absolute tolerance of 1e-10
and zero relative tolerance.

Missing samples are preserved in the raw visualization.

No additional interpolation is performed by the
error analysis visualization module.

## 13. AFM interpretation

AFM contains a constant recorded value where available
in the inspected dataset.

Consequently, AFM is represented as a binary
availability indicator:

- 1: recorded sample available.
- 0: recorded sample missing.

The availability indicator must not be interpreted
as a fetal movement intensity signal.

## 14. Individual example visualization

Each selected example is exported in PNG and PDF format.

The visualization contains three signal panels:

- Raw FHR in beats per minute.
- Raw UA in recorded dataset units.
- Binary AFM availability.

Missing intervals are explicitly represented.

Entirely missing signal channels are identified.

The time axis assumes a sampling frequency of 1 Hz
and is expressed in minutes.

Example metadata and repeat-specific prediction
information accompany the signals.

These visualizations are intended for descriptive
review and possible expert assessment.

They are not diagnostic CTG interpretations.

## 15. Proposed Figure 5

The overview visualization contains:

- True disagreement versus mean predicted disagreement.
- FHR missingness comparison.
- UA missingness comparison.
- AFM missingness comparison.

The missingness panels summarize the selected examples
using distribution summaries and individual observations.

The figure represents selected error cases rather than
the complete dataset.

It must not be used to estimate population-level error
prevalence or establish causal effects of missingness.

The final publication layout and scientific interpretation
remain subject to review.

## 16. Output structure

The default output directory is:

    reports/error_analysis/<experiment_id>/

Each completed run contains:

    manifest.json
    artifact_checksums.csv
    error_records.csv
    fold_error_summary.csv
    segment_error_summary.csv
    selected_examples.csv
    example_repeat_details.csv
    selection_summary.csv
    figures/missed_high/
    figures/false_alarm/
    figures/figure5.png
    figures/figure5.pdf

Individual example figures are created only for
available selected examples.

If no examples are selected, the tabular outputs
are retained and the overview figure is omitted.

Existing output directories are rejected.

Outputs are assembled in a temporary staging
directory and published after checksum validation.

Failed plotting operations are cleaned up without
publishing a completed output directory.

Concurrent writers targeting the same output directory
are not part of the validated execution protocol.

## 17. Command-line interface

Validation without example selection:

    python -m src.error_analysis \
        --predictions <prediction-file> \
        --model RF \
        --scenario A \
        --budget 20 \
        --check-only

Full analysis template for Turn 6:

    python -m src.error_analysis \
        --predictions <prediction-file> \
        --model RF \
        --scenario A \
        --budget 20 \
        --n-per-type 20 \
        --run

Scenario B requires an explicit reader argument:

    --scenario B --reader doctor1

The model and budget in these examples are illustrative
and do not constitute final scientific selections.

The check-only mode validates inputs without selecting
error examples or creating analysis outputs.

The run mode performs error classification, aggregation,
example selection, visualization and artifact export.

## 18. Reproducibility and provenance

The run manifest records:

- Experiment identity.
- Scenario and reader.
- Model and target.
- Review budget.
- Requested example count.
- Source group selection restriction.
- Assumed sampling frequency.
- Creation timestamp.
- Python, NumPy and pandas versions.
- Git commit and branch.
- Git working tree status.
- Input paths and SHA-256 checksums.
- Relevant source paths and SHA-256 checksums.
- Output counts and artifact checksum information.

Input and source hashes are checked before output
publication.

Artifact checksums support integrity verification of
completed outputs.

Checksums establish file integrity, not independent
model-training reproducibility.

## 19. Validation evidence

### Permanent regression tests

The dedicated error analysis test suite contains
43 permanent tests.

All 43 tests passed with:

- Zero failures.
- Zero errors.
- Zero skipped tests.

The tests cover fold classification, repeat aggregation,
example selection, signal alignment, visualization,
output management and CLI argument validation.

### Real prediction validation

Check-only integration validated 14 existing experiments:

- Scenario A: RF, CNN, XGBoost, Ridge and Ridge_Raters.
- Scenario B: RF, CNN and XGBoost across three rotations.

A total of 155,442 held-out prediction records
were validated.

No real error examples were selected.

### Synthetic full CLI integration

Four complete CLI executions were validated using
synthetic prediction scores and official dataset inputs.

The integration covered Scenario A and all three
Scenario B rotations.

The verified totals were:

- 44,412 synthetic prediction records.
- 60 outer-fold summaries.
- 14,804 segment summaries.
- Eight selected examples.
- 24 analysis CSV tables.
- 24 PNG/PDF figures.
- 48 checksummed artifacts.
- 11 protected source and input files.

Check-only isolation, temporary cleanup and input
integrity were verified.

The integration used one example per category
to limit test execution time.

The synthetic outputs were deleted after validation.

The integration does not constitute scientific
error analysis of trained model predictions.

## 20. Limitations and pending decisions

The following limitations must be retained:

- Only three expert ratings are available.
- Source groups are not confirmed patient identifiers.
- No external validation dataset is available.
- Sampling frequency is assumed to be 1 Hz.
- AFM is represented by availability rather than
  movement intensity.
- Selected examples are not a representative random
  sample of all segments.
- Repeated predictions are not independent observations.
- The analysis does not establish causal relationships.
- Clinical expert review has not been completed.
- The final model and review budget remain pending.
- The proposed example ranking protocol requires
  scientific review.
- Figure 5 publication design remains provisional.
- CNN training configuration approval remains pending.
- CPU and MPS training equivalence has not been
  established.

The previous CPU/MPS gradient equivalence test did
not satisfy all proposed numerical comparison criteria.

Successful error analysis validation does not resolve
this separate model-training limitation.

## 21. Turn 4 completion status

Implemented:

- Fold-level review error classification.
- Repeat-aware segment aggregation.
- Deterministic example selection.
- Source group diversity restriction.
- Raw signal and quality feature matching.
- Individual signal visualization.
- Proposed Figure 5 generation.
- CLI validation and execution modes.
- Output provenance and integrity checks.
- Permanent regression tests.
- Synthetic end-to-end integration.

Not executed:

- Scientific error analysis of trained models.
- Final selection of 20 missed-high examples.
- Final selection of 20 false-alarm examples.
- Publication-ready Figure 5 interpretation.
- Clinical expert assessment.

The infrastructure is prepared for Turn 6 execution.

Full repository regression status: PASS.

All 272 repository tests passed in 239.296 seconds, with zero failures, zero errors and zero skipped tests.


## 22. Real error analysis execution record

### 22.1 Execution status

The scientific error analysis was executed on
December 18, 2026, using existing held-out predictions.

The remaining experimental task was completed
without additional model training.

The pending execution items listed in Section 21
describe the historical Turn 4 status and are
superseded by this execution record.

### 22.2 Selected configuration

- Model: Random Forest.
- Channel condition: Full.
- Scenario: A.
- Target: D_SD.
- Review budget: 20%.
- Requested examples: 20 per error category.
- Source group diversity restriction: enabled.
- Model retraining: none.

The model and budget were selected before inspecting
the real error examples.

The configuration remains subject to academic approval.

### 22.3 Input validation

All official input checksum validations passed:

- Workbook.
- Folds.
- Targets.
- Features.
- Configuration.

The analysis preserved the official repeated nested
cross-validation structure and validated:

- 11,103 held-out prediction records.
- 3,701 unique segments.
- 1,357 source record groups.
- 15 outer folds.

### 22.4 Real example selection

The existing deterministic selection protocol was
applied without modifying the ranking criteria.

The completed analysis selected:

- 20 missed-high segments.
- 20 false-alarm segments.
- 40 unique segments.
- 39 distinct source record groups.
- 120 repeat-specific detail records.

All 40 selected examples exhibited their corresponding
error type across all three cross-validation repeats.

No segment appeared in both error categories.

One source record group was represented in both
categories by different segments.

The within-category source group diversity restriction
was satisfied for all selected examples.

### 22.5 Review-selection performance

Across the repeated held-out prediction records:

| Category | Count |
|---|---:|
| True positive | 1873 |
| Missed high | 343 |
| False alarm | 343 |
| True negative | 8544 |

Mean outer-fold Recall@20%: 0.847175.

Mean outer-fold Precision@20%: 0.844570.

Repeated predictions are not independent observations.

### 22.6 Artifact generation and verification

The real analysis generated:

- Six analysis CSV tables.
- 40 individual PNG plots.
- 40 individual PDF plots.
- Figure 5 in PNG and PDF formats.
- Artifact checksum table.
- Run manifest.

All 88 checksummed artifacts passed verification.

The original analysis outputs were preserved during
the subsequent descriptive review.

### 22.7 Individual descriptive review

All 40 selected examples received individual
descriptive signal annotations.

The annotations were matched to official segment
identifiers and stored with prediction errors and
existing numerical signal features.

Additional descriptive statistics were calculated
directly from the selected examples.

The review produced:

- individual_case_review.csv
- error_pattern_summary.csv

These annotations are not clinically validated
CTG interpretations.

### 22.8 Scientific findings

The selected false-alarm examples exhibited:

- Higher mean FHR missingness.
- Higher mean FHR standard deviation.
- Longer maximum missing intervals on average.

The selected missed-high examples exhibited:

- A higher mean percentage of FHR values above 160 bpm.
- Larger mean absolute prediction errors.

Prolonged constant UA regions were observed in both
categories.

AFM missingness remained high in both categories.

These findings are descriptive and restricted to the
selected examples. They do not establish causality,
population-level differences or clinical diagnoses.

### 22.9 Reproducibility and artifact locations

Original analysis:

    reports/error_analysis/rf-scenario-a-budget-20/

Additional descriptive review:

    reports/error_analysis_review/rf-scenario-a-budget-20/

Scientific findings:

    docs/error-analysis-findings.md

See [Scientific Findings](error-analysis-findings.md)
for detailed results, individual examples, Figure 5
caption and limitations.

### 22.10 Completion status

Completed:

- Real held-out prediction validation.
- Deterministic selection of 40 error examples.
- Individual signal visualization.
- Figure 5 generation.
- Artifact integrity verification.
- Individual descriptive review.
- Numerical pattern summaries.
- Scientific findings documentation.

Pending:

- Academic approval of model and review budget.
- Independent clinical expert assessment.
- Final publication figure approval.
- Final manuscript integration.

The technical and descriptive analysis tasks are
complete. No additional model training is required
for this completed configuration.


---

## Supplementary Methodology: XGBoost Error Analysis

### Existing prediction source

XGBoost predictions were obtained from:

`results/2026-12-16/alperen-stage7/A/predictions.csv.gz`

The analysis used Scenario A and the D_SD target,
with review budgets of 20% and 10%.

No additional model training was performed.

### Input and ranking validation

The workbook, folds, targets, features, and
configuration passed input checksum validation.

Fold and target files were accepted as
line-ending-equivalent where applicable.

The prediction table contained 11,103 held-out
records covering 3,701 segments and three repeats.

The y_score and S4 rankings produced identical
selected sets at both review budgets.

Small numerical differences between these score
representations were observed, but they did not
change the selected records at either budget.

### Review-selection procedure

The existing error-analysis implementation was reused.

Within each outer fold, the review capacity was:

`k = max(1, floor(n * budget / 100))`

Records were ranked by descending y_score,
with ascending sequence_id as the deterministic
tie-breaking rule.

High-disagreement labels were inherited from the
existing held-out prediction outputs.

The selection procedure did not use observed
targets to rank records.

### Matched model comparison

RF and XGBoost prediction records were joined
using sequence_id and repeat with one-to-one
validation.

Source record groups, outer folds, observed targets,
and high-disagreement labels were checked.

All prediction and ranking scores were finite.

Shared and model-specific missed-high and
false-alarm records were calculated within each
outer fold at the common 20% review budget.

### Case selection and descriptive review

The existing deterministic case-selection procedure
was retained, including error persistence,
ranking criteria, and source-group diversity.

The 20% XGBoost configuration contained:

- 20 missed-high cases.
- 20 false-alarm cases.

All selected cases in both categories exhibited
their corresponding error across all three repeats.

The 10% XGBoost configuration contained:

- 20 missed-high cases.
- 5 false-alarm cases.

All selected missed-high cases exhibited errors
across all three repeats.

The five false-alarm cases included one case with
one error, two cases with two errors, and two
cases with three errors across the repeats.

No cases were artificially duplicated.

Selected examples were joined with the final
90-feature dataset using sequence_id and
one-to-one validation.

Fifteen quantitative metrics were summarized
for each error category.

Summary statistics included the number of cases,
valid observations, mean, median, standard
deviation, minimum, and maximum.

Individual notes were generated using measured
signal-quality and prediction-error characteristics.

The notes are AI-assisted feature-based descriptions,
not independent clinical assessments.

The RF descriptive annotations were also AI-assisted.

Individual XGBoost visual review remains pending.

### Reproducibility and output integrity

The following artifact counts were independently
checked against the experiment checksum tables:

| Experiment | Verified artifacts |
|---|---:|
| RF 20% | 88 |
| XGBoost 20% | 88 |
| XGBoost 10% | 58 |
| Total | 234 |

Artifact byte counts and SHA-256 hashes passed
validation.

Quantitative review outputs were stored separately
from the original experiment artifacts.

Each XGBoost review directory contains an individual
case table and a 30-row descriptive summary table.

The original experiment artifacts were not modified
during quantitative review generation.

### Interpretation constraints

The analysis is descriptive.

Selected cases are not representative random samples,
and repeated prediction records are not independent.

No clinical diagnosis, causal interpretation,
or statistical superiority claim is established.

Independent clinical validation, individual XGBoost
visual review, final academic approval, manuscript
integration, figure approval, and publication
permissions remain pending.
