# Turn 5 — Budget–Recall Visualization Methodology

## 1. Objective

Evaluate disagreement-based review prioritization
under limited review budgets using existing
held-out model predictions.

Scenario A is the primary analysis.
Scenario B is a supplementary reader-rotation analysis.

No models were retrained for this visualization stage.

## 2. Experimental design

- Dataset: 3,701 CTG segments.
- Source groups: 1,357.
- Three repeated group-aware outer cross-validation runs.
- Five outer folds per repeat.
- Fifteen outer evaluation folds per rotation.
- Scenario A and three Scenario B reader rotations.
- 11,103 held-out records per rotation.
- 44,412 held-out records across all four rotations.

Repeated predictions are not independent observations.

## 3. Review budgets

The evaluated review budgets are:

5%, 10%, 15%, 20%, 30%, and 50%.

For an outer test fold containing n segments,
the selection size is:

k = max(1, floor(n * budget / 100))

Selection is performed independently within each
outer test fold.

## 4. Ranking strategies

| Strategy | Description |
|---|---|
| S0 | Random selection using 1,000 random rankings |
| S1 | Proximity to the outer-training doctoravg median |
| S2 | Ensemble prediction variance |
| S3 | Signal missingness |
| S4 | Direct disagreement prediction |
| S5 | Disagreement derived from predicted rater scores |
| Oracle | Ranking using true disagreement |

Oracle is a non-deployable reference strategy.

The updated S1 strategy uses the training median
rather than a fixed score of 50.

## 5. Ranking and tie handling

Strategies are ranked by descending score.

Ties are resolved by ascending sequence_id.

For S0, selection frequencies from the random
rankings are used to calculate expected metrics.

## 6. Evaluation metrics

Recall@k = selected high-disagreement segments /
all high-disagreement segments in the outer test fold.

Precision@k = selected high-disagreement segments / k.

Mean selected disagreement is the average true
disagreement among selected segments.

Scenario A uses D_SD.
Scenario B uses the corresponding D_B target.

High-disagreement labels use the predefined
outer-training threshold.

Recall is undefined when a fold contains no
high-disagreement segments.

## 7. Aggregation

Scenario A point estimates use equal-weight
averaging across the fifteen outer folds.

For Scenario B, the three reader-level metrics
are averaged within matched outer folds.

The resulting fold-level reader means are then
averaged across the fifteen outer folds.

Reader-specific results are retained separately.

Incomplete partitions are not silently averaged.

## 8. Relative improvement

Relative improvement over random selection is:

100 * (Recall_strategy / Recall_random - 1)

Absolute recall gain is reported separately
in percentage points.

The relative improvement is undefined when
random recall equals zero.

The primary descriptive comparison uses
the 10% review budget.

## 9. Figure design

Figure 3 presents Scenario A.

A separate supplementary figure presents
the Scenario B reader mean.

Both figures use:

- Identical budget values and axis scales.
- All seven ranking strategies.
- Distinct colors, markers and line styles.
- Percentage-based recall axes.
- PNG output at 300 DPI.
- PDF output.
- Explicit preliminary labeling.

Confidence interval shading is supported
by the visualization module.

## 10. Independent numerical validation

The original Turn 5 point estimates were reproduced.

Independent calculations used elementwise
multiplication and summation rather than matmul.

Validated results:

- 2,520 fold-level metric records.
- 210 aggregated point-estimate records.
- 84 plotted Scenario A and B-mean records.
- 126 reader-specific records.
- 10 relative improvement records.

All independent numerical comparisons matched
within an absolute tolerance of 1e-10.

## 11. Software validation

The visualization implementation is located in:

src/turn5_figures.py

Permanent unit tests are located in:

tests/test_turn5_figures.py

Validation results:

- 24 new visualization tests passed.
- 5 existing Turn 5 table tests passed.
- 29 total targeted tests passed.
- Eight original preview artifacts passed
  checksum verification.

Synthetic confidence intervals were used only
in temporary test directories.

They are not empirical research results.

## 12. Numerical warnings

RuntimeWarning messages were observed in
the existing Turn 5 matmul calculation:

- divide by zero
- overflow
- invalid value

The independently calculated fold metrics
and point estimates matched the saved results.

The underlying cause of these warnings has
not been established.

Warnings were not suppressed.

Shared team implementation was not modified.

## 13. Pending statistical inference

The current figures contain descriptive
point estimates only.

Final figures require validated team outputs
for source-group bootstrap confidence intervals.

The planned inference includes:

- 2,000 bootstrap replicates.
- 95% confidence intervals.
- Paired strategy comparisons.
- Holm multiple-comparison correction.

The actual confidence interval schema and
statistical outputs must be verified before
integration.

Synthetic CI tests do not establish the validity
of the final statistical inference.

## 14. Scientific limitations

- Repeated cross-validation predictions are dependent.
- Oracle uses true disagreement and is not deployable.
- High recall does not establish clinical benefit.
- Results do not establish diagnostic accuracy.
- Scenario B reader averaging may conceal
  reader-specific differences.
- External clinical validation is unavailable.
- Statistical superiority cannot be concluded
  from preliminary point estimates alone.

## 15. Current status

Visualization infrastructure: implemented.

Preliminary Scenario A figure: validated.

Preliminary Scenario B figure: validated.

Relative improvement: validated.

Targeted unit tests: passed.

Final confidence intervals and Holm comparisons:
pending team statistical outputs.
