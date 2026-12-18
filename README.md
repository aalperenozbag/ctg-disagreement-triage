# CTG disagreement triage

How many high-disagreement cardiotocography (CTG) segments can a team identify if it can review only a fraction of the recordings? We evaluated ranking strategies on held-out segments from a retrospective dataset. With a **10% review budget**, the direct XGBoost ranking captured **49.58%** of high-disagreement segments in the primary scenario. Random selection captured 9.97% on average over 1,000 permutations.

[Model comparison](results/2026-12-16/alperen-stage7-report/table2.md) · [Review budgets](results/2026-12-17/alperen-turn5/table3.md) · [Budget curves](reports/turn5_budget_final/findings.md) · [Error analysis](docs/error-analysis-findings.md) · [Reproduction checks](reports/alperen-reproduction-2026-12-18.md)

## What the models predict

The [Fırat CTG dataset](https://doi.org/10.5281/zenodo.22894097) contains 3,701 segments from 1,357 source-record groups. Each segment has three expert scores and 1,024 samples at 1 Hz for fetal heart rate (FHR), uterine activity (UA) and fetal movement (AFM).

| Scenario | Available inputs | Target | S4 recall at 10% (95% CI) |
| --- | --- | --- | --- |
| A, primary | Signals only | Sample standard deviation of three scores | 49.58% (46.38–53.45%) |
| B, supplementary | Signals and one known score | Mean absolute distance from the known score to the other two scores | 49.45% (46.44–53.40%) |

Each reader takes a turn as the first reader in B. We average the three rotations within matched folds. The targets differ, so the two recalls cannot establish the benefit of a first reading. These results describe a review workflow in one dataset. Source-record groups have not been verified as patient identifiers. The study has no external validation or clinical outcome endpoint.

## Reproduce the results

Use **Python 3.11** from the repository root. The examples use Windows PowerShell. On macOS or Linux, create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python` for the Python commands.

### 1. Set up a fresh environment

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $python -m pip install -r requirements.txt
& $python -m pip check
```

[requirements.txt](requirements.txt) pins direct dependencies. The [environment snapshot](docs/reproduction-windows-py311.txt) records the complete package versions from the Windows verification run. For that specific environment, add `-c docs/reproduction-windows-py311.txt` to the install command.

### 2. Prepare the local data

Obtain the workbook from the [dataset record](https://doi.org/10.5281/zenodo.22894097) and follow its attribution and reuse terms. Place it at `data/raw/CTG_dataset_Zenodo_revised.xlsx`. Keep the workbook and derived signal cache local.

```powershell
& $python -m src.check_dataset
& $python -m src.load_data
```

The second command creates `data/processed/firat_ctg.pkl` from the workbook. The CNN tests require this cache even when exercising synthetic folds. Generate it locally from the trusted source. The [features](data/processed/features.csv), [targets](results/targets.csv) and [fold assignments](results/folds.csv) are already tracked.

The original benchmark splits share 278 source groups. To check how this study keeps groups together and reproduce the training-mean baseline (K0), run the optional commands below. They leave the published folds in place.

```powershell
& $python -m src.split_data --output .venv/folds.csv
& $python -m src.train --folds .venv/folds.csv --features data/processed/features.csv --output .venv/k0.csv
```

### 3. Rebuild Tables 2 and 3 without retraining

```powershell
& $python -m src.reproduce_tables --output .venv/reproduction
```

Choose a fresh output directory for each run. The command refuses to overwrite an existing directory. It recomputes model metrics and grouped intervals from held-out predictions, rebuilds the strategy inputs and budget metrics, and checks the results against the published files. For Table 3 it reuses the saved paired bootstrap draws to verify intervals, differences, Holm adjustments and the final figure data.

- `models/table2.md` contains the model comparison. Rotation subdirectories include calibration curves and Brier scores.
- `table3.md` contains the final budget results. The separate `budget-preview/` directory holds intermediate point estimates.

### 4. Reproduce Figure 5 and the error examples

The exploratory error analysis uses the **full-channel Random Forest in Scenario A at a 20% budget**. The opening result uses XGBoost at 10%. Keep these experiments separate when comparing results.

```powershell
& $python -m src.error_analysis --predictions results/2026-12-16/ceyda-rf-scenario-a/predictions.csv.gz --model RF --scenario A --budget 20 --n-per-type 20 --output .venv/errors --run
```

Use a new output directory. This rebuilds six data tables, [Figure 5](reports/error_analysis/rf-scenario-a-budget-20/figures/figure5.pdf) and 40 case plots from the submitted predictions and local signals. The [individual observations](reports/error_analysis_review/rf-scenario-a-budget-20/individual_case_review.csv) and [pattern summaries](reports/error_analysis_review/rf-scenario-a-budget-20/error_pattern_summary.csv) are separate review files.

Across 15 folds, mean recall was 84.72% and mean precision was 84.46%. Of 11,103 repeated test predictions, 343 high-disagreement records were missed and 343 selected records were below the threshold. The examples cover 20 persistent misses and 20 persistent false alarms across 39 source groups. Each selected segment showed the same error in all three repetitions. These examples are descriptive and await expert assessment.

### 5. Run the tests

```powershell
& $python -m unittest discover -s tests -v
```

Use discovery from `tests` so the shared test fixtures are importable. The full suite includes CPU-intensive RF and CNN checks. For a shorter check of the final handoffs, run the following command.

```powershell
& $python -m unittest tests.test_final_integration tests.test_dec17_validation tests.test_turn5_reconcile tests.test_h3_delivery tests.test_error_delivery
```

On Windows, the [Git attributes](.gitattributes) preserve LF endings for H3 files whose exact bytes are recorded in the published manifest. Use a fresh checkout when verifying the release. Do not regenerate expected checksums to silence a failure.

## Experimental design

- **Validation.** Three repetitions (seeds 42, 43, 44) use five grouped outer folds and three inner folds. Each segment appears in one outer test fold per repetition. The high-disagreement label includes scores at or above the outer training 80th percentile of the corresponding target.
- **Model selection.** The [configuration](config/feasibility.json) records the 90 signal features and XGBoost grid. The [Stage 7 manifest](results/2026-12-16/alperen-stage7/run.json) records the executed configuration, versions, thread count and input hashes. See the [model protocol](docs/stage7-alperen.md) for the distinction between M1 and the S4 fit.
- **Review capacity.** Rank within each test fold at 5%, 10%, 15%, 20%, 30% and 50%. Round capacity down, retain at least one segment and break ties by ascending sequence ID. Recall is undefined for a fold with no positives.
- **Uncertainty.** The budget analysis uses 2,000 paired source-group bootstrap draws and pointwise 95% intervals. Holm adjustment covers four contrasts across six budgets per rotation and metric. There is no direct S4 versus S5 test.

| Strategy | Ranking rule |
| --- | --- |
| S0 | Random review. The tables distinguish permutation means from the analytical expectation used for the plotted interval. |
| S1 | Proximity of the predicted three-reader mean to the outer training median of observed means. In B the ensemble also receives the known score. |
| S2 | Sample variance across five predictions of the three-reader mean |
| S3 | Mean raw FHR and UA missing percentage |
| S4 | Direct XGBoost prediction of disagreement |
| S5 | Disagreement computed from predicted reader scores, retaining the known score in B |
| Oracle | Observed disagreement, for retrospective reference only |

## Additional analyses and training

| Question | Evidence |
| --- | --- |
| How do missingness and prediction error relate? | [H3 analysis](reports/h3_analysis/findings.md) |
| How much disagreement remains after reader bias correction? | [H4 analysis](docs/mine/bias-correction-h4.md) |
| Do alternative targets or cutoffs change the findings? | [Sensitivity analysis](docs/mine/sensitivity-analysis.md) |
| What do the signal channels contribute? | [RF and CNN channel ablation](docs/channel-ablation-findings.md) |
| Which features drive XGBoost predictions? How well are probabilities calibrated? | [TreeSHAP, calibration and Brier scores](reports/alperen-2026-12-17-validation.md) |

To refit Stage 7 XGBoost and regenerate TreeSHAP plots, use two new directories. This optional path trains models and requires substantially more time than table reproduction. It uses the other models’ submitted predictions.

```powershell
& $python -m src.stage7_xgb --full --jobs 4 --threads 2 --output .venv/xgb-fit
& $python -m src.stage7_report --run .venv/xgb-fit --output .venv/xgb-report
```

See the [data dictionary](docs/data_dictionary.md), [signal processing method](docs/signal-processing-method.md), [feature definitions](docs/feature-dictionary.md), [feasibility runs](docs/stage-6-feasibility.md) and [shared training API](docs/shared-training-api.md) for upstream procedures.

## Team

| Member | Responsibilities |
| --- | --- |
| Mine | Agreement, statistical evaluation, linear models and sensitivity analyses |
| Ceyda | Signal processing, RF and CNN experiments, channel ablation and figures |
| Alperen | Grouped validation, XGBoost, model comparison, review budgets and reproducibility |
