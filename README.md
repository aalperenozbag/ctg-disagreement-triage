# CTG — Predicting Expert Disagreement

Can cardiotocography (CTG) signals help predict which segments experts will score differently? This academic project evaluates whether those predictions can help prioritize segments for a second opinion when review capacity is limited.

The project uses retrospective data to evaluate a review workflow. Implementation and experiments are planned, and results will be added after validation.

## Data and prediction scenarios

The [CTG dataset on Zenodo](https://doi.org/10.5281/zenodo.22894097) is the data source specified in the project brief. The brief describes **3,701 segments from 1,357 source recordings**, each with three expert scores and 1,024 samples per channel at 1 Hz. The channels are fetal heart rate (FHR), uterine activity (UA), and fetal movement (AFM).

| Scenario | Inputs available at prediction time | Target |
| --- | --- | --- |
| A — Before the first reading | FHR, UA, and AFM signals | Sample standard deviation of the three expert scores |
| B — After the first reading | CTG signals and the first expert's score | Mean absolute difference between the first score and the other two scores. Each expert takes a turn as the first reader. |

Dataset access, attribution, and reuse are governed by the terms in the Zenodo record.

## Planned experiments

1. **Measure expert agreement.** Summarize score distributions, estimate agreement with the intraclass correlation coefficient (ICC) and Krippendorff's alpha, and visualize pairwise differences with Bland–Altman plots.
2. **Extract signal and quality features.** Compute features for each CTG channel, cross-channel events, missingness, and artifacts. Measure signal quality before interpolation and inspect detected events on 10 sample segments.
3. **Compare models on identical folds.** Compare the full-feature XGBoost model with a constant prediction, a signal-quality model, and a rule based on the expert mean score predicted from signals. The observed three-expert mean is reserved for a retrospective reference analysis.
4. **Simulate limited second-review capacity.** Rank held-out segments using predicted disagreement and compare it with random selection, a middle-score rule, model uncertainty, and signal loss. Evaluate review budgets of **5%, 10%, 15%, 20%, 30%, and 50%**.

### Evaluation and reproducibility

- Split by `source_record_group` so segments from the same recording stay together. Use five outer folds, three inner folds for model selection, and three repetitions with recorded seeds.
- Learn preprocessing parameters and the high-disagreement cutoff within each training partition. In Scenario A, the cutoff is the training partition's 80th percentile of score standard deviation.
- Report MAE, RMSE, Spearman correlation, and PR-AUC for high disagreement. Report recall@k and precision@k in the budget experiment, along with group-bootstrap confidence intervals.
- Save fold assignments, experiment settings, and held-out predictions so figures and tables can be regenerated.

## Planned repository layout

| Path | Purpose |
| --- | --- |
| `data/raw/` | Local copy of the source data |
| `data/processed/` | Parsed signals and derived features |
| `src/` | Data loading, feature extraction, training, and evaluation |
| `docs/` | Research notes and manuscript materials |
| `tests/` | Checks for data processing, grouped splits, and evaluation |
| `config/` | Experiment settings and reproducibility parameters |
| `notebooks/` | Exploratory analysis and visual checks |
| `results/` | Fold assignments, predictions, and metrics |
| `figures/` | Figures for the manuscript and presentation |
| `data_dictionary.md` | Dataset fields and definitions |
| `requirements.txt` | Pinned Python dependencies |

## Development setup

The project targets **Python 3.11**. `requirements.txt` pins the direct dependencies for workbook reading, analysis, modeling, and plotting.

From the repository root, create a virtual environment and install the pinned dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The shared workbook path is `data/raw/CTG_dataset_Zenodo_revised.xlsx`. Run the check below to validate the workbook, summarize source recording groups, and check for overlap in the original benchmark split.

```powershell
.\.venv\Scripts\python.exe src/check_dataset.py --group-histogram figures/segments-per-source-group.png
```

See the [Week 1 handoff](docs/alperen-week-1.md) for the team schedule and the expected output.

## Grouped folds and the K0 baseline

The shared `results/folds.csv` assigns each segment to train or test in each outer fold. On outer training rows, `inner_fold` identifies the inner validation fold. Outer test rows have an empty `inner_fold`. The three repetitions use seeds `42`, `43`, and `44`, and each repetition has five outer folds and three inner folds per outer training partition. Every model uses these shared assignments.

Run the commands below to regenerate the folds and run the Scenario A K0 smoke test.

```powershell
.\.venv\Scripts\python.exe src/split_data.py
.\.venv\Scripts\python.exe src/train.py
```

K0 predicts the mean training-set `D_SD` for every segment in the corresponding outer test fold. The smoke test derives `D_SD` as the sample standard deviation of the three workbook scores. Each outer training partition sets its own 80th-percentile cutoff for `D_high`. Predictions are saved locally to `results/preds_k0.csv`.

When shared team outputs are available, pass their paths with `--targets` and `--features` to use the shared `D_SD` values and check that the feature table covers the same segment IDs. The feature check validates alignment. K0 uses its training target mean as the prediction.

The [Scenario A feasibility notes](docs/stage-6-feasibility.md) contain the K0–K3 and M1 commands, the signal feature contract, and the preliminary outer-fold comparison.

The [shared training API](docs/shared-training-api.md) defines the fold adapter and prediction schema for Random Forest, CNN, and other disagreement regressors.

## Five-week roadmap

| Week | Milestone |
| --- | --- |
| 1 | Literature matrix, research-gap summary, reproducible environment, and data dictionary |
| 2 | Exploratory analysis, expert agreement estimates, and target definitions |
| 3 | Grouped fold assignments, signal features, and baseline prototype |
| 4 | Feasibility comparison and supervisor review to select the primary scenario |
| 5 | Second-review budget results, English manuscript draft, and final presentation |

## Team

| Member | Responsibilities |
| --- | --- |
| Mine | Literature review, expert agreement, statistical evaluation, and manuscript discussion |
| Ceyda | Signal preprocessing, feature extraction, quality analysis, and figures |
| Alperen | Grouped validation, model comparison, second-review budget evaluation, and reproducibility |

All three team members contribute to the manuscript and present their work. The manuscript follows IMRaD and uses the TRIPOD+AI checklist for reporting.

Use English for repository documentation, filenames, code comments, and commit messages.
