# CTG Week 1 plan for Alperen

My first-week goals are to review studies on prioritizing segments for a second opinion and to make sure each team member can read the same workbook with Python 3.11. Across the project, I am responsible for grouped splits, the K0–K3 and M1 comparisons, saving test predictions, and evaluating second-review budgets. I will write the modeling and evaluation sections and present the model comparison and review-budget curve. See pages 2–5 of the five-week CTG work plan.

## Five-day plan

| Day | Task | Deliverable |
| --- | --- | --- |
| 1 | Check repository visibility, folder structure, and the workbook. | Verified private repository and a local copy of the workbook |
| 2 | Create the Python 3.11 environment, install the pinned dependencies, and run the workbook check. | Setup commands and verification output |
| 3 | Review studies on second opinions, expert disagreement prediction, and review under capacity limits. | [Literature entries](second-opinion-literature-review.md) for Mine’s shared matrix |
| 4 | Once Ceyda’s loader and data dictionary are ready, load the same workbook in each team member’s environment and compare the outputs. | Setup verification by Mine, Ceyda, and Alperen |
| 5 | Review the shared matrix and research gap with Mine. Record the verification results and open items. | Weekly GitHub update, dated work log, and one-page team summary |

The schedule uses relative days. Mine compiles the shared literature matrix and research-gap note. Ceyda prepares the workbook loader and the 11-column data dictionary.

## Reproduce the workbook check

Use the shared workbook at `data/raw/CTG_dataset_Zenodo_revised.xlsx`. On Windows, run these commands from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src/check_dataset.py
```

Expect 11 columns, 3,701 segments, 1,357 source recording groups, and 1,024 samples per segment in each of the FHR, UA, and AFM channels. The `source_record_group` field identifies the source recording. Patient-level independence cannot be verified from the workbook.

## Work log for 27 November 2026

- Verified that the GitHub repository is private.
- Set up Python 3.11.9 and ran `pip check` successfully. The workbook check confirmed 3,701 segments, 1,357 source recording groups, 11 columns, and 1,024 samples per channel. The original benchmark has 2,368 training, 592 validation, and 741 test segments.
- Verified that the source workbook and local copy share the SHA-256 checksum `490ae0246f40ffb023672484964f396f0377490234feda7edee77ce1e0531837`.
- The dataset package README lists `10.5281/zenodo.22050449` as the version-specific DOI. The project README lists `10.5281/zenodo.22894097`. Ceyda will need to confirm the version to cite, since neither record could be accessed during the check.
- At the end-of-week check, each team member will share their Python version and workbook check output. The shared deliverables are the literature matrix, research-gap note, loader, and data dictionary.

## Source group audit for 6 December 2026

The shared workbook contains 3,701 segments from 1,357 source recording groups. Groups contain 1 to 40 segments, with a mean of 2.727. In the supplied `benchmark_split`, 278 distinct source recording groups appear in more than one split. The pairwise overlaps are 169 for train/validation, 201 for train/test, and 122 for validation/test. A group can contribute to multiple pairwise counts.

The supplied split is unsuitable for an evaluation that requires disjoint source recording groups. The planned evaluation will build new folds using `source_record_group`.

## Progress and grouped validation for 11 December 2026

- The shared workbook path and pinned Python 3.11 dependencies are in `main`. The source group audit found 201 groups shared by the supplied train and test splits.
- `src/split_data.py` sorts inputs by `sequence_id` and assigns folds with shuffled `GroupKFold` and seeds 42, 43, and 44. It assigns five outer folds and three inner folds within each outer training partition. Segments from one source recording stay together at both levels. The three outer partitions have different group memberships.
- The shared `results/folds.csv` contains 55,515 assignments covering 3,701 segments across 15 outer folds. Each segment appears in the outer test set once per repetition. The checks found zero overlapping source groups across training and evaluation partitions.
- `src/train.py` provides fold-local preprocessing and produces predictions with the shared identifiers and model fields. The K0 smoke test produced 11,103 held-out predictions. Each prediction equals the mean `D_SD` of the corresponding outer training partition, with `D_high` computed using that partition's 80th percentile.
- Team checks remain open. Run the shared loader on all three computers, align Mine's targets and Ceyda's features by `sequence_id`, and confirm the supervisor has received the benchmark overlap finding.
