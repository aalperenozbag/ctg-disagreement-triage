# Second opinions and review prioritization

**27 November 2026 · Alperen’s contribution to the shared literature matrix**

The preliminary search covered studies published from 2016 to 2026 in PubMed, conference proceedings, and open preprint archives. Search terms included `cardiotocography/CTG`, `second opinion/second review`, `interobserver disagreement`, `learning to defer`, and `workload/budget`. The selected studies address direct disagreement prediction, second opinions in clinical workflows, or review under capacity constraints.

| Study | Data and method | Relevance to CTG |
| --- | --- | --- |
| Raghu et al. (2019) | Compares direct prediction of expert disagreement with rankings based on classifier uncertainty in medical imaging. | The closest methodological precedent for comparing disagreement-based and uncertainty-based rankings. [ICML](https://proceedings.mlr.press/v97/raghu19a.html) |
| Raghu et al. (2019) | Formulates the allocation of cases to human reviewers under limited capacity as an optimization problem. | Provides a framework for comparing strategies across review budgets. Its objective is combined human and model performance. [Preprint](https://arxiv.org/abs/1903.12220) |
| Mozannar and Sontag (2020) | Develops a method that learns when a model should make a prediction and when it should defer to a human expert. | Introduces a framework for deferral based on expected expert accuracy. [ICML](https://proceedings.mlr.press/v119/mozannar20b.html) |
| Alves et al. (2024) | Studies deferral to multiple experts with individual workload limits. The fraud detection experiments use synthetic experts. | Models capacity explicitly. The CTG project measures how many high-disagreement segments are captured when a fixed number of segments can be selected. [TMLR](https://openreview.net/pdf?id=TAvGZm2Rqb) |
| DeSalvo et al. (2025) | Develops deferral methods that limit the cost of querying multiple experts during training. | Shows how a budget can limit expert queries during training. The CTG project applies its budget to second reviews on held-out segments. [Preprint](https://arxiv.org/abs/2510.26706) |
| INFANT Collaborative Group (2017) | Uses a randomized trial to evaluate computerized support for intrapartum CTG interpretation against neonatal outcomes. | Provides clinical context for CTG decision support. Its outcome is neonatal health. [PubMed](https://pubmed.ncbi.nlm.nih.gov/28341515/) |
| *Cardiotocography in practice* (2023) | Qualitative study of clinicians’ experiences reviewing CTG recordings with colleagues and seeking second opinions. | Describes how second opinions fit into the clinical workflow. [BMJ Open](https://doi.org/10.1136/bmjopen-2022-068162) |
| *Large-scale analysis of interobserver agreement* (2024) | Uses an online tool to measure interobserver agreement in intrapartum CTG interpretation. | Provides context for measuring differences among CTG readers. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10865637/) |

## Research gap

Prior work covers direct prediction of expert disagreement and deferral under capacity constraints. This project asks whether predicting disagreement among three continuous expert scores from CTG signals can help capture high-disagreement segments at second-review budgets of 5% to 50%. Evaluation uses held-out folds grouped by source recording. The published dataset benchmark predicts `doctoravg`, while this project estimates how far apart the expert scores are.

The preliminary search did not identify a study that combines this CTG disagreement target with a second-review budget experiment. The team’s shared search will check this finding. If it identifies a close match, compare the prediction target, grouping unit, and budget metrics before discussing it with the supervisor.
