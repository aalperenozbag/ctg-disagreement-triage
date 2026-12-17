"""Reconcile Table 3 with the published bootstrap and final figure data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/2026-12-17/alperen-turn5"
BUDGETS = [5, 10, 15, 20, 30, 50]
STRATEGIES = ["S0", "S1", "S2", "S3", "S4", "S5", "oracle"]
METRICS = ["recall_at_k", "precision_at_k", "mean_selected_disagreement"]
ROTATIONS = {"A": "A", "B-reader-mean": "B-mean",
             **{f"B-doctor{i}": f"doctor{i}" for i in range(1, 4)}}
KEY = ["rotation", "budget_pct", "strategy"]


MINE = OUT.parent / "mine-budget-analysis"
FINAL = ROOT / "reports/turn5_budget_final"


def read_results(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    frame["rotation"] = frame.rotation.map(ROTATIONS)
    if frame.rotation.isna().any():
        raise ValueError(f"Unknown rotation in {path}")
    return frame


def verify_figures(summary, pairs, points):
    checksums = pd.read_csv(FINAL / "artifact_checksums.csv").set_index("file", verify_integrity=True)
    for stem in ("figure3_scenario_a", "scenario_b_budget_recall"):
        for ext in ("pdf", "png"):
            name = f"{stem}.{ext}"
            if hashlib.sha256((FINAL / name).read_bytes()).hexdigest() != checksums.at[name, "sha256"]:
                raise ValueError(f"Figure checksum mismatch: {name}")

    for name, rotations in [("plot_data.csv", ["A", "B-mean"]),
                            ("reader_level_results.csv", ["doctor1", "doctor2", "doctor3"])]:
        expected = summary[summary.rotation.isin(rotations)].copy()
        expected["recall_at_k"] = expected.estimate
        expected["plot_estimate"] = expected.estimate.where(
            expected.strategy != "S0", expected.ci_reference_estimate)
        compare(expected, read_results(FINAL / name), KEY,
                [col for col in expected if col not in KEY])

    primary = pairs[pairs.rotation.isin(["A", "B-mean"])]
    keys = ["rotation", "budget_pct", "metric", "candidate", "baseline"]
    compare(primary, read_results(FINAL / "primary_holm_comparisons.csv"), keys,
            [col for col in pairs if col not in keys])
    ratios = read_results(MINE / "relative_to_random.csv")
    subset = ratios.query("budget_pct == 10 and strategy in ['S4', 'S5']")
    compare(subset, read_results(FINAL / "relative_improvement_10pct.csv"), KEY,
            [col for col in ratios if col not in KEY])
    compare(points.query("budget_pct == 10 and strategy in ['S4', 'S5']"), subset, KEY,
            ["recall_ratio"])


def compare(left, right, keys, columns):
    a, b = [df.set_index(keys, verify_integrity=True).sort_index()[columns]
            for df in (left, right)]
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-10, rtol=0)


def holm(p):
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    return np.minimum(adjusted, 1)[np.argsort(order)]


def reconcile():
    points = pd.read_csv(OUT / "point_estimates.csv")
    folds = read_results(MINE / "fold_metrics.csv").rename(columns={"test_size": "n"})
    compare(pd.read_csv(OUT / "fold_check.csv"), folds, KEY + ["repeat", "outer_fold"],
            ["n", "k", "positives"] + METRICS)
    summary = read_results(MINE / "budget_summary.csv")
    pairs = read_results(MINE / "paired_comparisons.csv")
    for df in (summary, pairs):
        if not (df.n_boot.eq(2000) & df.n_valid.eq(2000) & df.ci_available).all():
            raise ValueError("Incomplete bootstrap results")
    expected = folds[folds.strategy == "S0"].copy()
    expected["recall"] = expected.k / expected.n
    expected = expected.groupby(KEY, as_index=False).recall.mean()
    readers = expected[expected.rotation != "A"]
    mean = readers.groupby(KEY[1:], as_index=False).recall.mean().assign(rotation="B-mean")
    reference = pd.concat([expected, mean]).rename(columns={"recall": "ci_reference_estimate"})
    compare(reference, summary.query("strategy == 'S0' and metric == 'recall_at_k'"),
            KEY, ["ci_reference_estimate"])
    long = points.melt(id_vars=KEY, value_vars=METRICS, var_name="metric", value_name="estimate")
    compare(long, summary, KEY + ["metric"], ["estimate"])
    ci, tests = [], []
    with np.load(MINE / "bootstrap_draws.npz") as draws:
        np.testing.assert_allclose(draws["B-reader-mean"],
                                   np.mean([draws[f"B-doctor{i}"] for i in range(1, 4)], axis=0))
        for source, rotation in ROTATIONS.items():
            sample = draws[source]
            estimates = points[points.rotation == rotation].set_index(["budget_pct", "strategy"])
            for m, metric in enumerate(METRICS):
                family = []
                for b, budget in enumerate(BUDGETS):
                    for j, strategy in enumerate(STRATEGIES):
                        bounds = np.quantile(sample[:, j, b, m], [.025, .975])
                        ci.append([rotation, budget, strategy, metric, *bounds])
                    for candidate in ("S4", "S5"):
                        for baseline in ("S1", "S2"):
                            delta = (estimates.at[(budget, candidate), metric]
                                     - estimates.at[(budget, baseline), metric])
                            diff = (sample[:, STRATEGIES.index(candidate), b, m]
                                    - sample[:, STRATEGIES.index(baseline), b, m])
                            p = (1 + np.count_nonzero(abs(diff - delta) >= abs(delta))) / 2001
                            family.append([rotation, budget, metric, candidate, baseline,
                                           delta, *np.quantile(diff, [.025, .975]), p])
                for row, adj in zip(family, holm([r[-1] for r in family])):
                    tests.append([*row, adj, adj <= .05, len(family)])
    bounds = ["ci_low", "ci_high"]
    compare(pd.DataFrame(ci, columns=KEY + ["metric"] + bounds), summary, KEY + ["metric"], bounds)
    keys = ["rotation", "budget_pct", "metric", "candidate", "baseline"]
    cols = ["difference", *bounds, "p_raw", "p_holm", "reject_holm_0_05", "holm_family_size"]
    compare(pd.DataFrame(tests, columns=keys + cols), pairs, keys, cols)
    recall = summary.query("metric == 'recall_at_k'")
    contrasts = pairs.query("metric == 'recall_at_k'")
    verify_figures(recall, contrasts, points)
    return recall, contrasts


def render(summary, pairs):
    lines = ["# Table 3 · Recall by review budget", "",
             "Recall in percent with pointwise 95% percentile intervals from 2,000 paired source-group bootstrap draws. "
             "Folds have equal weight. Supplementary B averages three readers within fold. A and B have different targets.", "",
             "S0 (MC) averages 1,000 permutations. S0 (expected) and its interval use conditional random recall given fold capacity. "
             "The figures use S0 (expected). The oracle uses observed disagreement and is retrospective.", ""]
    for rotation in ROTATIONS.values():
        lines.extend([f"## {rotation}", "", "| Budget | S0 (MC) | S0 (expected) | " + " | ".join(STRATEGIES[1:]) + " |",
                      "|" + " ---: |" * 9])
        data = summary[summary.rotation == rotation].set_index(["budget_pct", "strategy"])
        for budget in BUDGETS:
            cells = []
            for strategy in STRATEGIES:
                r = data.loc[(budget, strategy)]
                estimate = r.estimate
                if strategy == "S0":
                    cells.append(f"{100*estimate:.2f}")
                    estimate = r.ci_reference_estimate
                cells.append(f"{100*estimate:.2f} [{100*r.ci_low:.2f}, {100*r.ci_high:.2f}]")
            lines.append(f"| {budget}% | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## Paired recall differences", "",
                  "Differences and unadjusted 95% intervals are in percentage points. "
                  "Two-sided centered bootstrap p-values use a plus-one correction and Holm adjustment "
                  "across four contrasts and six budgets separately for each rotation and metric. "
                  "No direct S4 versus S5 test was supplied.", "",
                  "| Scenario | Budget | Contrast | Difference [95% CI] | Holm p |",
                  "| --- | ---: | --- | ---: | ---: |"])
    for r in pairs[pairs.rotation.isin(["A", "B-mean"])].itertuples():
        lines.append(f"| {r.rotation} | {r.budget_pct}% | {r.candidate} − {r.baseline} | "
                     f"{100*r.difference:.2f} [{100*r.ci_low:.2f}, {100*r.ci_high:.2f}] | {r.p_holm:.6f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    table = render(*reconcile())
    (OUT / "table3.md").write_text(table, encoding="utf-8")
    path = OUT / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(status="reconciled_with_final_figures", bootstrap_draws=2000,
                    inference=MINE.relative_to(ROOT).as_posix(), figures=FINAL.relative_to(ROOT).as_posix())
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
