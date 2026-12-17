"""Validate shared strategy inputs and prepare descriptive Table 3 point estimates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .budget_metrics import BUDGETS, budget_to_k, top_k_indices
from .stage7_report import REPORT, collect
from .stage7_table import budget_inputs, reference
from .stage7_xgb import (FOLD, OUT, ROOT, SCORES, TARGETS_PATH, load_modeling_inputs,
                         verify_input_hashes)

STRATEGIES = ["S0", "S1", "S2", "S3", "S4", "S5", "oracle"]
METRICS = ["recall_at_k", "precision_at_k", "mean_selected_disagreement"]
KEYS = ["budget_pct", "strategy"]
OUTPUT = ROOT / "results/2026-12-17/alperen-turn5"


def evaluate_fold(part):
    """Use fractional S0 inclusion counts and check each published rank."""
    n = len(part)
    high = part.D_high.to_numpy()
    truth = part.oracle.to_numpy()
    positives = high.sum()
    order = {}
    for strategy in STRATEGIES[1:]:
        ids = top_k_indices(part[strategy], part.sequence_id, n)
        np.testing.assert_array_equal(part[strategy + "_rank"].to_numpy()[ids], np.arange(1, n+1))
        order[strategy] = ids
    for budget in BUDGETS:
        k = budget_to_k(n, budget)
        weights = part[f"S0_p{budget}"].to_numpy()
        if not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
            raise ValueError("Invalid random inclusion probabilities")
        np.testing.assert_allclose(weights.sum(), k, rtol=0, atol=1e-9)
        for strategy in STRATEGIES:
            if strategy == "S0":
                hits, total = weights @ high, weights @ truth
            else:
                chosen = order[strategy][:k]
                hits, total = high[chosen].sum(), truth[chosen].sum()
            yield dict(budget_pct=budget, strategy=strategy, n=n, k=k, hits=hits,
                       positives=positives, recall_at_k=hits / positives if positives else np.nan,
                       precision_at_k=hits / k, mean_selected_disagreement=total / k)


def summarize(records):
    """Equal fold means. Average the three B readers within each matched fold."""
    group = ["rotation", *FOLD, *KEYS]
    expected = pd.MultiIndex.from_product(
        [["A", *SCORES], range(1, 4), range(1, 6), BUDGETS, STRATEGIES], names=group)
    actual = pd.MultiIndex.from_frame(records[group])
    if not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual)):
        raise ValueError("Incomplete or duplicate rotation, fold, budget or strategy")
    data = records[group + METRICS]
    b = data[data.rotation != "A"].groupby(FOLD + KEYS)[METRICS]
    averages = b.mean().where(b.count() == len(SCORES)).reset_index()
    combined = pd.concat([data, averages.assign(rotation="B-mean")], ignore_index=True)
    grouped = combined.groupby(["rotation", *KEYS])[METRICS]
    summary = grouped.mean().where(grouped.count() == 15).reset_index()
    baseline = summary[summary.strategy == "S0"].set_index(["rotation", "budget_pct"]).recall_at_k
    summary = summary.join(baseline.rename("random_recall"), on=["rotation", "budget_pct"])
    summary["recall_gain_pp"] = 100 * (summary.recall_at_k - summary.random_recall)
    summary["recall_ratio"] = summary.recall_at_k / summary.random_recall.replace(0, np.nan)
    return summary


def write_table(summary, path):
    lines = ["# Table 3 · Recall at each review budget", "",
             "Descriptive estimates pending the team’s paired bootstrap intervals and Holm tests. "
             "Values are percentages of high-disagreement segments captured. Oracle uses observed "
             "disagreement and serves only as a retrospective reference.", "",
             "Each fold has equal weight. B-mean averages the three first readers within each fold. "
             "A and B have different targets. S0 averages 1,000 random permutations per fold.", ""]
    for label in ["A", "B-mean", *SCORES]:
        section = summary[summary.rotation == label]
        table = section.pivot(index="budget_pct", columns="strategy", values="recall_at_k")
        lines += [f"## {label}", "", "| Budget | " + " | ".join(STRATEGIES) + " |",
                  "| ---: |" + " ---: |" * len(STRATEGIES)]
        for budget in BUDGETS:
            values = [table.loc[budget, s] for s in STRATEGIES]
            cells = [f"{v:.2%}" if pd.notna(v) else "—" for v in values]
            lines.append(f"| {budget}% | " + " | ".join(cells) + " |")
        lines += [""]
    lines += ["## Comparison with random selection at 10% capacity", "",
              "Gain is the difference in mean recall in percentage points. Ratio divides mean "
              "recall by mean S0 recall. A zero denominator gives an undefined ratio.", "",
              "| Rotation | Strategy | Recall | S0 | Gain (pp) | Ratio |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary.query("budget_pct == 10 and strategy in ['S4', 'S5']").itertuples():
        ratio = f"{row.recall_ratio:.2f}×" if pd.notna(row.recall_ratio) else "—"
        lines.append(f"| {row.rotation} | {row.strategy} | {row.recall_at_k:.2%} | "
                     f"{row.random_recall:.2%} | {row.recall_gain_pp:+.2f} | {ratio} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(output):
    verify_input_hashes()
    signals, _, folds = load_modeling_inputs()
    targets = pd.read_csv(TARGETS_PATH)
    loss = signals[["fhr_missing_ratio", "ua_missing_ratio"]].sum(axis=1, min_count=2) * 50
    rows, hashes = [], {}
    for reader in ["", *SCORES]:
        label = f"B-{reader}" if reader else "A"
        path = REPORT / label / "budget_inputs.csv.gz"
        hashes[str(path.relative_to(ROOT).as_posix())] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_csv(path, float_precision="round_trip")
        ref = reference(folds, targets, reader)
        models, _, _ = collect(OUT, None, reader, ref, folds, targets)
        direct = models["XGBoost"]
        np.testing.assert_allclose(direct.S3, direct.sequence_id.map(loss))
        rebuilt = budget_inputs(direct, models["Ridge_Raters"], targets, reader)
        rebuilt["S5_source"] = "team"
        pd.testing.assert_frame_equal(frame, rebuilt, check_exact=False, rtol=0, atol=1e-10)
        for (repeat, fold), part in frame.groupby(FOLD):
            rows.extend(dict(rotation=reader or "A", repeat=repeat, outer_fold=fold, **r)
                        for r in evaluate_fold(part))
    records = pd.DataFrame(rows)
    summary = summarize(records)
    output.mkdir(parents=True, exist_ok=False)
    records.to_csv(output / "fold_check.csv", index=False)
    summary.to_csv(output / "point_estimates.csv", index=False)
    write_table(summary, output / "table3.md")
    manifest = dict(status="point_estimates_pending_team_inference", input_sha256=hashes,
                    budget_pct=list(BUDGETS), strategies=STRATEGIES, rows=len(records),
                    s0_draws=1000, rounding="floor, minimum one", tie_break="ascending sequence_id")
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args().output)
