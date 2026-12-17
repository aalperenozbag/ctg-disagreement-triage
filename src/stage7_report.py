"""Build separate A and B handoffs and audit each team's outer coverage."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stage7_figures import calibration, explain
from .mine_scenario_b import validate_rotation
from .stage7_table import MATCH, budget_inputs, intervals, reference, summarize, validate
from .stage7_xgb import (FOLD, OUT, ROOT, SCORES, TARGETS_PATH, load_modeling_inputs,
                         rotation, verify_input_hashes)

LINEAR = ["Ridge", "Ridge_Raters", "Logistic"]
BASELINES = ["K0", "K1", "K2", "K3", "M1"]
REPORT = OUT.with_name("alperen-stage7-report")
TEAM_B = OUT.parent / "mine-scenario-b"
TEAM_A = {
    "ceyda-rf-scenario-a": ["RF"],
    "ceyda-cnn-scenario-a": ["CNN"],
    "mine-linear-models": LINEAR,
}


def validate_settings(settings, expected, config):
    if len(settings) != 15 or settings.duplicated(FOLD).any():
        raise ValueError("Invalid model settings")
    groups = expected.groupby(FOLD)
    for row in settings.itertuples():
        part = groups.get_group((row.repeat, row.outer_fold))
        params = json.loads(row.settings)
        if (params["learning_rate"] not in config["learning_rates"]
                or params["max_depth"] not in config["max_depths"]
                or not 1 <= row.trees <= config["max_trees"]
                or not np.isfinite(row.inner_mae)
                or row.seed != part.seed.iloc[0]
                or row.test_size != len(part)
                or row.train_size + row.test_size != expected.sequence_id.nunique()
                or json.loads(row.ensemble_seeds) != list(range(row.seed, row.seed + 5))):
            raise ValueError("Invalid fold metadata")
        np.testing.assert_allclose(row.cutoff, part.cutoff, atol=1e-10)


def read_models(files, reader, expected):
    tables = {}
    for file in files:
        data = pd.read_csv(file, float_precision="round_trip")
        if data.empty or data.model.isna().any():
            raise ValueError(f"Missing model in {file}")
        for name, chunk in data.groupby("model"):
            if name in tables:
                raise ValueError(f"Duplicate model {name}")
            tables[name] = validate(chunk, expected, reader)
    return tables


def team_a(expected):
    """Require the three tracked submissions. Never substitute local checks."""
    models = {}
    for folder, names in TEAM_A.items():
        supplied = read_models([OUT.parent / folder / "predictions.csv.gz"], "", expected)
        if set(supplied) != set(names):
            raise ValueError(f"Wrong model set in {folder}")
        models.update(supplied)
    for name, p in models.items():
        np.testing.assert_allclose(p.y_pred, p.y_score)
        if name == "Ridge_Raters":
            np.testing.assert_allclose(p.S5, p.y_pred)
    return models


def b_folder(name, reader):
    if name in LINEAR:
        return TEAM_B / f"B-{reader}"
    return OUT.parent / f"ceyda-{name.lower()}-scenario-b-{reader}"


def check_team_metrics(name, scores, pred, reader=""):
    if reader:
        folder = b_folder(name, reader)
    else:
        folder = OUT.parent / next(folder for folder, names in TEAM_A.items() if name in names)
    submitted = pd.read_csv(folder / "fold_metrics.csv")
    saved = submitted.loc[submitted.model == name].set_index(FOLD).sort_index()
    actual = scores.set_index(FOLD).sort_index()
    if not actual.index.equals(saved.index):
        raise ValueError(f"Fold mismatch for {name}")
    for metric in ["mae", "rmse", "spearman", "pr_auc_ap"]:
        np.testing.assert_allclose(actual[metric], saved[metric], atol=1e-6)
    if name == "Logistic":
        brier = (pred.probability - pred.D_high).pow(2)
        np.testing.assert_allclose(brier.groupby([pred[k] for k in FOLD]).mean(), saved.brier)


def team_b(reader, folds, targets, expected):
    """Require official reader-specific predictions, settings and search records."""
    manifest = json.loads((TEAM_B / "run.json").read_text())
    if (manifest["status"] != "complete" or manifest["scenario"] != "B"
            or set(manifest["readers"]) != set(SCORES) or not manifest["serialized_predictions_validated"]):
        raise ValueError("Incomplete Scenario B submission")
    folder = TEAM_B / f"B-{reader}"
    tables = [pd.read_csv(folder / filename, float_precision="round_trip")
              for filename in ("predictions.csv.gz", "fold_metrics.csv", "inner_search.csv")]
    models = validate_rotation(*tables, folds, targets.set_index("sequence_id"), reader)
    for name in ("RF", "CNN"):
        folder = b_folder(name, reader)
        run = json.loads((folder / "run.json").read_text())
        required = dict(status="completed", completed_folds=15, reader=reader,
                        model=name, scenario="B", target=f"D_B_{reader}")
        if any(run.get(k) != v for k, v in required.items()):
            raise ValueError(f"Invalid run metadata for {reader} {name}")
        submitted = read_models([folder / "predictions.csv.gz"], reader, expected)
        if set(submitted) != {name}:
            raise ValueError(f"Wrong model in {folder}")
        np.testing.assert_allclose(submitted[name].y_score, submitted[name].y_pred)
        metadata = pd.read_csv(folder / "fold_metrics.csv")
        if any(set(metadata[k]) != {required[k]} for k in ("reader", "model", "scenario", "target")):
            raise ValueError(f"Wrong fold metadata in {folder}")
        actual = metadata.set_index(FOLD).sort_index()
        test = expected.groupby(FOLD)
        if not actual.index.equals(test.size().index):
            raise ValueError(f"Missing or duplicate folds in {folder}")
        np.testing.assert_array_equal(actual.test_size, test.size())
        np.testing.assert_array_equal(actual.train_size, len(targets) - test.size())
        np.testing.assert_array_equal(actual.seed, test.seed.first())
        np.testing.assert_allclose(actual.cutoff, test.cutoff.first(), atol=1e-10, rtol=0)
        models.update(submitted)
    return models


def collect(run, team, reader, expected, folds, targets):
    label = "B-" + reader if reader else "A"
    inputs = [run / label / "predictions.csv.gz"]
    if not reader:
        inputs.append(ROOT / "results/stage-6-full-grid/predictions.csv.gz")
    models = read_models(inputs, reader, expected)
    sources = {m: "stage7" if m == "XGBoost" else "full_grid" for m in models}
    delivered = team_b(reader, folds, targets, expected) if reader else team_a(expected)
    models.update(delivered)
    sources.update(dict.fromkeys(delivered, "team"))
    if team:
        supplied = read_models(sorted((team / label).glob("*.csv.gz")), reader, expected)
        if set(supplied) - set(LINEAR + ["RF", "CNN"]):
            raise ValueError("Unexpected team model")
        models.update(supplied)
        sources.update(dict.fromkeys(supplied, "team"))
    needed = ([] if reader else BASELINES) + ["XGBoost", *LINEAR, "RF", "CNN"]
    if any(m not in models for m in needed if m in BASELINES + ["XGBoost"]):
        raise ValueError("Missing primary input")
    coverage = [dict(rotation=label, model=m, source=sources.get(m, "missing"),
                     rows=len(models[m]) if m in models else 0) for m in needed]
    return models, sources, coverage


def render_table(output, turn3=False):
    lines = [
        "# Table 2. Outer-test model comparison",
        "",
        "Each cell gives the mean ± sample SD across 15 outer folds followed by the "
        "95% source-group bootstrap interval for the mean. The B average first averages "
        "all three readers within each fold and within each paired bootstrap draw.",
        "",
        "K3 is a retrospective reference. M1 is the earlier four-thread feasibility run "
        "of the direct XGBoost family. The two-thread Stage 7 run supplies S4. "
        "Logistic predicts a binary event. A dash marks an inapplicable or undefined metric.",
        "",
        "Scenario A includes the submitted RF, CNN and linear predictions. "
        "Both scenarios use the submitted linear models. Only complete rotations enter the reader mean. "
        "See [coverage](coverage.csv) for the model and reader counts.",
    ]
    labels = ["A"] if turn3 else ["A", "B-reader-mean", *["B-" + reader for reader in SCORES]]
    for label in labels:
        file = output / ("B-reader-mean.csv" if label == "B-reader-mean" else label + "/table2.csv")
        lines.extend(["", "## " + label, "", "| Model | Source | MAE | RMSE | Spearman | AP |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for _, row in pd.read_csv(file).iterrows():
            cells = [row.model, row.source]
            for m in ["mae", "rmse", "spearman", "pr_auc_ap"]:
                value, sd, low, high = [row[m + "_" + s] for s in ("mean", "sd", "low", "high")]
                cell = f"{value:.3f} ± {sd:.3f}" if np.isfinite(value) else "—"
                if np.isfinite(low):
                    cell += f" [{low:.3f}, {high:.3f}]"
                cells.append(cell)
            lines.append("| " + " | ".join(cells) + " |")
    (output / "table2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(run, output, team=None, turn3=False, turn4=False):
    manifest = json.loads((run / "run.json").read_text())
    if manifest["pilot"] or not manifest["complete"]:
        raise ValueError("Use a complete full run")
    verify_input_hashes()
    X, _, folds = load_modeling_inputs()
    targets = pd.read_csv(TARGETS_PATH)
    output.mkdir(parents=True, exist_ok=False)
    coverage, pooled = [], {}
    for reader in ([""] if turn3 else ["", *SCORES]):
        label = "B-" + reader if reader else "A"
        path = output / label
        path.mkdir()
        expected = reference(folds, targets, reader)
        models, sources, rows = collect(run, team, reader, expected, folds, targets)
        coverage.extend(rows)
        direct = models["XGBoost"]
        settings = pd.read_csv(run / label / "fold_metrics.csv")
        validate_settings(settings, expected, manifest["config"])
        test = rotation(X, targets.set_index("sequence_id"), reader)[0]
        loss = test[["fhr_missing_ratio", "ua_missing_ratio"]].sum(axis=1) * 50
        np.testing.assert_allclose(direct.S3, direct.sequence_id.map(loss))
        if not reader:
            # Thread count can change XGBoost subsampling and inner grid selection.
            baseline = models["M1"]
            pd.testing.assert_frame_equal(direct[MATCH], baseline[MATCH])
            diff = (direct.y_pred - baseline.y_pred).abs()
            direct[FOLD].assign(abs_difference=diff).groupby(FOLD).abs_difference.agg(
                ["mean", "max"]).to_csv(path / "m1_reproduction_differences.csv")
        budget = budget_inputs(direct, models.get("Ridge_Raters"), targets, reader)
        budget["S5_source"] = sources.get("Ridge_Raters", "missing")
        budget.to_csv(path / "budget_inputs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        if "Logistic" in models:
            calibration(models["Logistic"], path, label)
            probabilities = models["Logistic"][MATCH + ["scenario", "reader", "D_high", "probability"]]
            probabilities.assign(source=sources["Logistic"]).to_csv(
                path / "probability.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        if not (turn3 or turn4):
            explain(direct, test, run / label, path, label)
        table, all_scores = [], []
        for name, pred in models.items():
            print(label, name, sources[name], flush=True)
            scores, boot = summarize(pred)
            if name in LINEAR + ["RF", "CNN"] and team is None:
                check_team_metrics(name, scores, pred, reader)
            if name == "XGBoost":
                matched = scores.merge(settings, on=FOLD, suffixes=("", "_saved"), validate="1:1")
                for metric in ["mae", "rmse", "spearman", "pr_auc_ap"]:
                    np.testing.assert_allclose(matched[metric], matched[metric+"_saved"], atol=1e-6)
            table.append(dict(model=name, source=sources[name], folds=len(scores), **intervals(scores, boot)))
            all_scores.append(scores.assign(model=name))
            if reader:
                pooled.setdefault(name, []).append((scores, boot, sources[name]))
        pd.DataFrame(table).to_csv(path / "table2.csv", index=False)
        pd.concat(all_scores).to_csv(path / "validated_metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "coverage.csv", index=False)
    if turn3:
        render_table(output, turn3=True)
        return
    means = []
    for name, parts in pooled.items():
        if len(parts) == 3 and len({x[2] for x in parts}) == 1:
            scores = pd.concat([x[0] for x in parts]).groupby(FOLD).mean()
            boot = np.mean([x[1] for x in parts], axis=0)
            means.append(dict(model=name, source=parts[0][2], readers=3, **intervals(scores, boot)))
    pd.DataFrame(means).to_csv(output / "B-reader-mean.csv", index=False)
    render_table(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--team", type=Path, help="Optional rotation folders with team prediction CSV.gz files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--turn3", action="store_true", help="Verify tracked A submissions without local models")
    mode.add_argument("--turn4", action="store_true", help="Rebuild A and B from predictions without TreeSHAP checkpoints")
    args = parser.parse_args()
    if args.turn3 and args.team:
        parser.error("--turn3 uses the tracked team files")
    build(args.run, args.output, args.team, args.turn3, args.turn4)
