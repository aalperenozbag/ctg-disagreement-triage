"""1D CNN for CTG expert disagreement regression."""

import argparse
import copy
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

if __package__:
    from .cnn_data import CTGNormalizer, get_signal_rows, load_raw_signals
    from .evaluation_metrics import score_predictions
    from .prepare_modeling_dataset import (
        CONFIG_PATH, get_inner_fold, get_outer_fold, load_modeling_inputs, verify_input_hashes,
    )
    from .train import MODEL_PREDICTION_COLUMNS, run_grouped_model
else:
    from cnn_data import CTGNormalizer, get_signal_rows, load_raw_signals
    from evaluation_metrics import score_predictions
    from prepare_modeling_dataset import (
        CONFIG_PATH, get_inner_fold, get_outer_fold, load_modeling_inputs, verify_input_hashes,
    )
    from train import MODEL_PREDICTION_COLUMNS, run_grouped_model

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "results/stage-7/cnn"
MODEL_NAME = "CNN"



# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

LEARNING_RATE = 0.001
DROPOUT = 0.3
PATIENCE = 15
BATCH_SIZE = 32
CROP_LENGTH = 900
SEED = 42


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# DATASET AND AUGMENTATION
# --------------------------------------------------

class CTGDataset(Dataset):

    def __init__(
        self,
        X,
        y,
        augment=False,
    ):

        self.X = torch.as_tensor(
            X, dtype=torch.float32
        )

        self.y = torch.as_tensor(
            np.array(y, dtype=np.float32, copy=True),
            dtype=torch.float32,
        )

        self.augment = augment

    def __len__(self):

        return len(self.y)

    def __getitem__(self, index):

        signal = self.X[index].clone()
        target = self.y[index]

        if self.augment:

            max_start = (
                signal.shape[-1] - CROP_LENGTH
            )

            start = random.randint(
                0, max_start
            )

            signal = signal[
                :, start:start + CROP_LENGTH
            ]

            # Amplitude augmentation:
            # FHR and UA only.
            for channel in (0, 1):

                scale = random.uniform(
                    0.95, 1.05
                )

                signal[channel] *= scale

            # AFM availability mask is unchanged.

        return signal, target


# --------------------------------------------------
# CNN ARCHITECTURE
# --------------------------------------------------

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=7,
                padding=3,
            ),

            nn.BatchNorm1d(out_channels),

            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

        )

    def forward(self, x):

        return self.block(x)


class CTGCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 128),

        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.regressor = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(DROPOUT),

            nn.Linear(128, 1),

        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.regressor(x)

        return x.squeeze(-1)


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
):

    model.train()

    total_loss = 0.0

    for signals, targets in loader:

        signals = signals.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(signals)

        loss = criterion(
            predictions,
            targets,
        )

        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() * len(targets)
        )

    return total_loss / len(loader.dataset)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

@torch.no_grad()
def predict(model, loader, device):

    model.eval()

    predictions = []
    targets = []

    for signals, y in loader:

        signals = signals.to(device)

        output = model(signals)

        predictions.append(
            output.cpu().numpy()
        )

        targets.append(y.numpy())

    return (
        np.concatenate(predictions),
        np.concatenate(targets),
    )


# --------------------------------------------------
# EARLY STOPPING
# --------------------------------------------------

def fit_model(
    model,
    train_loader,
    validation_loader,
    device,
    max_epochs,
):

    criterion = nn.HuberLoss(delta=1.0)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_mae = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0

    history = []

    for epoch in range(1, max_epochs + 1):

        start = perf_counter()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )

        prediction, target = predict(
            model,
            validation_loader,
            device,
        )

        val_mae = float(
            np.mean(
                np.abs(target - prediction)
            )
        )

        elapsed = perf_counter() - start

        history.append({
            "epoch": epoch,
            "train_huber_loss": train_loss,
            "validation_mae": val_mae,
            "seconds": elapsed,
        })

        print(
            f"Epoch {epoch:03d} | "
            f"Loss={train_loss:.4f} | "
            f"Val MAE={val_mae:.4f} | "
            f"Seconds={elapsed:.2f}",
            flush=True,
        )

        if val_mae < best_mae:

            best_mae = val_mae
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            stale_epochs = 0

        else:

            stale_epochs += 1

        if stale_epochs >= PATIENCE:

            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("No valid model state")

    model.load_state_dict(best_state)

    return history, best_epoch, best_mae


# --------------------------------------------------
# ARCHITECTURE CHECK
# --------------------------------------------------

def check_model():

    model = CTGCNN()

    model.eval()

    print(model)

    with torch.no_grad():

        for length in (1024, 900):

            x = torch.randn(4, 3, length)

            y = model(x)

            assert y.shape == (4,)
            assert torch.isfinite(y).all()

            print(
                f"Input: {tuple(x.shape)} | "
                f"Output: {tuple(y.shape)} - PASS"
            )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)
    print("Model training performed: NO")
    print("CNN ARCHITECTURE CHECK: PASS")


# --------------------------------------------------
# CPU PILOT
# --------------------------------------------------

def run_pilot(epochs, threads, device_name="cpu"):

    torch.set_num_threads(threads)

    device = torch.device(device_name)

    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")

    verify_input_hashes()

    _, y, folds = load_modeling_inputs()

    raw, sequence_ids = load_raw_signals()

    assert set(sequence_ids) == set(y.index)

    outer_train, _ = get_outer_fold(
        folds, 1, 1
    )

    train, validation = get_inner_fold(
        outer_train, 1
    )

    seed = int(outer_train["seed"].iloc[0])

    set_seed(seed)

    X_train_raw = get_signal_rows(
        raw,
        sequence_ids,
        train.index,
    )

    X_val_raw = get_signal_rows(
        raw,
        sequence_ids,
        validation.index,
    )

    normalizer = CTGNormalizer()

    X_train = normalizer.fit_transform(
        X_train_raw
    )

    X_val = normalizer.transform(
        X_val_raw
    )

    y_train = y.loc[train.index]
    y_val = y.loc[validation.index]

    train_dataset = CTGDataset(
        X_train,
        y_train,
        augment=True,
    )

    val_dataset = CTGDataset(
        X_val,
        y_val,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = CTGCNN().to(device)

    print(f"\n--- CNN {device_name.upper()} PILOT ---")

    print("Device:", device)
    print("Threads:", threads)
    print("Training samples:", len(train))
    print("Validation samples:", len(validation))
    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Maximum epochs:", epochs)
    print("Batch size:", BATCH_SIZE)
    print("Normalization:", normalizer.settings())

    start = perf_counter()

    history, best_epoch, best_mae = fit_model(
        model,
        train_loader,
        val_loader,
        device,
        epochs,
    )

    fit_seconds = perf_counter() - start

    start = perf_counter()

    prediction, target = predict(
        model,
        val_loader,
        device,
    )

    predict_seconds = perf_counter() - start

    config = json.loads(
        CONFIG_PATH.read_text()
    )

    cutoff = float(
        y_train.quantile(
            config["high_quantile"]
        )
    )

    high = (
        y_val.to_numpy() >= cutoff
    ).astype(int)

    metrics = score_predictions(
        target,
        high,
        prediction,
    )

    print("\n--- CNN PILOT RESULTS ---")

    print("Best epoch:", best_epoch)
    print("Best validation MAE:", best_mae)
    print("Epochs completed:", len(history))
    print("Fit seconds:", round(fit_seconds, 4))

    print(
        "Mean epoch seconds:",
        round(
            np.mean([
                row["seconds"]
                for row in history
            ]),
            4,
        ),
    )

    print(
        "Predict seconds:",
        round(predict_seconds, 4),
    )

    for name, value in metrics.items():

        print(f"{name}: {value:.6f}")

    print("Outer test used: NO")
    print(f"CNN {device_name.upper()} PILOT: COMPLETE")


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------


def run_nested_cv(
    epochs,
    threads,
    device_name="cpu",
    synthetic_inputs=None,
    output_path=None,
    resume=False,
):

    torch.set_num_threads(threads)

    device = torch.device(device_name)

    if device_name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available")

    if synthetic_inputs is None:

        verify_input_hashes()

        _, y, folds = load_modeling_inputs()

        raw, sequence_ids = load_raw_signals()

    else:

        raw, sequence_ids, y, folds = synthetic_inputs

    assert set(sequence_ids) == set(y.index)

    if __package__:
        from .experiment_utils import (
            build_manifest,
            collect_source_paths,
            initialize_experiment,
            save_fold_checkpoint,
            load_fold_checkpoint,
            atomic_write_json,
            atomic_write_csv,
            utc_now,
        )
        from .split_data import DEFAULT_PATH
        from .cnn_data import RAW_PATH
    else:
        from experiment_utils import (
            build_manifest,
            collect_source_paths,
            initialize_experiment,
            save_fold_checkpoint,
            load_fold_checkpoint,
            atomic_write_json,
            atomic_write_csv,
            utc_now,
        )
        from split_data import DEFAULT_PATH
        from cnn_data import RAW_PATH

    persistent = (
        synthetic_inputs is None
        or output_path is not None
    )

    if resume and not persistent:
        raise ValueError("Resume requires output storage")

    if output_path is None:
        output_path = OUTPUT_PATH

    output_path = Path(output_path)

    if persistent:

        input_paths = {
            "workbook": DEFAULT_PATH,
            "features": ROOT / "data/processed/features.csv",
            "folds": ROOT / "results/folds.csv",
            "targets": ROOT / "results/targets.csv",
            "config": CONFIG_PATH,
            "stage6_manifest": ROOT / "results/stage-6/run.json",
            "raw_signals": RAW_PATH,
            **collect_source_paths(ROOT),
        }

        settings = {
            "device": device_name,
            "threads": threads,
            "max_epochs": epochs,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT,
            "crop_length": CROP_LENGTH,
            "loss": "Huber",
            "huber_delta": 1.0,
            "optimizer": "Adam",
            "selection_metric": "inner_mae",
            "epoch_selection": "median_inner_best",
            "afm_representation": "availability_mask",
            "synthetic_test": synthetic_inputs is not None,
        }

        if synthetic_inputs is not None:

            import hashlib

            digest = hashlib.sha256()

            for array in (
                raw,
                sequence_ids.to_numpy(),
                y.to_numpy(),
            ):
                array = np.ascontiguousarray(array)
                digest.update(str(array.shape).encode())
                digest.update(str(array.dtype).encode())
                digest.update(array.tobytes())

            digest.update(
                y.index.to_numpy().tobytes()
            )

            digest.update(
                folds.to_csv(index=False).encode()
            )

            settings["synthetic_sha256"] = (
                digest.hexdigest()
            )

        manifest = build_manifest(
            root=ROOT,
            model=MODEL_NAME,
            settings=settings,
            input_paths=input_paths,
        )

        manifest = initialize_experiment(
            output_path,
            manifest,
            resume=resume,
        )

        manifest["status"] = "running"

        atomic_write_json(
            output_path / "run.json",
            manifest,
        )

    config = json.loads(CONFIG_PATH.read_text())

    targets = (
        folds[["sequence_id", "source_record_group"]]
        .drop_duplicates()
        .copy()
    )

    targets["D_SD"] = targets["sequence_id"].map(y)

    group_lookup = targets.set_index(
        "sequence_id"
    )["source_record_group"]

    history_records = []
    settings_records = []
    normalization_records = []
    inner_records = []

    def make_loader(X, labels, training):

        return DataLoader(
            CTGDataset(
                X,
                labels,
                augment=training,
            ),
            batch_size=BATCH_SIZE,
            shuffle=training,
            num_workers=0,
        )

    def fit_fold(fold):

        started = perf_counter()

        metadata = {
            "scenario": "A",
            "reader": "",
            "model": MODEL_NAME,
            "repeat": fold.repeat,
            "outer_fold": fold.outer_fold,
            "seed": fold.seed,
        }

        outer_train = pd.DataFrame({
            "inner_fold": fold.inner_folds,
            "source_record_group": group_lookup.loc[
                fold.train_y.index
            ],
        }, index=fold.train_y.index)

        best_epochs = []
        best_losses = []

        for inner_fold in (1, 2, 3):

            train, validation = get_inner_fold(
                outer_train,
                inner_fold,
            )

            set_seed(fold.seed)

            normalizer = CTGNormalizer()

            X_train = normalizer.fit_transform(
                get_signal_rows(
                    raw, sequence_ids, train.index
                )
            )

            X_val = normalizer.transform(
                get_signal_rows(
                    raw, sequence_ids, validation.index
                )
            )

            train_loader = make_loader(
                X_train,
                fold.train_y.loc[train.index],
                True,
            )

            val_loader = make_loader(
                X_val,
                fold.train_y.loc[validation.index],
                False,
            )

            model = CTGCNN().to(device)

            history, best_epoch, best_mae = fit_model(
                model,
                train_loader,
                val_loader,
                device,
                epochs,
            )

            best_epochs.append(best_epoch)
            best_losses.append(best_mae)

            inner_records.append({
                **metadata,
                "inner_fold": inner_fold,
                "best_epoch": best_epoch,
                "best_mae": best_mae,
                "train_size": len(train),
                "validation_size": len(validation),
            })

            normalization_records.append({
                **metadata,
                "phase": "inner",
                "inner_fold": inner_fold,
                **normalizer.settings(),
            })

            for row in history:

                history_records.append({
                    **metadata,
                    "phase": "inner",
                    "inner_fold": inner_fold,
                    **row,
                })

            del model, train_loader, val_loader
            del X_train, X_val

        selected_epochs = int(
            np.median(best_epochs)
        )

        assert selected_epochs >= 1

        # Refit using only outer training records.

        set_seed(fold.seed)

        normalizer = CTGNormalizer()

        X_train = normalizer.fit_transform(
            get_signal_rows(
                raw,
                sequence_ids,
                fold.train_y.index,
            )
        )

        train_loader = make_loader(
            X_train,
            fold.train_y,
            True,
        )

        model = CTGCNN().to(device)

        criterion = nn.HuberLoss(delta=1.0)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        for epoch in range(1, selected_epochs + 1):

            start = perf_counter()

            loss = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
            )

            history_records.append({
                **metadata,
                "phase": "outer_refit",
                "inner_fold": None,
                "epoch": epoch,
                "train_huber_loss": loss,
                "validation_mae": None,
                "seconds": perf_counter() - start,
            })

        normalization_records.append({
            **metadata,
            "phase": "outer_refit",
            "inner_fold": None,
            **normalizer.settings(),
        })

        # Outer test: inference only.

        X_test = normalizer.transform(
            get_signal_rows(
                raw,
                sequence_ids,
                fold.test_ids,
            )
        )

        test_loader = make_loader(
            X_test,
            np.zeros(len(fold.test_ids)),
            False,
        )

        prediction, _ = predict(
            model,
            test_loader,
            device,
        )

        assert np.isfinite(prediction).all()

        elapsed = perf_counter() - started

        settings_records.append({
            **metadata,
            "target": "D_SD",
            "selected_epochs": selected_epochs,
            "inner_best_epochs": json.dumps(best_epochs),
            "inner_mae": float(np.mean(best_losses)),
            "max_epochs": epochs,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dropout": DROPOUT,
            "crop_length": CROP_LENGTH,
            "device": device_name,
            "threads": threads,
            "adapter_seconds": elapsed,
        })

        print(
            f"Repeat {fold.repeat}, "
            f"Outer {fold.outer_fold}: "
            f"Selected epochs={selected_epochs}, "
            f"Seconds={elapsed:.2f}",
            flush=True,
        )

        return pd.DataFrame(
            {"y_pred": prediction},
            index=fold.test_ids,
        )

    all_tables = {
        "predictions.csv.gz": [],
        "fold_metrics.csv": [],
        "model_settings.csv": [],
        "training_history.csv": [],
        "normalization_settings.csv": [],
        "inner_validation.csv": [],
    }

    fold_pairs = sorted(
        folds.groupby(["repeat", "outer_fold"]).groups
    )

    assert len(fold_pairs) == 15

    for repeat, outer_fold in fold_pairs:

        checkpoint = None

        if persistent:
            checkpoint = load_fold_checkpoint(
                output_path,
                repeat,
                outer_fold,
            )

        if checkpoint is not None:

            print(
                f"Repeat {repeat}, Outer {outer_fold}: "
                "checkpoint loaded",
                flush=True,
            )

        else:

            history_records.clear()
            settings_records.clear()
            normalization_records.clear()
            inner_records.clear()

            pred_df, metrics_df = run_grouped_model(
                folds,
                targets,
                fit_fold,
                model=MODEL_NAME,
                scenario="A",
                reader="",
                target="D_SD",
                high_quantile=config["high_quantile"],
                only_folds={(repeat, outer_fold)},
            )

            settings_df = pd.DataFrame(
                settings_records
            )

            metrics_df = metrics_df.merge(
                settings_df,
                on=[
                    "scenario", "reader", "model",
                    "repeat", "outer_fold", "seed",
                    "target",
                ],
                validate="one_to_one",
            )

            checkpoint = {
                "predictions.csv.gz": pred_df,
                "fold_metrics.csv": metrics_df,
                "model_settings.csv": settings_df,
                "training_history.csv": pd.DataFrame(
                    history_records
                ),
                "normalization_settings.csv": pd.DataFrame(
                    normalization_records
                ),
                "inner_validation.csv": pd.DataFrame(
                    inner_records
                ),
            }

            if persistent:

                save_fold_checkpoint(
                    output_path,
                    repeat,
                    outer_fold,
                    checkpoint,
                )

                print(
                    f"Repeat {repeat}, Outer {outer_fold}: "
                    "checkpoint saved",
                    flush=True,
                )

        if set(checkpoint) != set(all_tables):
            raise ValueError(
                "Checkpoint table schema mismatch"
            )

        expected = folds.loc[
            folds["repeat"].eq(repeat)
            & folds["outer_fold"].eq(outer_fold)
            & folds["outer_role"].eq("test"),
            "sequence_id",
        ]

        predictions = checkpoint["predictions.csv.gz"]

        assert list(predictions.columns) == MODEL_PREDICTION_COLUMNS
        assert predictions["sequence_id"].is_unique
        assert set(predictions["sequence_id"]) == set(expected)

        assert len(checkpoint["fold_metrics.csv"]) == 1
        assert len(checkpoint["model_settings.csv"]) == 1
        assert len(checkpoint["inner_validation.csv"]) == 3
        assert len(checkpoint["normalization_settings.csv"]) == 4

        for name, table in checkpoint.items():

            assert not table.empty
            assert table["repeat"].eq(repeat).all()
            assert table["outer_fold"].eq(outer_fold).all()

            all_tables[name].append(table)

        if persistent:

            manifest["completed_folds"] = len(
                all_tables["fold_metrics.csv"]
            )

            atomic_write_json(
                output_path / "run.json",
                manifest,
            )

    combined = {
        name: pd.concat(tables, ignore_index=True)
        for name, tables in all_tables.items()
    }

    results = {
        "predictions": combined["predictions.csv.gz"],
        "metrics": combined["fold_metrics.csv"],
        "settings": combined["model_settings.csv"],
        "history": combined["training_history.csv"],
        "normalization": combined["normalization_settings.csv"],
        "inner_validation": combined["inner_validation.csv"],
    }

    assert len(results["predictions"]) == len(y) * 3
    assert len(results["metrics"]) == 15
    assert len(results["inner_validation"]) == 45
    assert len(results["normalization"]) == 60

    assert not results["predictions"].duplicated(
        ["sequence_id", "repeat"]
    ).any()

    if persistent:

        for name, table in combined.items():

            atomic_write_csv(
                output_path / name,
                table,
            )

        summary = results["metrics"][
            ["mae", "rmse", "spearman", "pr_auc_ap"]
        ].agg(["mean", "std", "count"])

        atomic_write_csv(
            output_path / "model_summary.csv",
            summary.rename_axis("statistic").reset_index(),
        )

        manifest["status"] = "completed"
        manifest["completed_at"] = utc_now()
        manifest["completed_folds"] = 15
        manifest["prediction_rows"] = len(
            results["predictions"]
        )

        manifest["fit_predict_seconds"] = float(
            results["metrics"]["fit_predict_seconds"].sum()
        )

        atomic_write_json(
            output_path / "run.json",
            manifest,
        )

        print(summary)
        print("Saved:", output_path)

    if synthetic_inputs is not None:

        print("CNN SYNTHETIC INTEGRATION: PASS")
        return results

    print("CNN NESTED CV: COMPLETE")


def save_cnn_results(results, output_path):

    output_path = Path(output_path)

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    results["predictions"].to_csv(
        output_path / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    tables = {
        "fold_metrics.csv": results["metrics"],
        "model_settings.csv": results["settings"],
        "training_history.csv": results["history"],
        "normalization_settings.csv": results["normalization"],
        "inner_validation.csv": results["inner_validation"],
    }

    for name, table in tables.items():

        table.to_csv(
            output_path / name,
            index=False,
        )

    summary = results["metrics"][
        ["mae", "rmse", "spearman", "pr_auc_ap"]
    ].agg(["mean", "std", "count"])

    summary.to_csv(
        output_path / "model_summary.csv"
    )

    print(summary)
    print("Saved:", output_path)

    return summary


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--check-only",
        action="store_true",
    )

    mode.add_argument(
        "--pilot",
        action="store_true",
    )

    mode.add_argument(
        "--full",
        action="store_true",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=(
            "Maximum epochs. Pilot default: 5. "
            "Required explicitly for full training."
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "mps"],
        default="cpu",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if args.resume and not args.full:
        parser.error("--resume requires --full")

    if args.full and args.epochs is None:
        parser.error(
            "--full requires an explicit --epochs value"
        )

    if args.epochs is None:
        args.epochs = 5

    if args.epochs < 1 or args.threads < 1:
        parser.error("Positive values required")

    if args.check_only:

        check_model()

    elif args.pilot:

        run_pilot(
            args.epochs,
            args.threads,
            args.device,
        )


    elif args.full:

        extra = {}

        if args.output is not None:
            extra["output_path"] = args.output

        if args.resume:
            extra["resume"] = True

        run_nested_cv(
            args.epochs,
            args.threads,
            args.device,
            **extra,
        )


if __name__ == "__main__":
    main()
