"""Single outer-fold CPU/MPS CNN compatibility experiment."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import cnn


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "reports/cpu_mps_validation"

SEED = 42
REPEAT = 1
OUTER_FOLD = 1
MAX_EPOCHS = 100
THREADS = 4

EXPECTED_INITIAL_HASH = (
    "68fe80ab7a39badb11a88f349d746dd29"
    "f1d145d51fd6fb2455456813a6d1584"
)


def file_hash(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def state_hash(model):
    digest = hashlib.sha256()

    for name, tensor in sorted(
        model.state_dict().items()
    ):
        digest.update(name.encode())
        digest.update(
            tensor.detach().cpu().contiguous()
            .numpy().tobytes()
        )

    return digest.hexdigest()


class AuditedDataset(cnn.CTGDataset):

    def __init__(self, X, y, augment=False):
        super().__init__(X, y, augment=augment)
        self.digest = hashlib.sha256()
        self.samples_seen = 0

    def __getitem__(self, index):
        signal, target = super().__getitem__(index)

        if self.augment:
            self.digest.update(
                int(index).to_bytes(8, "little")
            )
            self.digest.update(
                signal.contiguous().numpy().tobytes()
            )
            self.samples_seen += 1

        return signal, target


def make_loader(X, y, training):

    dataset = AuditedDataset(
        X, y, augment=training
    )

    return DataLoader(
        dataset,
        batch_size=cnn.BATCH_SIZE,
        shuffle=training,
        num_workers=0,
    )


def make_model(device):

    cnn.set_seed(SEED)

    model = cnn.CTGCNN()

    assert state_hash(model) == EXPECTED_INITIAL_HASH

    model = model.to(device)

    assert state_hash(model) == EXPECTED_INITIAL_HASH

    return model


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


def input_hashes():

    paths = [
        ROOT / "src/cnn.py",
        ROOT / "src/cnn_data.py",
        ROOT / "src/cpu_mps_validation.py",
        ROOT / "src/evaluation_metrics.py",
        ROOT / "src/prepare_modeling_dataset.py",
        ROOT / "data/processed/firat_ctg.pkl",
        ROOT / "data/processed/features.csv",
        ROOT / "results/folds.csv",
        ROOT / "results/targets.csv",
        cnn.CONFIG_PATH,
    ]

    return {
        str(p.relative_to(ROOT)): file_hash(p)
        for p in paths
    }


def prepare():

    torch.set_num_threads(THREADS)

    assert cnn.PATIENCE == 15
    assert cnn.BATCH_SIZE == 32
    assert cnn.LEARNING_RATE == 0.001
    assert cnn.DROPOUT == 0.3
    assert cnn.CROP_LENGTH == 900

    raw, ids, y, folds, scores = (
        cnn.load_cnn_scenario_inputs()
    )

    assert scores is None

    outer_train, outer_test = cnn.get_outer_fold(
        folds, REPEAT, OUTER_FOLD
    )

    assert len(outer_train) == 2746
    assert len(outer_test) == 955

    assert int(
        outer_train["seed"].iloc[0]
    ) == SEED

    assert not (
        set(outer_train["source_record_group"])
        & set(outer_test["source_record_group"])
    )

    return raw, ids, y, outer_train, outer_test


def check_only():

    raw, ids, y, outer_train, outer_test = prepare()

    assert torch.backends.mps.is_available()

    for device_name in ("cpu", "mps"):

        model = make_model(
            torch.device(device_name)
        )

        print(
            device_name,
            "initial state:",
            state_hash(model)
        )

        del model

    for i in (1, 2, 3):

        train, val = cnn.get_inner_fold(
            outer_train, i
        )

        assert not (
            set(train["source_record_group"])
            & set(val["source_record_group"])
        )

        print(
            f"Inner {i}:",
            len(train), len(val)
        )

    print("Input checksums:")
    print(json.dumps(input_hashes(), indent=2))

    print("Training performed: NO")
    print("CHECK ONLY: PASS")


def run(device_name):

    device = torch.device(device_name)

    if device_name == "mps":
        assert torch.backends.mps.is_available()

    out = OUTPUT / device_name

    if out.exists():
        raise FileExistsError(out)

    raw, ids, y, outer_train, outer_test = prepare()

    hashes_before = input_hashes()

    out.mkdir(parents=True, exist_ok=False)

    history_rows = []
    inner_rows = []
    norm_rows = []
    audit_rows = []

    total_start = perf_counter()

    for inner in (1, 2, 3):

        print(
            f"\n===== {device_name.upper()} "
            f"INNER FOLD {inner}/3 =====",
            flush=True
        )

        train, val = cnn.get_inner_fold(
            outer_train, inner
        )

        assert not (
            set(train["source_record_group"])
            & set(val["source_record_group"])
        )

        normalizer = cnn.CTGNormalizer()

        X_train = normalizer.fit_transform(
            cnn.get_signal_rows(
                raw, ids, train.index
            )
        )

        X_val = normalizer.transform(
            cnn.get_signal_rows(
                raw, ids, val.index
            )
        )

        train_loader = make_loader(
            X_train, y.loc[train.index], True
        )

        val_loader = make_loader(
            X_val, y.loc[val.index], False
        )

        model = make_model(device)

        sync(device)
        started = perf_counter()

        history, best_epoch, best_mae = (
            cnn.fit_model(
                model,
                train_loader,
                val_loader,
                device,
                MAX_EPOCHS
            )
        )

        sync(device)
        elapsed = perf_counter() - started

        stopped_epoch = len(history)

        inner_rows.append({
            "device": device_name,
            "inner_fold": inner,
            "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch,
            "best_validation_mae": best_mae,
            "fit_seconds": elapsed,
            "early_stopped": (
                stopped_epoch - best_epoch
                >= cnn.PATIENCE
            ),
            "train_size": len(train),
            "validation_size": len(val),
        })

        for row in history:
            history_rows.append({
                "device": device_name,
                "phase": "inner",
                "inner_fold": inner,
                **row
            })

        norm_rows.append({
            "phase": "inner",
            "inner_fold": inner,
            **normalizer.settings()
        })

        audit_rows.append({
            "phase": "inner",
            "inner_fold": inner,
            "samples_seen": (
                train_loader.dataset.samples_seen
            ),
            "augmentation_sha256": (
                train_loader.dataset.digest.hexdigest()
            ),
            "initial_state_sha256": (
                EXPECTED_INITIAL_HASH
            ),
        })

        pd.DataFrame(history_rows).to_csv(
            out / "training_history.csv",
            index=False
        )

        pd.DataFrame(inner_rows).to_csv(
            out / "inner_validation.csv",
            index=False
        )

        print(
            f"Best epoch: {best_epoch} | "
            f"Stopped epoch: {stopped_epoch} | "
            f"Fit seconds: {elapsed:.2f}",
            flush=True
        )

        del model, train_loader, val_loader
        del X_train, X_val

    selected_epochs = int(np.median([
        row["best_epoch"] for row in inner_rows
    ]))

    assert 1 <= selected_epochs <= MAX_EPOCHS

    print(
        f"\n===== {device_name.upper()} "
        f"OUTER REFIT ====="
    )

    print("Selected epochs:", selected_epochs)

    normalizer = cnn.CTGNormalizer()

    X_train = normalizer.fit_transform(
        cnn.get_signal_rows(
            raw, ids, outer_train.index
        )
    )

    train_loader = make_loader(
        X_train,
        y.loc[outer_train.index],
        True
    )

    model = make_model(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cnn.LEARNING_RATE
    )

    criterion = nn.HuberLoss(delta=1.0)

    sync(device)
    refit_start = perf_counter()

    for epoch in range(1, selected_epochs + 1):

        started = perf_counter()

        loss = cnn.train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        sync(device)
        elapsed = perf_counter() - started

        history_rows.append({
            "device": device_name,
            "phase": "outer_refit",
            "inner_fold": None,
            "epoch": epoch,
            "train_huber_loss": loss,
            "validation_mae": None,
            "seconds": elapsed
        })

        print(
            f"Refit {epoch:03d}/{selected_epochs} | "
            f"Loss={loss:.4f} | "
            f"Seconds={elapsed:.2f}",
            flush=True
        )

    sync(device)
    refit_seconds = perf_counter() - refit_start

    norm_rows.append({
        "phase": "outer_refit",
        "inner_fold": None,
        **normalizer.settings()
    })

    audit_rows.append({
        "phase": "outer_refit",
        "inner_fold": None,
        "samples_seen": (
            train_loader.dataset.samples_seen
        ),
        "augmentation_sha256": (
            train_loader.dataset.digest.hexdigest()
        ),
        "initial_state_sha256": (
            EXPECTED_INITIAL_HASH
        )
    })

    X_test = normalizer.transform(
        cnn.get_signal_rows(
            raw, ids, outer_test.index
        )
    )

    test_loader = make_loader(
        X_test,
        np.zeros(len(outer_test)),
        False
    )

    sync(device)
    started = perf_counter()

    prediction, _ = cnn.predict(
        model, test_loader, device
    )

    sync(device)
    predict_seconds = perf_counter() - started

    assert len(prediction) == 955
    assert np.isfinite(prediction).all()

    # Test labels are used only after prediction.
    truth = y.loc[outer_test.index].to_numpy()

    config = json.loads(
        cnn.CONFIG_PATH.read_text()
    )

    cutoff = float(
        y.loc[outer_train.index].quantile(
            config["high_quantile"]
        )
    )

    high = (truth >= cutoff).astype(int)

    metrics = cnn.score_predictions(
        truth, high, prediction
    )

    inner_seconds = sum(
        row["fit_seconds"] for row in inner_rows
    )

    result = {
        "device": device_name,
        "scenario": "A",
        "repeat": REPEAT,
        "outer_fold": OUTER_FOLD,
        "seed": SEED,
        **metrics,
        "selected_epochs": selected_epochs,
        "inner_fit_seconds": inner_seconds,
        "outer_refit_seconds": refit_seconds,
        "training_seconds": (
            inner_seconds + refit_seconds
        ),
        "predict_seconds": predict_seconds,
        "total_seconds": (
            perf_counter() - total_start
        ),
    }

    predictions = pd.DataFrame({
        "sequence_id": outer_test.index,
        "source_record_group": (
            outer_test["source_record_group"].to_numpy()
        ),
        "y_true": truth,
        "y_pred": prediction,
        "D_high": high,
    })

    assert predictions["sequence_id"].is_unique
    assert input_hashes() == hashes_before

    predictions.to_csv(
        out / "predictions.csv", index=False
    )

    for name, rows in [
        ("training_history", history_rows),
        ("inner_validation", inner_rows),
        ("normalization_settings", norm_rows),
        ("training_input_audit", audit_rows),
        ("metrics", [result]),
    ]:
        pd.DataFrame(rows).to_csv(
            out / f"{name}.csv",
            index=False
        )

    manifest = {
        "status": "completed",
        "scenario": "A",
        "repeat": REPEAT,
        "outer_fold": OUTER_FOLD,
        "device": device_name,
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "patience": cnn.PATIENCE,
        "threads": THREADS,
        "batch_size": cnn.BATCH_SIZE,
        "learning_rate": cnn.LEARNING_RATE,
        "dropout": cnn.DROPOUT,
        "crop_length": cnn.CROP_LENGTH,
        "optimizer": "Adam",
        "loss": "Huber",
        "huber_delta": 1.0,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True
        ).strip(),
        "initial_state_sha256": (
            EXPECTED_INITIAL_HASH
        ),
        "outer_train_size": len(outer_train),
        "outer_test_size": len(outer_test),
        "high_cutoff": cutoff,
        "inputs": hashes_before,
        "outer_test_used_for_training": False,
    }

    (out / "run.json").write_text(
        json.dumps(manifest, indent=2)
    )

    print("\n===== FINAL METRICS =====")
    print(pd.DataFrame([result]).to_string(index=False))
    print("Saved:", out)
    print(f"{device_name.upper()} TRAINING: COMPLETE")


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--check-only", action="store_true"
    )

    mode.add_argument(
        "--device", choices=["cpu", "mps"]
    )

    args = parser.parse_args()

    if args.check_only:
        check_only()
    else:
        run(args.device)


if __name__ == "__main__":
    main()
