"""1D CNN for CTG expert disagreement regression."""

import argparse
import copy
import json
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from cnn_data import (
    load_raw_signals,
    get_signal_rows,
    CTGNormalizer,
)

from prepare_modeling_dataset import (
    CONFIG_PATH,
    verify_input_hashes,
    load_modeling_inputs,
    get_outer_fold,
    get_inner_fold,
)

from evaluation_metrics import score_predictions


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

    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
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

    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
