"""Raw CTG input preparation for 1D CNN."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

RAW_PATH = (
    ROOT / "data/processed/firat_ctg.pkl"
)

CHANNELS = ("fhr", "ua", "afm")


def load_raw_signals():

    with RAW_PATH.open("rb") as f:
        data = pickle.load(f)

    metadata = data["metadata"].copy()

    assert len(metadata) == 3701
    assert metadata["sequence_id"].is_unique

    signals = []

    for channel in CHANNELS:

        signal = np.asarray(
            data["signals"][channel],
            dtype=np.float32,
        )

        assert signal.shape == (3701, 1024)
        assert not np.isinf(signal).any()

        signals.append(signal)

    X = np.stack(signals, axis=1)

    sequence_ids = pd.Index(
        metadata["sequence_id"],
        name="sequence_id",
    )

    assert X.shape == (3701, 3, 1024)

    return X, sequence_ids


def get_signal_rows(X, sequence_ids, requested_ids):

    positions = sequence_ids.get_indexer(
        requested_ids
    )

    if (positions < 0).any():
        raise ValueError("Unknown sequence_id")

    return X[positions]


class CTGNormalizer:

    def __init__(self):

        self.means = None
        self.stds = None

    def fit(self, X_train):

        self.means = np.zeros(
            2, dtype=np.float32
        )

        self.stds = np.ones(
            2, dtype=np.float32
        )

        for channel in range(2):

            values = X_train[:, channel, :]

            valid = values[np.isfinite(values)]

            if valid.size == 0:
                raise ValueError(
                    "Training channel is empty"
                )

            self.means[channel] = np.mean(
                valid, dtype=np.float64
            )

            std = np.std(
                valid, dtype=np.float64
            )

            self.stds[channel] = (
                std if std > 1e-8 else 1.0
            )

        return self

    def transform(self, X):

        if self.means is None:
            raise RuntimeError(
                "Normalizer must be fitted first"
            )

        output = X.copy().astype(np.float32)

        for channel in range(2):

            values = output[:, channel, :]

            values = (
                values - self.means[channel]
            ) / self.stds[channel]

            output[:, channel, :] = np.nan_to_num(
                values,
                nan=0.0,
            )

        # AFM: observation availability,
        # not movement amplitude.
        output[:, 2, :] = np.isfinite(
            X[:, 2, :]
        ).astype(np.float32)

        assert np.isfinite(output).all()

        return output

    def fit_transform(self, X_train):

        return self.fit(X_train).transform(
            X_train
        )

    def settings(self):

        if self.means is None:
            raise RuntimeError("Not fitted")

        return {
            "fhr_mean": float(self.means[0]),
            "fhr_std": float(self.stds[0]),
            "ua_mean": float(self.means[1]),
            "ua_std": float(self.stds[1]),
            "afm_representation": "availability_mask",
            "missing_fill_after_normalization": 0.0,
        }


if __name__ == "__main__":

    X, sequence_ids = load_raw_signals()

    print("Raw signal shape:", X.shape)
    print("Unique sequence IDs:", sequence_ids.nunique())
    print("Channels:", CHANNELS)
    print("Data type:", X.dtype)
    print("Missing values:", np.isnan(X).sum())
    print("Normalizer fitted: NO")
    print("CNN DATA LOADING: PASS")
