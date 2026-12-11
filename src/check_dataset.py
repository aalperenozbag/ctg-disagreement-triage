"""Check the revised CTG workbook used for the Week 1 setup."""

import argparse
import ast
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


HEADERS = (
    "sequence_id", "source_record_group", "source_segment_index", "benchmark_split",
    "fhr", "ua", "afm", "doctor1", "doctor2", "doctor3", "doctoravg",
)
EXPECTED_SPLITS = {"train": 2368, "validation": 592, "test": 741}
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"


def check_dataset(path: Path) -> None:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sequence_ids = set()
    groups = set()
    split_counts = Counter()
    try:
        rows = workbook.active.values
        headers = next(rows, ())
        if headers != HEADERS:
            raise ValueError(f"Unexpected workbook headers: {headers}")

        for line, row in enumerate(rows, start=2):
            sequence_id, group, _, split = row[:4]
            if sequence_id is None or group is None or sequence_id in sequence_ids:
                raise ValueError(f"Row {line}: missing ID/group or duplicate sequence_id")
            sequence_ids.add(sequence_id)
            groups.add(group)
            split_counts[split] += 1

            for channel, value in zip(HEADERS[4:7], row[4:7]):
                if not isinstance(value, str):
                    raise ValueError(f"Row {line}: expected a text sequence in {channel}")
                try:
                    samples = ast.literal_eval(value)
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f"Row {line}: invalid sequence in {channel}") from exc
                if not isinstance(samples, list) or len(samples) != 1024:
                    raise ValueError(f"Row {line}: expected 1,024 samples in {channel}")
    finally:
        workbook.close()

    if len(sequence_ids) != 3701 or len(groups) != 1357 or split_counts != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected dataset counts: {len(sequence_ids)} segments, "
            f"{len(groups)} source groups, splits {dict(split_counts)}"
        )

    print(f"OK: {len(sequence_ids):,} segments, {len(groups):,} source groups, {len(HEADERS)} columns")
    print("FHR, UA and AFM: 1,024 samples per channel in every segment")
    print("Original benchmark: " + ", ".join(f"{split}={split_counts[split]:,}" for split in EXPECTED_SPLITS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, nargs="?", default=DEFAULT_PATH)
    args = parser.parse_args()
    try:
        check_dataset(args.workbook)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Dataset check failed: {exc}\n")
