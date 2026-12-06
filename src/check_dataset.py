"""Check the revised CTG workbook used for the Week 1 setup."""

import argparse
import ast
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook


HEADERS = (
    "sequence_id", "source_record_group", "source_segment_index", "benchmark_split",
    "fhr", "ua", "afm", "doctor1", "doctor2", "doctor3", "doctoravg",
)
EXPECTED_SPLITS = {"train": 2368, "validation": 592, "test": 741}
DEFAULT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"
)


def check_dataset(path: Path, group_histogram: Path | None = None) -> None:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sequence_ids = set()
    group_counts = Counter()
    groups_by_split = defaultdict(set)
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
            group_counts[group] += 1
            groups_by_split[split].add(group)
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

    if len(sequence_ids) != 3701 or len(group_counts) != 1357 or split_counts != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected dataset counts: {len(sequence_ids)} segments, "
            f"{len(group_counts)} source groups, splits {dict(split_counts)}"
        )

    print(f"OK: {len(sequence_ids):,} segments, {len(group_counts):,} source groups, {len(HEADERS)} columns")
    print("FHR, UA and AFM: 1,024 samples per channel in every segment")
    print("Original benchmark: " + ", ".join(f"{split}={split_counts[split]:,}" for split in EXPECTED_SPLITS))

    counts = group_counts.values()
    print(f"Segments per source group: min={min(counts)}, max={max(counts)}, mean={mean(counts):.3f}")
    shared_groups = set()
    for left, right in combinations(EXPECTED_SPLITS, 2):
        shared = groups_by_split[left] & groups_by_split[right]
        shared_groups.update(shared)
        print(f"Shared source groups ({left}/{right}): {len(shared):,}")
    print(f"Unique source groups spanning benchmark splits: {len(shared_groups):,}")

    if group_histogram is not None:
        from matplotlib import pyplot as plt

        group_histogram.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
        axis.hist(list(counts), bins=range(min(counts), max(counts) + 2), align="left", rwidth=0.85)
        axis.set(xlabel="Segments per source recording group", ylabel="Source recording groups")
        figure.savefig(group_histogram, dpi=160)
        plt.close(figure)
        print(f"Group histogram: {group_histogram}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, nargs="?", default=DEFAULT_PATH)
    parser.add_argument("--group-histogram", type=Path, help="Save a histogram of segments per source group")
    args = parser.parse_args()
    try:
        check_dataset(args.workbook, args.group_histogram)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Dataset check failed: {exc}\n")
