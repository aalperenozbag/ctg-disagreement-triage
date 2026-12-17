"""Shared experiment persistence utilities."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        dir=path.parent,
        suffix=".tmp",
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            stream.write("\n")

        os.replace(temporary, path)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_csv(path, table):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        dir=path.parent,
        suffix=".tmp",
    )
    os.close(fd)

    try:
        compression = (
            {"method": "gzip", "mtime": 0}
            if path.suffix == ".gz"
            else None
        )

        table.to_csv(
            temporary,
            index=False,
            compression=compression,
        )

        os.replace(temporary, path)

    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_manifest(
    root,
    model,
    settings,
    input_paths,
    *,
    scenario="A",
    reader="",
    target="D_SD",
):

    import platform
    import subprocess
    from importlib.metadata import version

    if scenario == "A":
        if reader != "" or target != "D_SD":
            raise ValueError(
                "Scenario A requires an empty reader and D_SD"
            )

    elif scenario == "B":
        if reader not in ("doctor1", "doctor2", "doctor3"):
            raise ValueError(
                "Scenario B requires a valid first reader"
            )

        if target != f"D_B_{reader}":
            raise ValueError(
                "Scenario B target must match its first reader"
            )

    else:
        raise ValueError(f"Invalid scenario: {scenario}")

    root = Path(root).resolve()

    def git(*args):
        return subprocess.check_output(
            ["git", *args],
            cwd=root,
            text=True,
        ).strip()

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "xgboost",
    ]

    return {
        "schema_version": 1,
        "stage": 7,
        "scenario": scenario,
        "reader": reader,
        "model": model,
        "target": target,
        "status": "initialized",
        "created_at": utc_now(),

        "git": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "working_tree": git("status", "--short"),
        },

        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "packages": {
                name: version(name)
                for name in packages
            },
        },

        "cross_validation": {
            "repeats": 3,
            "outer_folds": 5,
            "inner_folds": 3,
            "seeds": [42, 43, 44],
        },

        "settings": settings,

        "inputs": {
            name: {
                "path": str(
                    Path(path).resolve().relative_to(root)
                ),
                "sha256": sha256_file(path),
            }
            for name, path in input_paths.items()
        },
    }


def fold_directory(output_path, repeat, outer_fold):

    return (
        Path(output_path)
        / "checkpoints"
        / f"repeat_{repeat}_outer_{outer_fold}"
    )


def save_fold_checkpoint(
    output_path,
    repeat,
    outer_fold,
    tables,
):

    directory = fold_directory(
        output_path, repeat, outer_fold
    )

    directory.mkdir(
        parents=True, exist_ok=True
    )

    marker = directory / "completed.json"

    if marker.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {directory}"
        )

    files = {}

    for name, table in tables.items():

        path = directory / name

        atomic_write_csv(path, table)

        files[name] = {
            "sha256": sha256_file(path),
            "rows": len(table),
        }

    atomic_write_json(
        marker,
        {
            "repeat": int(repeat),
            "outer_fold": int(outer_fold),
            "status": "completed",
            "completed_at": utc_now(),
            "files": files,
        },
    )

    return directory


def load_fold_checkpoint(
    output_path,
    repeat,
    outer_fold,
):

    directory = fold_directory(
        output_path, repeat, outer_fold
    )

    marker = directory / "completed.json"

    if not marker.exists():
        return None

    metadata = json.loads(
        marker.read_text()
    )

    if (
        metadata["status"] != "completed"
        or metadata["repeat"] != repeat
        or metadata["outer_fold"] != outer_fold
    ):
        raise ValueError(
            f"Invalid checkpoint: {directory}"
        )

    tables = {}

    for name, info in metadata["files"].items():

        path = directory / name

        if sha256_file(path) != info["sha256"]:
            raise ValueError(
                f"Checkpoint checksum mismatch: {path}"
            )

        table = pd.read_csv(
            path, keep_default_na=False,
            na_values=["NaN", "nan", ""]
        )

        if "reader" in table.columns:
            table["reader"] = table["reader"].fillna("")

        if len(table) != info["rows"]:
            raise ValueError(
                f"Checkpoint row count mismatch: {path}"
            )

        tables[name] = table

    return tables


def validate_resume_manifest(saved, current):

    required_fields = (
        "schema_version",
        "stage",
        "scenario",
        "model",
        "target",
        "environment",
        "cross_validation",
        "settings",
        "inputs",
    )

    for field in required_fields:

        if field not in saved or field not in current:
            raise ValueError(
                f"Missing manifest field: {field}"
            )

        if saved[field] != current[field]:
            raise ValueError(
                f"Resume manifest mismatch: {field}"
            )

    for manifest in (saved, current):

        scenario = manifest["scenario"]
        reader = manifest.get("reader", "")
        target = manifest["target"]

        if scenario == "A":
            if reader != "" or target != "D_SD":
                raise ValueError(
                    "Invalid Scenario A manifest"
                )

        elif scenario == "B":
            if reader not in (
                "doctor1", "doctor2", "doctor3"
            ):
                raise ValueError(
                    "Missing or invalid Scenario B reader"
                )

            if target != f"D_B_{reader}":
                raise ValueError(
                    "Scenario B manifest target mismatch"
                )

        else:
            raise ValueError(
                "Invalid manifest scenario"
            )

    if saved.get("reader", "") != current.get("reader", ""):
        raise ValueError(
            "Resume manifest mismatch: reader"
        )

    if saved["git"]["commit"] != current["git"]["commit"]:
        raise ValueError(
            "Resume manifest mismatch: git commit"
        )

    print("Resume manifest validation: PASS")


def initialize_experiment(
    output_path,
    manifest,
    resume=False,
):

    output_path = Path(output_path)

    manifest_path = output_path / "run.json"

    if resume:

        if not manifest_path.exists():
            raise FileNotFoundError(
                "No experiment manifest found"
            )

        saved = json.loads(
            manifest_path.read_text()
        )

        validate_resume_manifest(
            saved, manifest
        )

        if saved["status"] == "completed":
            raise ValueError(
                "Experiment already completed"
            )

        return saved

    if output_path.exists():
        raise FileExistsError(
            f"Experiment directory already exists: "
            f"{output_path}"
        )

    output_path.mkdir(
        parents=True, exist_ok=False
    )

    atomic_write_json(
        manifest_path, manifest
    )

    return manifest


def collect_source_paths(root):

    root = Path(root).resolve()

    paths = {
        f"source:{path.relative_to(root).as_posix()}": path
        for path in sorted((root / "src").rglob("*.py"))
        if "__pycache__" not in path.parts
        and path.name != "train_model.py"
    }

    requirements = root / "requirements.txt"

    if requirements.exists():
        paths["requirements"] = requirements

    return paths
