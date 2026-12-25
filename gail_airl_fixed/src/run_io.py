"""Small transparent run-directory and CSV logging helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def create_run_directory(root: str | Path, name: str) -> Path:
    run_dir = Path(root) / name
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}. Choose a new --run-name.")
    run_dir.mkdir(parents=True)
    return run_dir


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_csv_row(path: str | Path, row: dict[str, Any]) -> None:
    output = Path(path)
    exists = output.exists()
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
