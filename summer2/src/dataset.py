"""Episode-based storage and loading for visual expert demonstrations."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: int
    seed: int
    outcome: str
    steps: int
    file: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EpisodeRecord":
        return cls(
            episode_id=int(value["episode_id"]),
            seed=int(value["seed"]),
            outcome=str(value["outcome"]),
            steps=int(value["steps"]),
            file=str(value["file"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "seed": self.seed,
            "outcome": self.outcome,
            "steps": self.steps,
            "file": self.file,
        }


def write_manifest(root: Path, records: Iterable[EpisodeRecord], metadata: dict[str, Any]) -> Path:
    """Persist a small manifest that records exactly which episodes form a dataset."""
    root.mkdir(parents=True, exist_ok=True)
    output = {
        "metadata": metadata,
        "episodes": [record.to_dict() for record in records],
    }
    path = root / MANIFEST_NAME
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return path


def read_manifest(root: str | Path) -> tuple[dict[str, Any], list[EpisodeRecord]]:
    root_path = Path(root)
    path = root_path / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = [EpisodeRecord.from_dict(item) for item in raw.get("episodes", [])]
    if not records:
        raise ValueError(f"Dataset manifest contains no saved successful episodes: {path}")
    return dict(raw.get("metadata", {})), records


def split_records_by_episode(
    records: list[EpisodeRecord], *, validation_fraction: float, seed: int
) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
    """Split whole episodes, avoiding train/validation leakage across adjacent frames."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between 0 and 1")
    if len(records) < 2:
        raise ValueError("At least two episodes are required for an episode-level validation split")
    indices = np.random.default_rng(seed).permutation(len(records))
    validation_count = max(1, int(round(len(records) * validation_fraction)))
    validation_indices = set(indices[:validation_count].tolist())
    train_records = [record for index, record in enumerate(records) if index not in validation_indices]
    validation_records = [record for index, record in enumerate(records) if index in validation_indices]
    return train_records, validation_records


class VisualEpisodeDataset:
    """A torch-compatible flattened view of saved image-action episodes.

    Entire episodes remain the atomic split unit. The data loader indexes individual
    frames only after that split has been decided.
    """

    def __init__(self, root: str | Path, records: list[EpisodeRecord], cache_size: int = 8) -> None:
        self.root = Path(root)
        self.records = records
        self.cache_size = cache_size
        self._index: list[tuple[Path, int]] = []
        self._cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray]] = OrderedDict()

        for record in records:
            path = self.root / record.file
            if not path.exists():
                raise FileNotFoundError(f"Episode listed in manifest is missing: {path}")
            with np.load(path) as episode:
                observations = episode["observations"]
                actions = episode["actions"]
                if len(observations) != len(actions) or len(observations) == 0:
                    raise ValueError(f"Invalid episode data in {path}")
                self._index.extend((path, step) for step in range(len(actions)))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int):
        import torch

        path, step = self._index[index]
        observations, actions = self._load_episode(path)
        image = torch.from_numpy(observations[step].copy()).float().permute(2, 0, 1) / 255.0
        action = torch.from_numpy(actions[step].copy()).float()
        return image, action

    def _load_episode(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        with np.load(path) as episode:
            value = (episode["observations"].copy(), episode["actions"].copy())
        self._cache[path] = value
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return value
