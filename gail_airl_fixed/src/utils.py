"""Small reproducibility helpers shared by later training scripts."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy; seed PyTorch too when it is installed."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_directory(path: str | Path) -> Path:
    """Create and return a project-relative output directory."""
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output
