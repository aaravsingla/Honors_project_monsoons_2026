"""Plots generated from actual rollout records rather than hand-entered values."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Evaluation scripts must save files reliably in terminal/CI sessions without a GUI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import EpisodeResult


OUTCOME_COLOURS = {"success": "#2e8b57", "collision": "#c0392b", "timeout": "#e67e22"}


def plot_trajectory_grid(results: list[EpisodeResult], path: str | Path, title: str, max_examples: int = 10) -> None:
    """Plot a representative ordered sample of evaluated trajectories."""
    selected = results[:max_examples]
    columns = min(5, len(selected))
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.2 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")

    for axis, result in zip(axes.flat, selected):
        axis.axis("on")
        for x, y, radius in result.obstacle_geometry:
            axis.add_patch(plt.Circle((x, y), radius, color="#d9534f", alpha=0.75))
        trajectory = np.asarray(result.trajectory)
        axis.plot(trajectory[:, 0], trajectory[:, 1], color=OUTCOME_COLOURS[result.outcome], linewidth=2)
        axis.scatter(trajectory[0, 0], trajectory[0, 1], color="#3b82f6", s=35, label="start")
        axis.scatter(9.0, 9.0, color="#22c55e", marker="*", s=90, label="goal")
        axis.set_xlim(0, 10)
        axis.set_ylim(0, 10)
        axis.set_aspect("equal")
        axis.set_title(f"seed={result.seed}\n{result.outcome}, {result.steps} steps", fontsize=9)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
