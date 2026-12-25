"""Discrete action heads for Behaviour Cloning: classification instead of MSE regression.

Why: the VO expert picks one of a fixed set of candidate velocities, and near an
obstacle it switches between "pass left" and "pass right" on small scene differences.
An MSE-trained regressor averages the two modes into "straight ahead". A classifier
over velocity bins keeps the modes separate, and argmax decoding commits to one.

Two codebooks:

* ``AbsoluteVelocityBins``: a fixed world-frame grid, ``n_angles`` headings x 4 speeds
  + stop. It needs nothing but the policy's own observation, so it is used for visual
  BC (the image is the only learner input). Quantisation is not free: with 72 angles the
  quantised expert drops from 100 % to 96.5 % on the visual locked test set, with 360
  angles to 99.5 % (measured 2026-12-12), so the default is 360.
* ``GoalRelativeCandidates``: exactly the 289 candidates the expert scores
  (``VelocityObstacleExpert._candidate_velocities``): the preferred velocity plus
  72 angles x 4 speeds, rotated to the goal direction. Decoding needs the goal vector,
  which is part of the lidar observation (``src.lidar.Lidar``), so it is used for the
  state-based IL task. Expert actions are reproduced exactly (no quantisation error).
"""

from __future__ import annotations

import math

import numpy as np
import torch

SPEEDS = (0.35, 0.65, 0.85, 1.0)  # fractions of max_speed, as in VelocityObstacleExpert


def soft_targets(candidates: torch.Tensor, actions: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian soft labels over a codebook (HL-Gauss style); sigma in velocity units.

    ``candidates`` is (K, 2) for a fixed grid or (B, K, 2) for per-state candidates.
    Hard one-hot labels treat bins 5 degrees apart as unrelated classes and overfit (lidar
    BC: val cross-entropy rises after about 30 epochs); spreading each label over nearby
    velocities shares statistical strength between neighbours. Probability mass still
    concentrates on one side of an obstacle, so argmax decoding stays multi-modal.
    """
    if candidates.dim() == 2:
        candidates = candidates.unsqueeze(0)
    squared = ((candidates - actions[:, None, :]) ** 2).sum(-1)
    return torch.softmax(-squared / (2.0 * sigma**2), dim=-1)


class AbsoluteVelocityBins:
    """Stop + ``n_angles`` world-frame headings x ``SPEEDS``; class 0 is the zero velocity."""

    def __init__(self, n_angles: int = 360, max_speed: float = 1.0) -> None:
        angles = np.arange(n_angles) * (2 * np.pi / n_angles)
        speeds = np.asarray(SPEEDS) * max_speed
        ring = np.stack([np.cos(angles)[None, :] * speeds[:, None], np.sin(angles)[None, :] * speeds[:, None]], -1)
        self.centres = np.concatenate([np.zeros((1, 2)), ring.reshape(-1, 2)]).astype(np.float32)

    @property
    def num_classes(self) -> int:
        return len(self.centres)

    def encode(self, actions: np.ndarray) -> np.ndarray:
        """Nearest bin index for each action, shape (N,)."""
        actions = np.asarray(actions, dtype=np.float32).reshape(-1, 2)
        return np.argmin(((actions[:, None, :] - self.centres[None, :, :]) ** 2).sum(-1), axis=1).astype(np.int64)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.centres, device=indices.device)[indices]


class GoalRelativeCandidates:
    """The VO expert's own candidate set, rebuilt from the lidar observation's goal vector.

    Observation layout (``src.lidar.Lidar.observe``): ``[rays..., gx/W, gy/W, |g|/W]``.
    """

    def __init__(self, *, world_size: float = 10.0, dt: float = 0.15, max_speed: float = 1.0,
                 preferred_speed: float = 0.85, candidate_angles: int = 72) -> None:
        self.world_size = world_size
        self.dt = dt
        self.max_speed = max_speed
        self.preferred_speed = preferred_speed
        self.offsets = torch.linspace(-math.pi, math.pi, candidate_angles + 1)[:-1]
        self.speeds = torch.tensor([SPEEDS[0] * max_speed, SPEEDS[1] * max_speed,
                                    min(preferred_speed, max_speed), SPEEDS[3] * max_speed])

    @property
    def num_classes(self) -> int:
        return 1 + len(self.speeds) * len(self.offsets)

    def candidates(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, 289, 2) candidate velocities, in the same order as the expert's list."""
        goal = obs[:, -3:-1] * self.world_size
        distance = obs[:, -1] * self.world_size
        heading = torch.atan2(goal[:, 1], goal[:, 0])
        preferred_speed = torch.clamp(distance / self.dt, max=min(self.preferred_speed, self.max_speed))
        preferred = goal / distance.clamp_min(1e-8)[:, None] * preferred_speed[:, None]
        angles = heading[:, None] + self.offsets.to(obs)[None, :]  # (B, A)
        speeds = self.speeds.to(obs)
        ring = torch.stack([torch.cos(angles)[:, None, :] * speeds[None, :, None],
                            torch.sin(angles)[:, None, :] * speeds[None, :, None]], -1)  # (B, S, A, 2)
        return torch.cat([preferred[:, None, :], ring.reshape(len(obs), -1, 2)], 1)

    def encode(self, obs: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index of the matching candidate and the match error (about 1e-7 for expert actions)."""
        cand = self.candidates(torch.as_tensor(obs, dtype=torch.float64))
        dist = torch.linalg.norm(cand - torch.as_tensor(actions, dtype=torch.float64)[:, None, :], dim=-1)
        error, index = dist.min(1)
        return index.numpy().astype(np.int64), error.numpy()

    def decode(self, obs: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        cand = self.candidates(obs)
        return cand[torch.arange(len(obs), device=obs.device), indices]
