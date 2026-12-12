"""Lidar-style state observation for the imitation-learning comparison (Entry 2).

Why not the old NavWorld state vector? NavWorld fed absolute coordinates of exactly 5
obstacles, so at test densities above 5 the extra obstacles were silently truncated and
the policy could not see them. That invalidated the "distribution shift" experiment.

This observation fixes that:

* ``n_rays`` range readings at fixed world-frame angles (the robot is a point-mass
  single integrator with no heading). Each ray returns the distance from the robot
  centre to the first obstacle *surface* or wall, clipped to ``max_range`` and
  normalised to [0, 1]. Any number of obstacles is visible, and the input size never
  changes with density.
* the goal vector relative to the robot, divided by the world size, plus its length.

The dimension is ``n_rays + 3`` (35 by default). Everything is computed from simulator
geometry. It plays the role of an ideal range sensor, not of perception.
"""

from __future__ import annotations

import numpy as np

from .env import NavEnv


class Lidar:
    def __init__(self, n_rays: int = 32, max_range: float = 5.0) -> None:
        self.n_rays = n_rays
        self.max_range = max_range
        angles = np.arange(n_rays) * (2 * np.pi / n_rays)
        self.directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)

    @property
    def dim(self) -> int:
        return self.n_rays + 3

    def ranges(self, position: np.ndarray, obstacles: np.ndarray, world_size: float) -> np.ndarray:
        """Distance along each ray to the first obstacle surface or wall (clipped)."""
        p = np.asarray(position, dtype=float)
        d = self.directions
        # walls: smallest positive t with p + t d on the boundary of [0, W]^2
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d[:, 0] > 0, (world_size - p[0]) / d[:, 0], np.where(d[:, 0] < 0, -p[0] / d[:, 0], np.inf))
            ty = np.where(d[:, 1] > 0, (world_size - p[1]) / d[:, 1], np.where(d[:, 1] < 0, -p[1] / d[:, 1], np.inf))
        hit = np.minimum(tx, ty)
        if len(obstacles):
            oc = p[None, :] - obstacles[:, :2]  # (N, 2)
            b = d[:, 0:1] * oc[None, :, 0] + d[:, 1:2] * oc[None, :, 1]  # (R, N) d.(p - c); explicit (see row_dot)
            c = np.sum(oc**2, axis=1) - obstacles[:, 2] ** 2  # (N,)
            disc = b**2 - c[None, :]
            t = -b - np.sqrt(np.maximum(disc, 0.0))
            inside = c[None, :] <= 0  # robot centre inside an obstacle (only at collision)
            valid = (disc >= 0) & ((t >= 0) | inside)
            t = np.where(inside, 0.0, t)
            hit = np.minimum(hit, np.where(valid, t, np.inf).min(axis=1))
        return np.clip(hit, 0.0, self.max_range)

    def observe(self, env: NavEnv) -> np.ndarray:
        world = env.config.world_size
        rays = self.ranges(env.robot_pos, env.obstacles, world) / self.max_range
        goal = (env.goal_pos - env.robot_pos) / world
        return np.concatenate([rays, goal, [np.linalg.norm(goal)]]).astype(np.float32)
