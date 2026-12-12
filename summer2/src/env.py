"""Deterministic rendered 2D navigation environment.

The learner-facing observation is an RGB image. Geometry is deliberately exposed
only through ``privileged_state`` for the hand-built expert and debugging.

Obstacles are static by default. ``reset(obstacle_speed=s)`` with ``s > 0`` gives
every obstacle a constant velocity of magnitude ``s`` in a seeded random heading;
obstacles reflect off the world walls. Velocities are drawn *after* the obstacle
layout, so a seed produces the same layout whether or not obstacles move, and the
static (``s == 0``) case consumes exactly the same random numbers as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EnvConfig:
    world_size: float = 10.0
    image_size: int = 84
    default_num_obstacles: int = 5
    robot_radius: float = 0.25
    goal_radius: float = 0.35
    obstacle_radius_range: tuple[float, float] = (0.35, 0.70)
    max_speed: float = 1.0
    dt: float = 0.15
    max_steps: int = 300
    placement_margin: float = 0.12


class NavEnv:
    """A small continuous world with RGB observations and explicit outcomes."""

    def __init__(self, config: EnvConfig | None = None, render: bool = True) -> None:
        self.config = config or EnvConfig()
        # render=False skips drawing the RGB frame (observations are returned as None);
        # used by the state-based imitation-learning study, which observes via lidar.
        self.render = render
        self.rng = np.random.default_rng()
        self.robot_pos = np.zeros(2, dtype=np.float32)
        self.goal_pos = np.zeros(2, dtype=np.float32)
        self.obstacles = np.empty((0, 3), dtype=np.float32)
        self.obstacle_velocities = np.empty((0, 2), dtype=np.float32)
        self.steps = 0
        self._active = False
        self._last_seed: int | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        num_obstacles: int | None = None,
        obstacle_speed: float = 0.0,
        random_endpoints: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Create a collision-free scene and return its RGB observation.

        ``random_endpoints=True`` samples start and goal uniformly in [1, W-1]^2 with a
        minimum separation of 0.6 W (used by the IL comparison, so that "drive straight at
        the goal" is not a viable policy). The default keeps the fixed (1,1) -> (9,9) task,
        and consumes no extra random numbers.
        """
        if obstacle_speed < 0:
            raise ValueError("obstacle_speed must be non-negative")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._last_seed = seed

        count = num_obstacles if num_obstacles is not None else self.config.default_num_obstacles
        if count < 0:
            raise ValueError("num_obstacles must be non-negative")

        self.robot_pos = np.array([1.0, 1.0], dtype=np.float32)
        self.goal_pos = np.array(
            [self.config.world_size - 1.0, self.config.world_size - 1.0], dtype=np.float32
        )
        if random_endpoints:
            low, high = 1.0, self.config.world_size - 1.0
            while True:
                start, goal = self.rng.uniform(low, high, size=(2, 2)).astype(np.float32)
                if np.linalg.norm(goal - start) >= 0.6 * self.config.world_size:
                    break
            self.robot_pos, self.goal_pos = start, goal
        self.obstacles = self._sample_obstacles(count)
        self.obstacle_velocities = np.zeros((count, 2), dtype=np.float32)
        if obstacle_speed > 0 and count > 0:
            headings = self.rng.uniform(0.0, 2.0 * np.pi, size=count)
            self.obstacle_velocities = (
                obstacle_speed * np.stack([np.cos(headings), np.sin(headings)], axis=1)
            ).astype(np.float32)
        self.steps = 0
        self._active = True
        return self._observe(), self._info(outcome="running")

    def _observe(self) -> np.ndarray | None:
        return self.render_rgb() if self.render else None

    def step(
        self, action: np.ndarray | list[float] | tuple[float, float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply a velocity action and check success/collision after movement."""
        if not self._active:
            raise RuntimeError("Call reset() before step().")

        velocity = np.asarray(action, dtype=np.float32)
        if velocity.shape != (2,) or not np.all(np.isfinite(velocity)):
            raise ValueError("action must be a finite two-element velocity vector")
        velocity = self.clip_action(velocity)

        self.robot_pos = self.robot_pos + velocity * self.config.dt
        low = self.config.robot_radius
        high = self.config.world_size - self.config.robot_radius
        self.robot_pos = np.clip(self.robot_pos, low, high).astype(np.float32)
        self._move_obstacles()
        self.steps += 1

        if np.linalg.norm(self.robot_pos - self.goal_pos) <= self.config.goal_radius:
            self._active = False
            return self._observe(), 1.0, True, False, self._info(outcome="success")

        if self.in_collision(self.robot_pos):
            self._active = False
            return self._observe(), -1.0, True, False, self._info(outcome="collision")

        if self.steps >= self.config.max_steps:
            self._active = False
            return self._observe(), 0.0, False, True, self._info(outcome="timeout")

        return self._observe(), 0.0, False, False, self._info(outcome="running")

    def clip_action(self, action: np.ndarray) -> np.ndarray:
        """Clip an action by magnitude rather than independently by component."""
        norm = float(np.linalg.norm(action))
        if norm > self.config.max_speed:
            return action / norm * self.config.max_speed
        return action.astype(np.float32, copy=False)

    def effective_obstacle_velocities(self) -> np.ndarray:
        """Velocity that exactly reproduces each obstacle's *next* displacement.

        Equal to ``obstacle_velocities`` except on a step where an obstacle reaches a
        wall: there the position is clamped, so the true displacement is shorter.
        Ground-truth safety filters should use this, not the raw velocity.
        """
        if len(self.obstacles) == 0:
            return self.obstacle_velocities.copy()
        radii = self.obstacles[:, 2:3]
        centres = self.obstacles[:, :2]
        nxt = np.clip(centres + self.obstacle_velocities * self.config.dt, radii, self.config.world_size - radii)
        return ((nxt - centres) / self.config.dt).astype(np.float32)

    def _move_obstacles(self) -> None:
        """Advance moving obstacles by one step and reflect them off the walls."""
        if len(self.obstacles) == 0 or not np.any(self.obstacle_velocities):
            return
        centers = self.obstacles[:, :2] + self.obstacle_velocities * self.config.dt
        radii = self.obstacles[:, 2:3]
        low, high = radii, self.config.world_size - radii
        bounced = (centers < low) | (centers > high)
        self.obstacle_velocities = np.where(bounced, -self.obstacle_velocities, self.obstacle_velocities)
        self.obstacles[:, :2] = np.clip(centers, low, high)

    def in_collision(self, position: np.ndarray) -> bool:
        """Return whether the robot center overlaps any circular obstacle."""
        if len(self.obstacles) == 0:
            return False
        clearances = np.linalg.norm(self.obstacles[:, :2] - position, axis=1)
        radii = self.obstacles[:, 2] + self.config.robot_radius
        return bool(np.any(clearances <= radii))

    def privileged_state(self) -> dict[str, np.ndarray | float | int]:
        """Geometry for expert/debug use only; never feed this to visual learners."""
        return {
            "robot_pos": self.robot_pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "obstacles": self.obstacles.copy(),
            "obstacle_velocities": self.obstacle_velocities.copy(),
            "robot_radius": self.config.robot_radius,
            "max_speed": self.config.max_speed,
            "dt": self.config.dt,
            "steps": self.steps,
        }

    def scene_signature(self) -> tuple[float, ...]:
        """Stable compact scene representation used by tests and future manifests."""
        return tuple(np.round(self.obstacles.flatten(), 6).tolist())

    def render_rgb(self) -> np.ndarray:
        """Render obstacles, goal, and robot into an 84x84 RGB uint8 image."""
        size = self.config.image_size
        image = np.full((size, size, 3), (30, 34, 42), dtype=np.uint8)

        for x, y, radius in self.obstacles:
            self._draw_circle(image, np.array([x, y]), float(radius), (210, 68, 68))
        self._draw_circle(image, self.goal_pos, self.config.goal_radius, (68, 210, 105))
        self._draw_circle(image, self.robot_pos, self.config.robot_radius, (74, 140, 225))

        return image

    def _sample_obstacles(self, count: int) -> np.ndarray:
        obstacles: list[np.ndarray] = []
        max_attempts = max(1000, count * 500)
        for _ in range(max_attempts):
            if len(obstacles) == count:
                return np.asarray(obstacles, dtype=np.float32)

            radius = float(self.rng.uniform(*self.config.obstacle_radius_range))
            lower = radius + self.config.placement_margin
            upper = self.config.world_size - lower
            candidate_xy = self.rng.uniform(lower, upper, size=2).astype(np.float32)

            if np.linalg.norm(candidate_xy - self.robot_pos) <= radius + self.config.robot_radius + self.config.placement_margin:
                continue
            if np.linalg.norm(candidate_xy - self.goal_pos) <= radius + self.config.goal_radius + self.config.placement_margin:
                continue
            if any(
                np.linalg.norm(candidate_xy - other[:2])
                <= radius + float(other[2]) + self.config.placement_margin
                for other in obstacles
            ):
                continue
            obstacles.append(np.array([candidate_xy[0], candidate_xy[1], radius], dtype=np.float32))

        raise RuntimeError(f"Could not place {count} safe obstacles after {max_attempts} attempts")

    def _draw_circle(
        self, image: np.ndarray, world_center: np.ndarray, world_radius: float, color: tuple[int, int, int]
    ) -> None:
        size = self.config.image_size
        px = int(round(world_center[0] / self.config.world_size * (size - 1)))
        py = int(round((self.config.world_size - world_center[1]) / self.config.world_size * (size - 1)))
        radius_px = max(1, int(round(world_radius / self.config.world_size * (size - 1))))
        x0, x1 = max(0, px - radius_px), min(size, px + radius_px + 1)
        y0, y1 = max(0, py - radius_px), min(size, py + radius_px + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - px) ** 2 + (yy - py) ** 2 <= radius_px**2
        image[y0:y1, x0:x1][mask] = color

    def _info(self, *, outcome: str) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "steps": self.steps,
            "seed": self._last_seed,
            "robot_pos": self.robot_pos.copy(),
            "goal_pos": self.goal_pos.copy(),
            "obstacles": self.obstacles.copy(),
            "obstacle_velocities": self.obstacle_velocities.copy(),
        }
