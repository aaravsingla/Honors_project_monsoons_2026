"""Velocity Obstacle expert used to generate demonstrations."""

from __future__ import annotations

import numpy as np

from .env import NavEnv


class VelocityObstacleExpert:
    """Sample collision-free velocities and choose the best goal-directed one.

    This is a deliberately small, transparent VO-style controller. It has access to
    simulator geometry and is an expert-data generator, not a learned policy.
    Obstacle motion is handled as in a standard velocity obstacle: each obstacle is
    extrapolated at its current (constant) velocity over the time horizon. With
    static obstacles (all velocities zero) the behaviour is identical to the
    original static-obstacle expert used to collect the demonstration datasets.
    """

    def __init__(
        self,
        *,
        preferred_speed: float = 0.85,
        time_horizon: float = 2.0,
        safety_margin: float = 0.05,
        candidate_angles: int = 72,
    ) -> None:
        if candidate_angles < 8:
            raise ValueError("candidate_angles must be at least 8")
        self.preferred_speed = preferred_speed
        self.time_horizon = time_horizon
        self.safety_margin = safety_margin
        self.candidate_angles = candidate_angles

    def act(self, env: NavEnv) -> np.ndarray:
        """Return a safe, goal-directed velocity for the current environment state."""
        state = env.privileged_state()
        robot = np.asarray(state["robot_pos"], dtype=np.float32)
        goal = np.asarray(state["goal_pos"], dtype=np.float32)
        obstacles = np.asarray(state["obstacles"], dtype=np.float32)
        obstacle_velocities = np.asarray(
            state.get("obstacle_velocities", np.zeros((len(obstacles), 2))), dtype=np.float32
        )
        robot_radius = float(state["robot_radius"])
        max_speed = float(state["max_speed"])

        to_goal = goal - robot
        distance_to_goal = float(np.linalg.norm(to_goal))
        if distance_to_goal < 1e-8:
            return np.zeros(2, dtype=np.float32)

        preferred_speed = min(self.preferred_speed, max_speed, distance_to_goal / float(state["dt"]))
        preferred = to_goal / distance_to_goal * preferred_speed
        candidates = self._candidate_velocities(preferred, max_speed)

        safe_mask = self._safe_mask(robot, np.stack(candidates), obstacles, robot_radius, obstacle_velocities)
        safe = [velocity for velocity, ok in zip(candidates, safe_mask) if ok]
        pool = safe if safe else candidates

        # Score = goal distance after the horizon + 0.15 * deviation from the preferred
        # velocity + 0.35 / clearance. Vectorised; chooses the same action as the original
        # per-candidate loop (0 disagreements on 8,251 states, see docs/BUILD_LOG.md B3).
        velocities = np.stack(pool)
        future = robot[None, :] + velocities * self.time_horizon
        goal_cost = np.sqrt(np.sum((goal[None, :] - future) ** 2, axis=1, dtype=np.float32)).astype(np.float64)
        deviation = np.sqrt(np.sum((velocities - preferred[None, :]) ** 2, axis=1, dtype=np.float32)).astype(np.float64)
        score = goal_cost + 0.15 * deviation
        if len(obstacles):
            future_obstacles = obstacles[:, :2] + obstacle_velocities * self.time_horizon
            clearance = np.min(
                np.linalg.norm(future_obstacles[None, :, :] - future[:, None, :], axis=-1) - obstacles[None, :, 2], axis=1
            )
            score = score + 0.35 / np.maximum(clearance.astype(np.float64), 0.05)
        return velocities[int(np.argmin(score))].astype(np.float32)

    def _candidate_velocities(self, preferred: np.ndarray, max_speed: float) -> list[np.ndarray]:
        preferred_angle = float(np.arctan2(preferred[1], preferred[0]))
        angles = np.linspace(-np.pi, np.pi, self.candidate_angles, endpoint=False) + preferred_angle
        speeds = (0.35 * max_speed, 0.65 * max_speed, min(self.preferred_speed, max_speed), max_speed)
        candidates = [preferred.astype(np.float32)]
        for speed in speeds:
            for angle in angles:
                candidates.append(np.array([np.cos(angle) * speed, np.sin(angle) * speed], dtype=np.float32))
        return candidates

    def _safe_mask(
        self,
        robot: np.ndarray,
        velocities: np.ndarray,
        obstacles: np.ndarray,
        robot_radius: float,
        obstacle_velocities: np.ndarray,
    ) -> np.ndarray:
        """Vectorised ``_is_safe_velocity`` over all candidates (same float32 arithmetic).

        Identical results to the per-candidate loop (checked against the locked test
        manifest), ~20x faster with 5-12 obstacles.
        """
        if len(obstacles) == 0:
            return np.ones(len(velocities), dtype=bool)
        times = np.linspace(0.0, self.time_horizon, 25, dtype=np.float32)
        positions = robot[None, None, :] + times[None, :, None] * velocities[:, None, :]  # (K, T, 2)
        paths = obstacles[:, None, :2] + times[None, :, None] * obstacle_velocities[:, None, :]  # (N, T, 2)
        clearance = np.linalg.norm(positions[:, None, :, :] - paths[None, :, :, :], axis=-1)  # (K, N, T)
        limit = obstacles[:, 2] + robot_radius + self.safety_margin  # (N,)
        return ~np.any(clearance <= limit[None, :, None], axis=(1, 2))

    def _is_safe_velocity(
        self,
        robot: np.ndarray,
        velocity: np.ndarray,
        obstacles: np.ndarray,
        robot_radius: float,
        obstacle_velocities: np.ndarray | None = None,
    ) -> bool:
        if len(obstacles) == 0:
            return True
        if obstacle_velocities is None:
            obstacle_velocities = np.zeros((len(obstacles), 2), dtype=np.float32)
        times = np.linspace(0.0, self.time_horizon, 25, dtype=np.float32)
        positions = robot[None, :] + times[:, None] * velocity[None, :]
        for obstacle, obstacle_velocity in zip(obstacles, obstacle_velocities):
            obstacle_path = obstacle[:2][None, :] + times[:, None] * obstacle_velocity[None, :]
            clearance = np.linalg.norm(positions - obstacle_path, axis=1)
            if np.any(clearance <= obstacle[2] + robot_radius + self.safety_margin):
                return False
        return True
