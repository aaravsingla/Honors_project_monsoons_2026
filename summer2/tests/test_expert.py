import numpy as np

from src.env import NavEnv
from src.expert import VelocityObstacleExpert


def test_vo_expert_returns_finite_bounded_action() -> None:
    env = NavEnv()
    env.reset(seed=12, num_obstacles=5)
    action = VelocityObstacleExpert().act(env)

    assert action.shape == (2,)
    assert np.all(np.isfinite(action))
    assert np.linalg.norm(action) <= env.config.max_speed + 1e-6


def test_vo_expert_handles_empty_scene() -> None:
    env = NavEnv()
    env.reset(seed=12, num_obstacles=0)
    action = VelocityObstacleExpert().act(env)

    assert action[0] > 0
    assert action[1] > 0


def test_safety_margin_is_respected_whenever_a_safe_action_exists() -> None:
    """With margin m, the chosen velocity keeps clearance > radius + m over the horizon
    whenever at least one candidate does (otherwise the expert falls back to any candidate)."""
    import numpy as np

    from src.env import NavEnv
    from src.expert import VelocityObstacleExpert

    for margin in (0.05, 0.2, 0.3):
        env, expert = NavEnv(render=False), VelocityObstacleExpert(safety_margin=margin)
        checked = 0
        for seed in range(5):
            env.reset(seed=seed, num_obstacles=5)
            for _ in range(60):
                s = env.privileged_state()
                robot, obstacles = np.asarray(s["robot_pos"], np.float32), np.asarray(s["obstacles"], np.float32)
                vel = np.asarray(s["obstacle_velocities"], np.float32)
                preferred = np.asarray(s["goal_pos"], np.float32) - robot
                preferred = preferred / max(float(np.linalg.norm(preferred)), 1e-9) * 0.85
                any_safe = expert._safe_mask(robot, np.stack(expert._candidate_velocities(preferred, 1.0)), obstacles, 0.25, vel).any()
                action = expert.act(env)
                if any_safe:
                    assert expert._safe_mask(robot, action[None], obstacles, 0.25, vel)[0]
                    checked += 1
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
        assert checked > 50
