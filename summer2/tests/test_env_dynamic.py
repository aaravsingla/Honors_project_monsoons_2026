import numpy as np

from src.env import NavEnv


def test_obstacle_speed_zero_matches_default_reset() -> None:
    a, b = NavEnv(), NavEnv()
    image_a, _ = a.reset(seed=60000, num_obstacles=5)
    image_b, _ = b.reset(seed=60000, num_obstacles=5, obstacle_speed=0.0)
    assert np.array_equal(image_a, image_b)
    assert not np.any(b.obstacle_velocities)


def test_moving_scene_has_same_initial_layout_as_static_scene() -> None:
    static, moving = NavEnv(), NavEnv()
    static.reset(seed=123, num_obstacles=5)
    moving.reset(seed=123, num_obstacles=5, obstacle_speed=0.5)
    assert static.scene_signature() == moving.scene_signature()
    assert np.allclose(np.linalg.norm(moving.obstacle_velocities, axis=1), 0.5)


def test_moving_obstacles_follow_constant_velocity_and_stay_in_bounds() -> None:
    env = NavEnv()
    env.reset(seed=7, num_obstacles=6, obstacle_speed=0.5)
    for _ in range(200):
        before, velocity = env.obstacles[:, :2].copy(), env.obstacle_velocities.copy()
        _, _, terminated, truncated, _ = env.step(np.zeros(2))
        moved = env.obstacles[:, :2]
        unbounced = np.all(env.obstacle_velocities == velocity, axis=1)
        assert np.allclose(moved[unbounced], before[unbounced] + velocity[unbounced] * env.config.dt, atol=1e-5)
        radii = env.obstacles[:, 2:3]
        assert np.all(moved >= radii - 1e-6) and np.all(moved <= env.config.world_size - radii + 1e-6)
        if terminated or truncated:
            break


def test_static_obstacles_do_not_move() -> None:
    env = NavEnv()
    env.reset(seed=3, num_obstacles=5)
    before = env.obstacles.copy()
    env.step(np.array([0.1, 0.1]))
    assert np.array_equal(before, env.obstacles)


def test_effective_velocity_predicts_next_obstacle_position_exactly_incl_walls() -> None:
    env = NavEnv()
    env.reset(seed=11, num_obstacles=6, obstacle_speed=0.5)
    bounces = 0
    for _ in range(300):
        predicted = env.obstacles[:, :2] + env.effective_obstacle_velocities() * env.config.dt
        before = env.obstacle_velocities.copy()
        _, _, terminated, truncated, _ = env.step(np.zeros(2))
        bounces += int(np.any(before != env.obstacle_velocities))
        assert np.allclose(env.obstacles[:, :2], predicted, atol=1e-5)
        if terminated or truncated:
            break
    assert bounces > 0  # the test actually exercised wall reflections
