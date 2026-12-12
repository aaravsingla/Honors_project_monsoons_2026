import numpy as np

from src.env import NavEnv


def test_same_seed_recreates_same_scene() -> None:
    first = NavEnv()
    second = NavEnv()
    image_a, _ = first.reset(seed=123, num_obstacles=5)
    image_b, _ = second.reset(seed=123, num_obstacles=5)

    assert first.scene_signature() == second.scene_signature()
    assert np.array_equal(image_a, image_b)


def test_generated_scene_is_collision_free_at_start_and_goal() -> None:
    env = NavEnv()
    env.reset(seed=99, num_obstacles=10)

    assert not env.in_collision(env.robot_pos)
    goal_clearance = np.linalg.norm(env.obstacles[:, :2] - env.goal_pos, axis=1)
    assert np.all(goal_clearance > env.obstacles[:, 2] + env.config.goal_radius)


def test_step_detects_collision_after_action() -> None:
    env = NavEnv()
    env.reset(seed=0, num_obstacles=0)
    env.robot_pos = np.array([4.2, 5.0], dtype=np.float32)
    env.goal_pos = np.array([9.0, 9.0], dtype=np.float32)
    env.obstacles = np.array([[5.0, 5.0, 0.5]], dtype=np.float32)

    _, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0], dtype=np.float32))

    assert terminated
    assert not truncated
    assert reward == -1.0
    assert info["outcome"] == "collision"


def test_render_is_rgb_uint8() -> None:
    env = NavEnv()
    image, _ = env.reset(seed=4, num_obstacles=3)

    assert image.shape == (84, 84, 3)
    assert image.dtype == np.uint8
