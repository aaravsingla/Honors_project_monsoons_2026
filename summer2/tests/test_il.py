import numpy as np
import torch

from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.il import AIRLDiscriminator, MLPActorCritic, straight_to_goal
from src.lidar import Lidar


def test_lidar_reads_obstacle_surface_and_walls() -> None:
    env = NavEnv(render=False)
    env.reset(seed=0, num_obstacles=0)
    env.robot_pos = np.array([2.0, 5.0], dtype=np.float32)
    env.obstacles = np.array([[5.0, 5.0, 1.0]], dtype=np.float32)
    lidar = Lidar(n_rays=4, max_range=10.0)  # rays at 0, 90, 180, 270 degrees
    ranges = lidar.ranges(env.robot_pos, env.obstacles, 10.0)
    assert np.allclose(ranges, [2.0, 5.0, 2.0, 5.0])  # east hits obstacle surface at x=4; others hit walls


def test_lidar_sees_every_obstacle_regardless_of_count() -> None:
    env, lidar = NavEnv(render=False), Lidar()
    for n in (3, 8, 15):
        env.reset(seed=1, num_obstacles=n, random_endpoints=True)
        assert lidar.observe(env).shape == (lidar.dim,)


def test_default_reset_keeps_fixed_endpoints_and_scene() -> None:
    a, b = NavEnv(), NavEnv(render=False)
    a.reset(seed=60000, num_obstacles=5)
    b.reset(seed=60000, num_obstacles=5, random_endpoints=False)
    assert np.allclose(a.robot_pos, [1, 1]) and np.allclose(a.goal_pos, [9, 9])
    assert a.scene_signature() == b.scene_signature()


def test_random_endpoints_are_seeded_and_far_apart() -> None:
    a, b = NavEnv(render=False), NavEnv(render=False)
    for seed in range(50):
        a.reset(seed=seed, num_obstacles=8, random_endpoints=True)
        b.reset(seed=seed, num_obstacles=8, random_endpoints=True)
        assert np.array_equal(a.robot_pos, b.robot_pos) and np.array_equal(a.goal_pos, b.goal_pos)
        assert np.linalg.norm(a.goal_pos - a.robot_pos) >= 6.0
        assert not a.in_collision(a.robot_pos)


def test_straight_to_goal_points_at_goal() -> None:
    env, lidar = NavEnv(render=False), Lidar()
    env.reset(seed=3, num_obstacles=0, random_endpoints=True)
    action = straight_to_goal(lidar.observe(env))
    expected = (env.goal_pos - env.robot_pos) / np.linalg.norm(env.goal_pos - env.robot_pos)
    assert np.allclose(action, expected, atol=1e-5)


def test_vectorised_expert_safety_matches_per_candidate_loop() -> None:
    env, expert = NavEnv(render=False), VelocityObstacleExpert()
    rng = np.random.default_rng(0)
    for i in range(100):
        env.reset(seed=700_000 + i, num_obstacles=int(rng.integers(3, 12)), obstacle_speed=float(rng.choice([0.0, 0.5])), random_endpoints=True)
        s = env.privileged_state()
        candidates = np.stack(expert._candidate_velocities(np.array([0.6, 0.2], dtype=np.float32), 1.0))
        loop = [expert._is_safe_velocity(s["robot_pos"], v, s["obstacles"], 0.25, s["obstacle_velocities"]) for v in candidates]
        assert np.array_equal(np.array(loop), expert._safe_mask(s["robot_pos"], candidates, s["obstacles"], 0.25, s["obstacle_velocities"]))


def test_actor_log_prob_of_env_actions_matches_sampling_log_prob() -> None:
    torch.manual_seed(0)
    agent = MLPActorCritic(35)
    obs = torch.randn(64, 35)
    actions, raw, logp, _ = agent.sample(obs)
    keep = actions.abs().max(-1).values < 0.99  # away from the tanh clip used for expert actions
    assert torch.allclose(agent.log_prob_of_actions(obs, actions)[keep], logp[keep], atol=1e-3)


def test_airl_shaping_term_is_masked_at_episode_end() -> None:
    disc = AIRLDiscriminator(35)
    obs, nxt = torch.randn(8, 35), torch.randn(8, 35)
    done = torch.ones(8)
    f = disc.f(obs, nxt, done)
    expected = disc.g(obs).squeeze(-1) - disc.h(obs).squeeze(-1)
    assert torch.allclose(f, expected)
