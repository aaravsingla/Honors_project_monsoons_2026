import numpy as np
import pytest

from src.cbf_filter import CBFConfig, CBFSafetyFilter, row_dot, solve_2d_qp
from src.env import NavEnv


def _true_h(pos, obstacle, robot_radius=0.25, margin=0.0):
    """Clearance to the true obstacle surface (no filter buffer)."""
    return float(np.linalg.norm(pos - obstacle[:2]) - obstacle[2] - robot_radius - margin)


def _random_case(rng, n_obstacles=5, moving=False):
    obstacles = np.column_stack([rng.uniform(1.5, 8.5, (n_obstacles, 2)), rng.uniform(0.35, 0.7, n_obstacles)])
    while True:
        pos = rng.uniform(0.5, 9.5, 2)
        if all(_true_h(pos, o) > 0 for o in obstacles):
            break
    velocities = rng.uniform(-0.5, 0.5, (n_obstacles, 2)) if moving else np.zeros((n_obstacles, 2))
    nominal = rng.uniform(-1.5, 1.5, 2)
    return pos, obstacles, velocities, nominal


# ------------------------------------------------------------------ the QP solver


def test_qp_returns_target_when_feasible() -> None:
    G = np.array([[1.0, 0.0]])
    assert np.allclose(solve_2d_qp(np.array([0.2, 3.0]), G, np.array([1.0])), [0.2, 3.0])


def test_qp_projects_onto_single_halfplane() -> None:
    G = np.array([[1.0, 0.0]])
    assert np.allclose(solve_2d_qp(np.array([2.0, 3.0]), G, np.array([1.0])), [1.0, 3.0])


def test_qp_detects_infeasibility() -> None:
    G = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert solve_2d_qp(np.zeros(2), G, np.array([-1.0, -1.0, 1.0, 1.0])) is None  # x <= -1 and x >= 1


def test_qp_matches_brute_force_and_osqp() -> None:
    rng = np.random.default_rng(0)
    cbf = CBFSafetyFilter()
    osqp = pytest.importorskip("osqp")
    from scipy import sparse

    for _ in range(200):
        pos, obstacles, velocities, nominal = _random_case(rng, moving=True)
        result = cbf(nominal, pos, obstacles, velocities)
        if result.status != "modified":
            continue
        h = cbf.barrier_values(pos, obstacles)
        G_s, g_s, _ = cbf._obstacle_constraints(pos, obstacles, velocities, h)
        G_h, g_h, _ = cbf._hard_constraints(pos)
        G, g = np.vstack([G_s, G_h]), np.concatenate([g_s, g_h])
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(np.eye(2)), q=-nominal, A=sparse.csc_matrix(G),
            l=np.full(len(g), -np.inf), u=g, eps_abs=1e-10, eps_rel=1e-10, polishing=True, verbose=False,
        )
        reference = solver.solve(raise_error=False).x
        assert np.linalg.norm(result.action - reference) < 1e-4
        # brute force: no feasible grid point is closer than the returned optimum
        grid = np.stack(np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 161)), -1).reshape(-1, 2)
        grid = grid[np.all(row_dot(grid, G) <= g + 1e-12, axis=1)]
        assert np.min(np.linalg.norm(grid - nominal, axis=1)) >= result.intervention - 1e-5


# ------------------------------------------------------------- filter properties


def test_safe_nominal_passes_unchanged() -> None:
    cbf = CBFSafetyFilter()
    result = cbf(np.array([0.5, 0.0]), np.array([1.0, 1.0]), np.array([[8.0, 8.0, 0.5]]))
    assert result.status == "pass"
    assert np.allclose(result.action, [0.5, 0.0])
    assert result.intervention == 0.0


def test_head_on_command_is_slowed_to_satisfy_dt_cbf() -> None:
    cbf = CBFSafetyFilter(CBFConfig(gamma=0.5))
    obstacle = np.array([5.0, 5.0, 0.5])
    pos = np.array([4.1, 5.0])  # h = 0.9 - 0.75 = 0.15
    result = cbf(np.array([1.0, 0.0]), pos, obstacle[None])
    assert result.status == "modified"
    buf = cbf.config.numerical_buffer
    assert _true_h(next_pos := pos + result.action * 0.15, obstacle, margin=buf) >= 0.5 * _true_h(pos, obstacle, margin=buf) - 1e-9
    assert _true_h(next_pos, obstacle) > 0


@pytest.mark.parametrize("moving", [False, True])
def test_discrete_time_cbf_condition_holds_on_random_scenes(moving: bool) -> None:
    """Core guarantee: whenever the QP is feasible, h(k+1) >= (1 - gamma) h(k) exactly."""
    rng = np.random.default_rng(1)
    gamma, dt = 0.5, 0.15
    cbf = CBFSafetyFilter(CBFConfig(gamma=gamma, dt=dt))
    checked = 0
    for _ in range(2000):
        pos, obstacles, velocities, nominal = _random_case(rng, moving=moving)
        result = cbf(nominal, pos, obstacles, velocities)
        if result.status == "relaxed":
            continue
        checked += 1
        next_pos = pos + result.action * dt
        for obstacle, velocity in zip(obstacles, velocities):
            moved = np.array([*(obstacle[:2] + velocity * dt), obstacle[2]])
            buf = cbf.config.numerical_buffer
            assert _true_h(next_pos, moved, margin=buf) >= (1 - gamma) * _true_h(pos, obstacle, margin=buf) - 1e-9
    assert checked > 1500


def test_speed_limit_and_walls_always_hold() -> None:
    rng = np.random.default_rng(2)
    cbf = CBFSafetyFilter()
    for _ in range(2000):
        pos, obstacles, velocities, nominal = _random_case(rng, moving=True)
        result = cbf(nominal * 3, pos, obstacles, velocities)
        assert np.linalg.norm(result.action) <= 1.0 + 1e-9
        next_pos = pos + result.action * 0.15
        assert np.all(next_pos >= 0.25 - 1e-9) and np.all(next_pos <= 9.75 + 1e-9)


def test_static_obstacles_are_never_infeasible() -> None:
    """u = 0 satisfies every static constraint inside the safe set, so no relaxation is needed."""
    rng = np.random.default_rng(3)
    cbf = CBFSafetyFilter()
    for _ in range(2000):
        pos, obstacles, _, nominal = _random_case(rng, moving=False)
        assert cbf(nominal, pos, obstacles).status in {"pass", "modified"}


def test_infeasible_case_is_relaxed_and_reported() -> None:
    """Robot pinned in a corner, two obstacles closing in from both open sides."""
    cbf = CBFSafetyFilter()
    pos = np.array([0.25, 0.25])
    obstacles = np.array([[1.05, 0.25, 0.5], [0.25, 1.05, 0.5]])  # h = 0.05 each
    velocities = np.array([[-1.0, 0.0], [0.0, -1.0]])
    result = cbf(np.zeros(2), pos, obstacles, velocities)
    assert result.status == "relaxed"
    assert result.slack > 0
    assert np.linalg.norm(result.action) <= 1.0 + 1e-9


def test_margin_makes_filter_robust_to_bounded_estimation_error() -> None:
    """If ||c_hat - c|| + |r_hat - r| <= eps and margin = eps, the TRUE next state is safe."""
    rng = np.random.default_rng(4)
    eps = 0.15
    cbf = CBFSafetyFilter(CBFConfig(margin=eps))
    for _ in range(2000):
        pos, obstacles, _, nominal = _random_case(rng)
        noise_dir = rng.normal(size=(len(obstacles), 2))
        noise_dir /= np.linalg.norm(noise_dir, axis=1, keepdims=True)
        split = rng.uniform(0, 1, len(obstacles))
        estimate = obstacles.copy()
        estimate[:, :2] += noise_dir * (split * eps)[:, None]
        estimate[:, 2] += rng.choice([-1, 1], len(obstacles)) * (1 - split) * eps
        if np.any(cbf.barrier_values(pos, estimate) < 0):
            continue  # robot already inside an estimated (inflated) obstacle: recovery mode
        result = cbf(nominal, pos, estimate)
        if result.status == "relaxed":
            continue
        next_pos = pos + result.action * 0.15
        assert all(_true_h(next_pos, o) >= -1e-9 for o in obstacles)


def test_closed_loop_go_to_goal_never_collides() -> None:
    """A policy that ignores obstacles becomes collision-free once filtered (static, ground truth)."""
    env, cbf = NavEnv(), CBFSafetyFilter()
    for seed in range(60000, 60040):
        env.reset(seed=seed, num_obstacles=8)
        while True:
            direction = env.goal_pos - env.robot_pos
            nominal = direction / max(np.linalg.norm(direction), 1e-9)
            action = cbf(nominal, env.robot_pos, env.obstacles).action
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert info["outcome"] != "collision"


def test_env_clipping_never_changes_filtered_action() -> None:
    rng = np.random.default_rng(5)
    env, cbf = NavEnv(), CBFSafetyFilter()
    for _ in range(500):
        pos, obstacles, _, nominal = _random_case(rng)
        action = cbf(nominal * 2, pos, obstacles).action
        assert np.allclose(env.clip_action(action), action, atol=1e-6)  # env stores float32


def test_ground_truth_filter_has_no_collision_without_relaxation_on_moving_obstacles() -> None:
    """Prop. 1 in closed loop: with exact (wall-aware) obstacle motion, every collision
    must happen in an episode where the QP had to be relaxed."""
    env, cbf = NavEnv(), CBFSafetyFilter()
    for seed in range(60000, 60030):
        env.reset(seed=seed, num_obstacles=5, obstacle_speed=0.5)
        relaxed = 0
        while True:
            direction = env.goal_pos - env.robot_pos
            nominal = direction / max(np.linalg.norm(direction), 1e-9)
            result = cbf(nominal, env.robot_pos, env.obstacles, env.effective_obstacle_velocities())
            relaxed += result.status == "relaxed"
            _, _, terminated, truncated, info = env.step(result.action)
            if terminated or truncated:
                break
        assert info["outcome"] != "collision" or relaxed > 0
