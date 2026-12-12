import numpy as np
import torch

from src.env import EnvConfig, NavEnv
from src.perception import (
    ObstacleDetector,
    ObstacleTracker,
    decode,
    grid_to_world,
    make_targets,
    match_detections,
    render_labelled_scene,
    world_to_grid,
)


def test_grid_world_roundtrip() -> None:
    config = EnvConfig()
    xy = np.random.default_rng(0).uniform(0, 10, (100, 2))
    assert np.allclose(grid_to_world(world_to_grid(xy, config), config), xy)


def test_perfect_network_output_decodes_to_ground_truth() -> None:
    """make_targets and decode are exact inverses (no hidden coordinate bug)."""
    env = NavEnv()
    for seed in range(20):
        _, truth = render_labelled_scene(env, 100_000 + seed, 6, shuffle_fraction=0.0)
        t = make_targets(truth, env.config)
        outputs = {
            "heatmap": torch.from_numpy(np.where(t["heatmap"] == 1, 10.0, -10.0)).float()[None, None],
            "offset": torch.from_numpy(t["offset"])[None],
            "radius": torch.from_numpy(t["radius"])[None, None],
        }
        decoded = decode(outputs, env.config)[0]
        pairs = match_detections(decoded, truth)
        assert len(pairs) == len(truth)
        for i, j in pairs:
            assert np.allclose(decoded[i], truth[j], atol=1e-4)


def test_detector_output_shapes() -> None:
    out = ObstacleDetector()(torch.zeros(2, 3, 84, 84))
    assert out["heatmap"].shape == (2, 1, 42, 42)
    assert out["offset"].shape == (2, 2, 42, 42)
    assert out["radius"].shape == (2, 1, 42, 42)


def test_matching_is_one_to_one_and_gated() -> None:
    pred = np.array([[1.0, 1.0, 0.5], [1.1, 1.0, 0.5], [9.0, 9.0, 0.5]])
    truth = np.array([[1.05, 1.0, 0.5], [5.0, 5.0, 0.5]])
    assert match_detections(pred, truth, gate=0.6) == [(0, 0)] or match_detections(pred, truth, gate=0.6) == [(1, 0)]


def test_tracker_recovers_constant_velocity() -> None:
    tracker = ObstacleTracker(dt=0.15)
    velocity = np.array([0.4, -0.2])
    for k in range(8):
        centre = np.array([3.0, 6.0]) + velocity * 0.15 * k
        obstacles, velocities = tracker.update(np.array([[*centre, 0.5]]))
    assert np.allclose(velocities[0], velocity, atol=1e-9)
    assert np.allclose(obstacles[0, :2], centre)


def test_tracker_new_track_starts_with_zero_velocity() -> None:
    tracker = ObstacleTracker(dt=0.15)
    _, velocities = tracker.update(np.array([[2.0, 2.0, 0.5]]))
    assert np.allclose(velocities, 0.0)
