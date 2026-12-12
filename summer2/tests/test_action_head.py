from pathlib import Path

import numpy as np
import pytest
import torch

from src.action_head import AbsoluteVelocityBins, GoalRelativeCandidates
from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.il import MLPClassifierPolicy
from src.lidar import Lidar
from src.models import VisualBCPolicy


def test_absolute_bins_round_trip_and_error_bound():
    bins = AbsoluteVelocityBins(n_angles=360)
    assert bins.num_classes == 1441
    index = torch.from_numpy(bins.encode(bins.centres))
    assert torch.equal(index, torch.arange(1441))
    rng = np.random.default_rng(0)
    angle = rng.uniform(-np.pi, np.pi, 500)
    actions = np.stack([np.cos(angle), np.sin(angle)], 1).astype(np.float32)  # unit speed
    error = np.linalg.norm(bins.decode(torch.from_numpy(bins.encode(actions))).numpy() - actions, axis=1)
    assert error.max() <= np.sin(np.pi / 360) + 1e-6  # half a bin at speed 1


def test_goal_relative_candidates_reproduce_the_expert_exactly():
    env, lidar, expert, codebook = NavEnv(render=False), Lidar(), VelocityObstacleExpert(), GoalRelativeCandidates()
    assert codebook.num_classes == 289
    errors = []
    for seed in range(3):
        env.reset(seed=seed, num_obstacles=8, random_endpoints=True)
        for _ in range(60):
            obs = lidar.observe(env)
            action = expert.act(env)
            index, error = codebook.encode(obs[None], action[None])
            decoded = codebook.decode(torch.from_numpy(obs[None]), torch.from_numpy(index))[0].numpy()
            errors.append(max(float(error[0]), float(np.abs(decoded - action).max())))
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    assert max(errors) < 1e-4


def test_classifier_policies_output_bounded_velocities():
    image = torch.rand(4, 3, 84, 84)
    model = VisualBCPolicy(head="classifier", n_angles=360)
    assert model.logits(image).shape == (4, 1441)
    action = model(image)
    assert action.shape == (4, 2) and float(action.norm(dim=-1).max()) <= 1.0 + 1e-6
    obs = torch.rand(5, 35)
    for mode in ("goal_relative", "absolute"):
        policy = MLPClassifierPolicy(35, hidden=32, mode=mode)
        out = policy(obs)
        assert out.shape == (5, 2) and float(out.norm(dim=-1).max()) <= 1.0 + 1e-6


def test_regression_checkpoints_still_load():
    checkpoint_path = Path("runs/bc_s42/checkpoint_best.pt")
    if not checkpoint_path.exists():
        pytest.skip("trained baseline not present")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = VisualBCPolicy(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    assert model.head_type == "regression"
