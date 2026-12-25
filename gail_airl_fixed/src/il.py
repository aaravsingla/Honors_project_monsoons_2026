"""State-based imitation-learning components for the IL comparison (Entry 2).

Observation: ``src.lidar.Lidar`` (32 range rays + goal vector, 35-D); every obstacle is
visible at any density. Action: 2-D velocity, ``||a|| <= 1``.

Methods (all share the same MLP trunk sizes):
  * BC      -- ``MLPPolicy`` trained by MSE on expert (obs, action) pairs.
  * DAgger  -- the same policy, retrained on the aggregate of expert data and
               expert-labelled states visited by the learner (Ross et al., 2011).
  * GAIL    -- ``MLPActorCritic`` trained by PPO on rewards from ``MLPDiscriminator``
               (Ho & Ermon, 2016). No BC warm start, no BC loss: plain GAIL.
  * AIRL    -- ``MLPActorCritic`` + ``AIRLDiscriminator`` with the disentangled form
               f(s,a,s') = g(s) + gamma h(s') - h(s) (Fu et al., 2018). g(s) is a learned,
               state-only reward (true inverse RL: it is the recovered reward).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from .env import NavEnv
from .lidar import Lidar

ACTION_LIMIT = 0.999  # tanh-space clip used to invert expert actions for log-probs


def mlp(in_dim: int, out_dim: int, hidden: int = 256, layers: int = 2, spectral: bool = False) -> nn.Sequential:
    modules: list[nn.Module] = []
    dim = in_dim
    for _ in range(layers):
        linear = nn.Linear(dim, hidden)
        modules += [nn.utils.parametrizations.spectral_norm(linear) if spectral else linear, nn.Tanh()]
        dim = hidden
    last = nn.Linear(dim, out_dim)
    modules.append(nn.utils.parametrizations.spectral_norm(last) if spectral else last)
    return nn.Sequential(*modules)


class MLPPolicy(nn.Module):
    """Deterministic policy for BC / DAgger: obs -> tanh-bounded velocity."""

    def __init__(self, obs_dim: int, action_dim: int = 2, hidden: int = 256) -> None:
        super().__init__()
        self.net = mlp(obs_dim, action_dim, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class MLPClassifierPolicy(nn.Module):
    """BC / DAgger with a classification head (src/action_head.py) instead of MSE.

    ``mode="goal_relative"``: logits over the expert's own 289 candidates, decoded with the
    goal vector in the observation (exact). ``mode="absolute"``: a world-frame grid.
    ``forward`` returns the argmax candidate's velocity, so it is a drop-in for MLPPolicy.
    """

    def __init__(self, obs_dim: int, hidden: int = 256, mode: str = "goal_relative", n_angles: int = 360) -> None:
        super().__init__()
        from .action_head import AbsoluteVelocityBins, GoalRelativeCandidates

        if mode not in ("goal_relative", "absolute"):
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.n_angles = n_angles
        self.hidden = hidden
        self.codebook = GoalRelativeCandidates() if mode == "goal_relative" else AbsoluteVelocityBins(n_angles)
        self.net = mlp(obs_dim, self.codebook.num_classes, hidden)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def encode(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        if self.mode == "goal_relative":
            return self.codebook.encode(obs, actions)[0]
        return self.codebook.encode(actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        index = self.net(obs).argmax(-1)
        return self.codebook.decode(obs, index) if self.mode == "goal_relative" else self.codebook.decode(index)


class MLPActorCritic(nn.Module):
    """Tanh-squashed Gaussian policy + value function for PPO (GAIL, AIRL)."""

    def __init__(self, obs_dim: int, action_dim: int = 2, hidden: int = 256, initial_log_std: float = -0.5) -> None:
        super().__init__()
        self.actor = mlp(obs_dim, action_dim, hidden)
        self.critic = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((action_dim,), initial_log_std))

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @staticmethod
    def squashed_log_prob(dist: torch.distributions.Normal, raw: torch.Tensor) -> torch.Tensor:
        return dist.log_prob(raw).sum(-1) - torch.log(1.0 - torch.tanh(raw).pow(2) + 1e-6).sum(-1)

    def sample(self, obs: torch.Tensor):
        dist = self.distribution(obs)
        raw = dist.sample()
        return torch.tanh(raw), raw, self.squashed_log_prob(dist, raw), self.value(obs)

    def log_prob_of_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log pi(a|s) for actions given in env space (used for expert actions in AIRL)."""
        raw = torch.atanh(actions.clamp(-ACTION_LIMIT, ACTION_LIMIT))
        return self.squashed_log_prob(self.distribution(obs), raw)

    def evaluate(self, obs: torch.Tensor, raw: torch.Tensor):
        dist = self.distribution(obs)
        return self.squashed_log_prob(dist, raw), dist.entropy().sum(-1), self.value(obs)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(obs))


class MLPDiscriminator(nn.Module):
    """GAIL discriminator D(s, a) -> logit of 'expert'."""

    def __init__(self, obs_dim: int, action_dim: int = 2, hidden: int = 256) -> None:
        super().__init__()
        self.net = mlp(obs_dim + action_dim, 1, hidden)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, actions], -1)).squeeze(-1)


class AIRLDiscriminator(nn.Module):
    """AIRL: logit = f(s,a,s') - log pi(a|s), f = g(s) + gamma (1-done) h(s') - h(s)."""

    def __init__(self, obs_dim: int, hidden: int = 256, gamma: float = 0.99) -> None:
        super().__init__()
        self.g = mlp(obs_dim, 1, hidden)  # recovered (state-only) reward
        self.h = mlp(obs_dim, 1, hidden)  # shaping potential
        self.gamma = gamma

    def f(self, obs, next_obs, dones) -> torch.Tensor:
        g = self.g(obs).squeeze(-1)
        return g + self.gamma * (1.0 - dones) * self.h(next_obs).squeeze(-1) - self.h(obs).squeeze(-1)

    def forward(self, obs, next_obs, dones, log_pi) -> torch.Tensor:
        return self.f(obs, next_obs, dones) - log_pi

    def reward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.g(obs).squeeze(-1)


# ------------------------------------------------------------------- rollouts


@dataclass
class EpisodeOutcome:
    seed: int
    outcome: str
    steps: int
    path_length: float


def run_episode(env: NavEnv, lidar: Lidar, act: Callable[[np.ndarray], np.ndarray], seed: int, num_obstacles: int,
                record: list | None = None, expert=None) -> EpisodeOutcome:
    """Roll out ``act`` on one random-endpoint scene.

    If ``record`` is a list and ``expert`` is given, every visited (obs, expert action) pair
    is appended (this is the DAgger labelling step).
    """
    env.reset(seed=seed, num_obstacles=num_obstacles, random_endpoints=True)
    length = 0.0
    while True:
        obs = lidar.observe(env)
        if record is not None and expert is not None:
            record.append((obs, expert.act(env)))
        previous = env.robot_pos.copy()
        _, _, terminated, truncated, info = env.step(env.clip_action(np.asarray(act(obs), dtype=np.float32)))
        length += float(np.linalg.norm(env.robot_pos - previous))
        if terminated or truncated:
            return EpisodeOutcome(seed, str(info["outcome"]), int(info["steps"]), length)


def evaluate(act: Callable[[np.ndarray], np.ndarray], seeds: list[int], num_obstacles: int) -> tuple[list[EpisodeOutcome], float]:
    env, lidar = NavEnv(render=False), Lidar()
    outcomes = [run_episode(env, lidar, act, seed, num_obstacles) for seed in seeds]
    return outcomes, sum(o.outcome == "success" for o in outcomes) / len(outcomes)


def torch_policy(model: nn.Module) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a policy (MLPPolicy or MLPActorCritic, deterministic) as numpy obs -> action."""
    model.eval()

    def act(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0)
            out = model.deterministic(x) if isinstance(model, MLPActorCritic) else model(x)
            return out[0].numpy()

    return act


def straight_to_goal(obs: np.ndarray) -> np.ndarray:
    """Baseline that ignores obstacles: unit velocity toward the goal (from the observation)."""
    goal = obs[-3:-1]
    return goal / max(float(np.linalg.norm(goal)), 1e-9)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a: list[bool], b: list[bool]) -> float:
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) * 0.5**n)
