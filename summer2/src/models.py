"""Neural-network components. PPO actor-critic heads are added in Part 5."""

from __future__ import annotations

import torch
from torch import nn


class VisualEncoder(nn.Module):
    """Compact CNN shared by visual BC now and PPO-GAIL later."""

    def __init__(self, image_channels: int = 3, feature_dim: int = 256) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flattened_dim = self.convolutions(torch.zeros(1, image_channels, 84, 84)).shape[1]
        self.projection = nn.Sequential(nn.Linear(flattened_dim, feature_dim), nn.ReLU())

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.projection(self.convolutions(observation))


class VisualBCPolicy(nn.Module):
    """Image-to-action supervised baseline with a shared action convention.

    ``head="regression"`` (the original baseline): tanh velocity trained by MSE.
    ``head="classifier"``: logits over ``AbsoluteVelocityBins(n_angles)``, trained by
    cross-entropy; ``forward`` returns the argmax bin's velocity (see src/action_head.py).
    """

    def __init__(
        self,
        *,
        image_channels: int = 3,
        action_dim: int = 2,
        action_scale: float = 1.0,
        feature_dim: int = 256,
        head: str = "regression",
        n_angles: int = 360,
    ) -> None:
        super().__init__()
        if head not in ("regression", "classifier"):
            raise ValueError(f"unknown head {head!r}")
        self.encoder = VisualEncoder(image_channels=image_channels, feature_dim=feature_dim)
        self.head_type = head
        self.action_scale = float(action_scale)
        if head == "regression":
            self.head = nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.ReLU(),
                nn.Linear(128, action_dim),
                nn.Tanh(),
            )
        else:
            from .action_head import AbsoluteVelocityBins

            self.bins = AbsoluteVelocityBins(n_angles=n_angles, max_speed=self.action_scale)
            self.head = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, self.bins.num_classes))

    def logits(self, observation: torch.Tensor) -> torch.Tensor:
        if self.head_type != "classifier":
            raise RuntimeError("logits() is only defined for the classifier head")
        return self.head(self.encoder(observation))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if self.head_type == "classifier":
            return self.bins.decode(self.logits(observation).argmax(-1))
        return self.head(self.encoder(observation)) * self.action_scale

    @torch.no_grad()
    def act(self, observation: torch.Tensor) -> torch.Tensor:
        return self.forward(observation)


class GaussianActorCritic(nn.Module):
    """CNN policy/value model with a correctly bounded tanh-Gaussian action."""

    def __init__(self, *, image_channels: int = 3, action_dim: int = 2, action_scale: float = 1.0, feature_dim: int = 256,
                 critic_detach: bool = False) -> None:
        super().__init__()
        self.encoder = VisualEncoder(image_channels=image_channels, feature_dim=feature_dim)
        # critic_detach: the value head reads stop-gradient encoder features, so the critic's
        # loss can never rewrite the (BC-initialised) shared encoder. See VISUAL_GAIL_DIAGNOSIS §2.1.
        self.critic_detach = bool(critic_detach)
        self.actor = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, action_dim))
        self.critic = nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, 1))
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.action_scale = float(action_scale)

    def _distribution(self, observations: torch.Tensor):
        features = self.encoder(observations)
        critic_features = features.detach() if self.critic_detach else features
        return torch.distributions.Normal(self.actor(features), self.log_std.exp()), self.critic(critic_features).squeeze(-1)

    def sample(self, observations: torch.Tensor):
        distribution, values = self._distribution(observations)
        raw_actions = distribution.rsample()
        actions = torch.tanh(raw_actions) * self.action_scale
        log_probs = self._squashed_log_prob(distribution, raw_actions)
        return actions, raw_actions, log_probs, values

    def deterministic_action(self, observations: torch.Tensor) -> torch.Tensor:
        distribution, _ = self._distribution(observations)
        return torch.tanh(distribution.mean) * self.action_scale

    def evaluate_raw_actions(self, observations: torch.Tensor, raw_actions: torch.Tensor):
        distribution, values = self._distribution(observations)
        log_probs = self._squashed_log_prob(distribution, raw_actions)
        entropy = distribution.entropy().sum(-1)
        return log_probs, entropy, values

    def value(self, observations: torch.Tensor) -> torch.Tensor:
        _, values = self._distribution(observations)
        return values

    def _squashed_log_prob(self, distribution, raw_actions: torch.Tensor) -> torch.Tensor:
        action = torch.tanh(raw_actions)
        correction = torch.log(self.action_scale * (1.0 - action.pow(2)) + 1e-6).sum(-1)
        return distribution.log_prob(raw_actions).sum(-1) - correction


class StateActionDiscriminator(nn.Module):
    """Separate visual discriminator returning expert-vs-policy logits."""

    def __init__(self, *, image_channels: int = 3, action_dim: int = 2, feature_dim: int = 256) -> None:
        super().__init__()
        self.encoder = VisualEncoder(image_channels=image_channels, feature_dim=feature_dim)
        self.head = nn.Sequential(
            nn.Linear(feature_dim + action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1),
        )

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.encoder(observations), actions), dim=-1)).squeeze(-1)
