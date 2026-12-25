"""On-policy storage and GAE calculations for PPO-GAIL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RolloutBatch:
    observations: torch.Tensor
    next_observations: torch.Tensor
    actions: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor | None = None
    # True termination (collision/goal). ``None`` means "same as dones" (old behaviour:
    # timeouts were treated as terminals). With it set, GAE bootstraps V(s') on timeouts.
    terminals: torch.Tensor | None = None
    returns: torch.Tensor | None = None
    advantages: torch.Tensor | None = None


class RolloutBuffer:
    def __init__(self) -> None:
        self.observations: list[np.ndarray] = []
        self.next_observations: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.raw_actions: list[np.ndarray] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []
        self.dones: list[float] = []
        self.terminals: list[float] = []

    def add(self, observation, next_observation, action, raw_action, log_prob: float, value: float, done: bool,
            terminal: bool | None = None) -> None:
        """``done`` ends the episode (cuts GAE); ``terminal`` (default: ``done``) says whether
        it was a true termination, i.e. no bootstrap from V(next_observation)."""
        self.observations.append(np.asarray(observation, dtype=np.uint8).copy())
        self.next_observations.append(np.asarray(next_observation, dtype=np.uint8).copy())
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.raw_actions.append(np.asarray(raw_action, dtype=np.float32).copy())
        self.log_probs.append(float(log_prob))
        self.values.append(float(value))
        self.dones.append(float(done))
        self.terminals.append(float(done if terminal is None else terminal))

    def to_batch(self, device: torch.device) -> RolloutBatch:
        return RolloutBatch(
            observations=torch.from_numpy(np.stack(self.observations)).permute(0, 3, 1, 2).float().div(255.0).to(device),
            next_observations=torch.from_numpy(np.stack(self.next_observations)).permute(0, 3, 1, 2).float().div(255.0).to(device),
            actions=torch.from_numpy(np.stack(self.actions)).to(device),
            raw_actions=torch.from_numpy(np.stack(self.raw_actions)).to(device),
            old_log_probs=torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            values=torch.tensor(self.values, dtype=torch.float32, device=device),
            dones=torch.tensor(self.dones, dtype=torch.float32, device=device),
            terminals=torch.tensor(self.terminals, dtype=torch.float32, device=device),
        )

    def __len__(self) -> int:
        return len(self.observations)


def compute_gae(batch: RolloutBatch, next_values: torch.Tensor, *, gamma: float, gae_lambda: float) -> RolloutBatch:
    if batch.rewards is None:
        raise ValueError("Set discriminator rewards before computing GAE")
    advantages = torch.zeros_like(batch.rewards)
    running_advantage = torch.zeros((), device=batch.rewards.device)
    terminals = batch.dones if batch.terminals is None else batch.terminals
    for index in range(len(batch.rewards) - 1, -1, -1):
        not_done = 1.0 - batch.dones[index]          # episode continues -> carry the GAE trace
        not_terminal = 1.0 - terminals[index]        # not a true termination -> bootstrap V(s')
        delta = batch.rewards[index] + gamma * next_values[index] * not_terminal - batch.values[index]
        running_advantage = delta + gamma * gae_lambda * not_done * running_advantage
        advantages[index] = running_advantage
    batch.advantages = advantages
    batch.returns = advantages + batch.values
    return batch
