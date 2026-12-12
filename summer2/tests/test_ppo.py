import torch

from src.buffer import RolloutBatch, compute_gae
from src.models import GaussianActorCritic, StateActionDiscriminator


def test_actor_critic_samples_bounded_actions_and_finite_log_probs() -> None:
    model = GaussianActorCritic()
    actions, raw, log_probs, values = model.sample(torch.zeros(3, 3, 84, 84))
    new_log_probs, entropy, new_values = model.evaluate_raw_actions(torch.zeros(3, 3, 84, 84), raw)
    assert actions.shape == (3, 2)
    assert torch.all(actions.abs() <= 1.0)
    assert torch.isfinite(log_probs).all() and torch.isfinite(new_log_probs).all()
    assert entropy.shape == values.shape == new_values.shape == (3,)


def test_discriminator_and_gae_shapes() -> None:
    discriminator = StateActionDiscriminator()
    assert discriminator(torch.zeros(4, 3, 84, 84), torch.zeros(4, 2)).shape == (4,)
    batch = RolloutBatch(*(torch.zeros(3, 3, 84, 84), torch.zeros(3, 3, 84, 84), torch.zeros(3, 2), torch.zeros(3, 2), torch.zeros(3), torch.zeros(3), torch.tensor([0.0, 0.0, 1.0])))
    batch.rewards = torch.ones(3)
    completed = compute_gae(batch, torch.zeros(3), gamma=0.99, gae_lambda=0.95)
    assert completed.advantages.shape == completed.returns.shape == (3,)
