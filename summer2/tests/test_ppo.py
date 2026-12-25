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


def _batch(dones, terminals=None):
    n = len(dones)
    batch = RolloutBatch(*(torch.zeros(n, 3, 84, 84), torch.zeros(n, 3, 84, 84), torch.zeros(n, 2), torch.zeros(n, 2),
                           torch.zeros(n), torch.zeros(n), torch.tensor(dones)))
    batch.terminals = None if terminals is None else torch.tensor(terminals)
    batch.rewards = torch.zeros(n)
    return batch


def test_gae_bootstraps_value_on_timeout_but_not_on_termination() -> None:
    next_values = torch.tensor([5.0])
    timeout = compute_gae(_batch([1.0], [0.0]), next_values, gamma=0.9, gae_lambda=0.95)
    crash = compute_gae(_batch([1.0], [1.0]), next_values, gamma=0.9, gae_lambda=0.95)
    legacy = compute_gae(_batch([1.0]), next_values, gamma=0.9, gae_lambda=0.95)  # terminals=None: old behaviour
    assert torch.isclose(timeout.advantages[0], torch.tensor(4.5))
    assert crash.advantages[0] == 0.0 and legacy.advantages[0] == 0.0


def test_gae_trace_is_cut_at_timeout() -> None:
    # step 0 ends by timeout; step 1 belongs to a new episode and must not leak into step 0
    batch = _batch([1.0, 0.0], [0.0, 0.0])
    batch.rewards = torch.tensor([0.0, 100.0])
    out = compute_gae(batch, torch.zeros(2), gamma=0.9, gae_lambda=0.95)
    assert out.advantages[0] == 0.0


def test_critic_detach_keeps_value_loss_out_of_encoder() -> None:
    for detach, expect_grad in ((False, True), (True, False)):
        model = GaussianActorCritic(critic_detach=detach)
        model.value(torch.rand(2, 3, 84, 84)).sum().backward()
        grad = model.encoder.convolutions[0].weight.grad
        assert (grad is not None and grad.abs().sum() > 0) == expect_grad
        assert model.critic[0].weight.grad.abs().sum() > 0


def test_random_shift_keeps_shape_and_is_identity_without_padding() -> None:
    from scripts.train_gail import random_shift
    images = torch.rand(5, 3, 84, 84)
    assert random_shift(images).shape == images.shape
    assert torch.equal(random_shift(images, pad=0), images)
