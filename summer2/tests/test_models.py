import torch

from src.models import VisualBCPolicy


def test_visual_bc_has_bounded_two_dimensional_action() -> None:
    model = VisualBCPolicy(action_scale=1.0)
    actions = model(torch.zeros(4, 3, 84, 84))

    assert actions.shape == (4, 2)
    assert torch.all(actions <= 1.0)
    assert torch.all(actions >= -1.0)
