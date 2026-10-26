import torch

from mcnn.policy_model import (
    MinecraftPolicyConfig,
    MinecraftPolicyModel,
    select_legal_move,
)
from mcnn.policy_training import policy_loss


def test_policy_emits_all_actions_in_one_pass_and_round_trips(tmp_path) -> None:
    model = MinecraftPolicyModel(
        MinecraftPolicyConfig(
            game="test",
            action_count=7,
            hidden_sizes=(16,),
            shift_depths=(1, 1),
        )
    ).project_()
    inputs = torch.randint(0, 2, (3, 2, 7, 7), dtype=torch.float32)
    scores = model(inputs, mode="exact")
    assert scores.shape == (3, 7)
    assert model.physical_outputs(inputs, mode="exact").shape == (3, 8)
    assert torch.equal(scores, scores.round())

    path = tmp_path / "policy.pt"
    model.save(path)
    restored = MinecraftPolicyModel.load(path)
    assert torch.equal(scores, restored(inputs, mode="exact"))


def test_policy_selection_masks_illegal_outputs() -> None:
    model = MinecraftPolicyModel(
        MinecraftPolicyConfig(
            game="test",
            action_count=7,
            hidden_sizes=(16,),
            shift_depths=(1, 1),
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    legal = torch.tensor([False, False, True, False, True, False, False])
    move, scores = select_legal_move(model, torch.zeros(2, 7, 7), legal)
    assert move == 2
    assert scores.shape == (7,)


def test_go_policy_uses_fifty_logical_and_fifty_six_physical_outputs() -> None:
    model = MinecraftPolicyModel(
        MinecraftPolicyConfig(
            game="go7x7",
            action_count=50,
            hidden_sizes=(16,),
            shift_depths=(1, 1),
        )
    )
    assert model.config.output_size == 56
    assert model(torch.zeros(1, 2, 7, 7), mode="exact").shape == (1, 50)


def test_policy_loss_ignores_illegal_actions_without_nan() -> None:
    logits = torch.zeros(2, 3, requires_grad=True)
    values = torch.tensor([[2.0, 1.0, -1.0], [0.0, -1.0, -2.0]])
    legal = torch.tensor([[True, True, False], [True, False, False]])
    loss = policy_loss(logits, values, legal, target_temperature=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
