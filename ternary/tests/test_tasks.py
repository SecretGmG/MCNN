import torch

from mcnn.portable import portable_model
from mcnn.tasks.digits import build_digit_network
from mcnn.tasks.go import AREA, PASS_MOVE, GoBoard, build_go_network, go_policy


def portable_inference(model: dict[str, object], inputs: list[int]) -> list[int]:
    values = inputs
    for layer in model["layers"]:  # type: ignore[index]
        values = [
            sum(total > threshold for threshold in thresholds)
            for total, thresholds in (
                (
                    sum(weight * value for weight, value in zip(weights, values)),
                    thresholds,
                )
                for weights, thresholds in zip(
                    layer["weights"], layer["thresholds"]  # type: ignore[index]
                )
            )
        ]
    return values


def test_task_network_timing_and_physicality() -> None:
    digits = build_digit_network()
    go = build_go_network()
    assert digits.timing(include_output_handoff=True)["first_result_redstone_ticks"] == 2480
    assert go.timing(include_output_handoff=True)["first_result_redstone_ticks"] == 2776
    assert digits.physicality()["within_accumulator_limit"]
    assert go.physicality()["within_accumulator_limit"]


def test_portable_export_matches_exact_network() -> None:
    network = build_digit_network().eval()
    inputs = torch.randint(0, 2, (1, 144)).float()
    exported = portable_model(network, task="test", metadata={})
    expected = network(inputs, mode="exact")[0].int().tolist()
    assert portable_inference(exported, inputs[0].int().tolist()) == expected


def test_go_features_and_basic_capture() -> None:
    board = GoBoard()
    # Surround one white stone at B1 with black stones.
    for move in (0, 1, 8, PASS_MOVE, 2):
        board.play(move)
    assert board.cells[1] == 0
    assert board.black_prisoners == 1
    assert len(board.features()) == 104
    assert set(board.features()) <= {0, 1}


def test_go_policy_uses_two_nibbles() -> None:
    network = build_go_network().eval()
    inputs = torch.zeros((1, 104))
    raw = network(inputs, mode="exact")
    expected = raw[:, : AREA + 1] * 16 + raw[:, AREA + 1 : 2 * (AREA + 1)]
    assert torch.equal(go_policy(network, inputs), expected)
