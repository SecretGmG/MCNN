import pytest
import torch
from mcnn_binary.v2.folded import MAX, row_bias_limits
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.folded_training import FoldedNetwork
from mcnn_neural.sharpening import (
    SharpenedNetwork,
    SharpeningSchedule,
    maximum_row_scale,
)


def test_schedule_sharpens_earlier_layers_before_later_layers():
    schedule = SharpeningSchedule()
    assert schedule.activation(0.20, 0, 5) == 0
    assert schedule.activation(0.40, 0, 5) == 1
    assert schedule.activation(0.40, 4, 5) == 0
    assert schedule.activation(0.80, 4, 5) == 1
    assert schedule.quantization(0.65) == 0
    assert schedule.quantization(0.90) == 1


@pytest.mark.parametrize("full", (False, True))
def test_export_matches_hard_inference_with_carry_and_rounded_zero(full):
    torch.set_num_threads(1)
    torch.manual_seed(51)
    layout = plan_stack((4, 8, 8, 4), full_weight_range=full)
    model = SharpenedNetwork(layout, carry_width=4).eval()
    inputs = torch.tensor(
        [[(value >> bit) & 1 for bit in range(4)] for value in range(16)],
        dtype=torch.uint8,
    )
    graph = model.to_network("sharpen-test", {})
    expected = torch.tensor([graph.evaluate(list(map(int, row))) for row in inputs])
    torch.testing.assert_close(model(inputs).long(), expected, rtol=0, atol=0)
    FoldedNetwork(layout).initialize_from(graph)
    hidden = model.hidden(inputs, progress=1, schedule=SharpeningSchedule())
    torch.testing.assert_close(hidden[:, :4], inputs.double(), rtol=0, atol=0)
    if full:
        for layer in model.layers:
            assert (
                layer.weight[layer.carry_width :] * layer.polarity[layer.carry_width :]
                >= 0
            ).all()
    else:
        for module in graph.modules[::2]:
            assert all(-15 <= value <= 15 for row in module.weights for value in row)


def test_outbound_rail_limits_scale_even_when_bias_cancels_cost():
    # Odd output rows can have a negative bias that offsets the upper source
    # bound. The outbound rail still cannot consume more than MAX.
    weight = torch.tensor([0.25, -0.10, 0.25, -0.10], dtype=torch.float64)
    bias = torch.tensor(-0.3, dtype=torch.float64)
    thresholds = torch.zeros(1, dtype=torch.float64)
    slopes = (-1, 1, -1, 1)
    scale = maximum_row_scale(weight, bias, thresholds, slopes, 1)
    strengths = [15 - sign * round(float(w) * scale) for w, sign in zip(weight, slopes)]
    low, high = row_bias_limits(strengths, 1)
    assert sum(max(15, value) for value in strengths[::2]) < MAX
    assert low <= round(float(bias) * scale) <= high
    assert scale > (MAX - 1000) / 0.5


def test_float_phase_has_nonzero_gradients_and_graded_activations():
    torch.manual_seed(17)
    model = SharpenedNetwork(plan_stack((4, 8, 4)))
    data = torch.randint(2, (16, 4)).double()
    output = model(data, progress=0)
    assert ((output > 0) & (output < 15)).any()
    assert (output != output.round()).any()
    output.square().mean().backward()
    assert model.layers[0].weight.grad.abs().sum() > 0


def test_five_bit_zero_row_keeps_offset_in_the_folded_range():
    model = SharpenedNetwork(plan_stack((4, 4))).eval()
    with torch.no_grad():
        model.layers[0].weight.zero_()
        model.layers[0].bias.fill_(0.8)
    graph = model.to_network("constant-row", {})
    FoldedNetwork(model.layout).initialize_from(graph)
    assert all(scale == 15 for scale in graph.metadata["quantization_scales"][0])
    assert graph.evaluate([0, 0, 0, 0]) == graph.evaluate([1, 1, 1, 1])


@pytest.mark.parametrize("full", (False, True))
def test_raw_head_uses_common_scale_and_nonnegative_exact_buffers(full):
    from mcnn_neural.folded import binary_stages

    torch.manual_seed(91)
    layout = plan_stack((4, 8, 4), full_weight_range=full, output_max=1)
    model = SharpenedNetwork(layout, carry_width=4, raw_output=True).eval()
    x = torch.tensor([[(v >> b) & 1 for b in range(4)] for v in range(16)])
    graph = model.to_network("raw_test", {})
    scale = graph.metadata["output_score_scale"]
    assert len(set(graph.metadata["quantization_scales"][-1])) == 1
    FoldedNetwork(layout).initialize_from(graph)
    stages = binary_stages(graph)
    buffers = []
    for row in x.tolist():
        for affine, activation in stages[:-1]:
            row = activation.evaluate(affine.evaluate(row))
        buffers.append(stages[-1][0].evaluate(row))
    expected = torch.tensor(buffers)
    assert expected.min() >= 0
    torch.testing.assert_close(
        (model(x) * scale).round().long(), expected, rtol=0, atol=0
    )
    # Nonnegativity holds for every possible binary head input, not just examples.
    head = stages[-1][0]
    assert all(
        b + sum(min(w, 0) for w in row) >= 0 for row, b in zip(head.weights, head.bias)
    )
