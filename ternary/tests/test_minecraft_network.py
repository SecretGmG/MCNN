import pytest
import torch

from mcnn.minecraft_network import (
    ACCUMULATOR_BUFFER_MAX,
    ACCUMULATOR_LIMIT,
    ACCUMULATOR_ZERO,
    MinecraftLayer,
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
    barrel_shifter_connection_mask,
    barrel_shifter_schedule,
    logical_order_physical_indices,
    physical_order_logical_indices,
)


def test_accumulator_encoding_covers_both_signed_endpoints() -> None:
    assert ACCUMULATOR_ZERO == 512
    assert ACCUMULATOR_BUFFER_MAX == 1024
    assert ACCUMULATOR_BUFFER_MAX + 1 == 1025
    assert -ACCUMULATOR_LIMIT + ACCUMULATOR_ZERO == 0
    assert ACCUMULATOR_LIMIT + ACCUMULATOR_ZERO == 1024


def test_four_neuron_shifter_schedule_contains_one_propagating_bubble() -> None:
    assert barrel_shifter_schedule(4).T.tolist() == [
        [0, 1, 2, 3],
        [-1, 0, 1, 2],
        [3, -1, 0, 1],
        [2, 3, -1, 0],
        [1, 2, 3, -1],
    ]


def test_dense_shifter_schedule_visits_every_input_and_one_bubble() -> None:
    schedule = barrel_shifter_schedule(8)
    assert schedule.shape == (8, 9)
    for row in schedule:
        assert sorted(row.tolist()) == [-1, *range(8)]


def test_three_slice_schedule_moves_the_carry_and_bubble_explicitly() -> None:
    schedule = barrel_shifter_schedule(12, cycle_count=4)
    assert schedule.T.tolist() == [
        list(range(12)),
        [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [11, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [10, 11, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
    ]


def test_logical_order_is_consecutive_along_the_physical_path() -> None:
    assert physical_order_logical_indices(12).tolist() == [
        0,
        3,
        6,
        9,
        1,
        4,
        7,
        10,
        2,
        5,
        8,
        11,
    ]
    assert logical_order_physical_indices(12).tolist() == [
        0,
        4,
        8,
        1,
        5,
        9,
        2,
        6,
        10,
        3,
        7,
        11,
    ]


def test_sparse_schedule_is_a_consecutive_logical_diagonal_strip() -> None:
    schedule = barrel_shifter_schedule(12, cycle_count=5)
    for output_index, row in enumerate(schedule.tolist()):
        expected = [
            (output_index - cycle) % 13 for cycle in range(5)
        ]
        expected = [-1 if source == 12 else source for source in expected]
        assert row == expected


def test_external_input_starts_at_zero_and_handoff_at_one_cycle() -> None:
    external = barrel_shifter_schedule(8)
    handoff = barrel_shifter_schedule(8, phase_cycles=1)
    assert external[:, 0].tolist() == list(range(8))
    assert handoff[:, 0].tolist() == [-1, 0, 1, 2, 3, 4, 5, 6]

    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(
                MinecraftLayerConfig(output_size=8, weight_cycles=9),
                MinecraftLayerConfig(output_size=8, weight_cycles=9),
            ),
        )
    )
    assert [layer.shifter_phase_cycles for layer in network.layers] == [2, 1]


def test_shifter_connection_mask_ignores_bubbles() -> None:
    mask = barrel_shifter_connection_mask(24, 24, cycle_count=16)
    assert mask.shape == (24, 24)
    schedule = barrel_shifter_schedule(24, 24, 16)
    assert torch.equal(mask.sum(1), (schedule >= 0).sum(1))
    assert barrel_shifter_connection_mask(24, 24, 25).all()


def test_exact_layer_uses_ternary_weights_and_threshold_count() -> None:
    layer = MinecraftLayer(
        8,
        MinecraftLayerConfig(output_size=8, weight_cycles=9),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
    )
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, :3] = torch.tensor([0.6, -0.6, 0.4])
        layer.threshold[0] = torch.arange(-2, 12)
    inputs = torch.tensor([[5.0, 2.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    # Rounded weights are +1, -1, 0, so the preactivation is three.
    assert layer(inputs, mode="exact")[0, 0] == 6


def test_every_logical_neuron_has_independent_thresholds() -> None:
    layer = MinecraftLayer(
        8,
        MinecraftLayerConfig(output_size=8, weight_cycles=9),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
    )
    assert layer.threshold.shape == (8, 14)
    assert layer.bias.shape == (8,)
    with torch.no_grad():
        layer.threshold[0] = torch.arange(14)
        layer.threshold[2] = torch.arange(14)
        layer.threshold[1] = 2 * torch.arange(14)
        layer.bias[[0, 2, 4, 6]] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    expanded = layer.ordered_threshold(rounded=True)
    assert not torch.equal(expanded[0], expanded[2])
    assert torch.equal(expanded[0] - expanded[0, 0], expanded[2] - expanded[2, 0])
    assert not torch.equal(expanded[0] - expanded[0, 0], expanded[1] - expanded[1, 0])


def test_activation_counts_positive_residual_before_subtraction() -> None:
    layer = MinecraftLayer(
        8,
        MinecraftLayerConfig(output_size=8, weight_cycles=9, activation_steps=2),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
    )
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias[:4] = torch.tensor([0, -1, -2, -3])
        layer.threshold.fill_(1)
    outputs = layer(torch.zeros(1, 8), mode="exact")
    assert torch.equal(outputs[0, :4], torch.tensor([0.0, 1.0, 2.0, 2.0]))


def test_binary_activation_uses_only_the_bias_sample() -> None:
    layer = MinecraftLayer(
        8,
        MinecraftLayerConfig(output_size=8, weight_cycles=9, activation_steps=1),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
    )
    assert layer.threshold.shape == (8, 0)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias[:2] = torch.tensor([0, -1])
    outputs = layer(torch.zeros(1, 8), mode="exact")
    assert torch.equal(outputs[0, :2], torch.tensor([0.0, 1.0]))


def test_inactive_outputs_are_physically_present_but_forced_to_zero() -> None:
    layer = MinecraftLayer(
        16,
        MinecraftLayerConfig(
            output_size=16,
            active_output_size=5,
            weight_cycles=17,
        ),
        initial_weight_std=1.0,
        surrogate_temperature=1.0,
    )
    with torch.no_grad():
        layer.bias.fill_(-15)
        layer.threshold.zero_()
    outputs = layer(torch.ones(2, 16), mode="exact")
    assert outputs.shape == (2, 16)
    assert torch.equal(outputs[:, 5:], torch.zeros_like(outputs[:, 5:]))
    assert not bool(layer.discrete_weight()[5:].any())
    assert torch.equal(
        layer.encoded_bias(rounded=True)[5:],
        torch.full((11,), 512.0),
    )


def test_exact_projection_limits_each_signed_accumulator_side() -> None:
    layer = MinecraftLayer(
        128,
        MinecraftLayerConfig(output_size=128, weight_cycles=129),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
        input_max=15,
    )
    with torch.no_grad():
        layer.weight.fill_(1)
    discrete = layer.discrete_weight()
    assert int((discrete > 0).sum(dim=1).max()) == 34
    assert int((discrete > 0).sum(dim=1).max()) * 15 == 510


def test_network_rejects_variable_physical_layer_widths() -> None:
    with pytest.raises(ValueError, match="same physical output width"):
        MinecraftNetwork(
            MinecraftNetworkConfig(
                input_size=16,
                layers=(
                    MinecraftLayerConfig(output_size=16, weight_cycles=17),
                    MinecraftLayerConfig(output_size=8, weight_cycles=9),
                ),
            )
        )


def test_generic_network_artifact_round_trip(tmp_path) -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=8,
            layers=(MinecraftLayerConfig(output_size=8, weight_cycles=9),),
        )
    ).project_()
    inputs = torch.randint(0, 2, (4, 8), dtype=torch.float32)
    expected = network(inputs, mode="exact")
    loaded = MinecraftNetwork.load(network.save(tmp_path / "network.pt"))
    assert torch.equal(expected, loaded(inputs, mode="exact"))


def test_network_timing_reports_streamed_ops_and_sequential_batches() -> None:
    network = MinecraftNetwork(
        MinecraftNetworkConfig(
            input_size=16,
            layers=(
                MinecraftLayerConfig(
                    output_size=16, weight_cycles=17, activation_steps=3
                ),
                MinecraftLayerConfig(
                    output_size=16, weight_cycles=17, activation_steps=2
                ),
                MinecraftLayerConfig(
                    output_size=16, weight_cycles=17, activation_steps=4
                ),
            ),
        )
    )
    timing = network.timing(batch_size=4)
    assert timing["first_result_redstone_ticks"] == 496
    assert timing["batch_tail_redstone_ticks"] == 1488
    assert timing["last_result_redstone_ticks"] == 1984
    assert timing["parallel_four_neuron_slices"] == 4
    assert timing["streamed_multiply_accumulates_per_second"] == 20
