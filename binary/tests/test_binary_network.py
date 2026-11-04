import copy
import importlib.util
import itertools
import sys
from pathlib import Path

import pytest
import torch

from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig
from mcnn_binary.debug import build_debug_network
from mcnn_binary.portable import (
    infer,
    load_portable_model,
    portable_model,
    save_portable_model,
    validate,
)
from scripts.build_debug_network import build


def legacy_class():
    path = Path(__file__).parents[1] / "reference/model_legacy.py"
    spec = importlib.util.spec_from_file_location("legacy_binary_model", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MCNNModel


def test_legacy_parity_for_random_integer_models_and_import():
    generator = torch.Generator().manual_seed(97)
    Legacy = legacy_class()
    for activation in ("binary_step", "bounded_integer"):
        for _ in range(8):
            old = Legacy([3, 7, 4], output_activation=activation, bias_min=-15)
            with torch.no_grad():
                for weight in old.weights:
                    weight.copy_(
                        torch.randint(-15, 16, weight.shape, generator=generator)
                    )
                for bias in old.biases:
                    bias.copy_(torch.randint(-15, 16, bias.shape, generator=generator))
            new = BinaryNetwork.from_legacy_state(old.artifact_state())
            inputs = torch.randint(0, 16, (64, 3), generator=generator).float()
            expected = old(inputs, mode="exact")
            assert torch.equal(new(inputs, mode="exact"), expected)
            assert torch.equal(new(inputs, mode="ste"), expected)
            model = portable_model(new)
            assert [
                infer(model, row) for row in inputs.int().tolist()
            ] == expected.int().tolist()


def test_quantization_and_legacy_gradients_match():
    old = legacy_class()([2, 3, 2], bias_min=0)
    new = BinaryNetwork(
        BinaryNetworkConfig(
            2,
            (BinaryLayerConfig(3), BinaryLayerConfig(2, activation="bounded_integer")),
            bias_min=0,
        )
    )
    with torch.no_grad():
        for index, layer in enumerate(new.layers):
            layer.weight.copy_(old.weights[index])
            layer.bias.copy_(old.biases[index])
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [15.0, 15.0]])
    assert torch.equal(old(inputs), new(inputs))
    old(inputs).sum().backward()
    new(inputs).sum().backward()
    for index, layer in enumerate(new.layers):
        assert torch.equal(layer.weight.grad, old.weights[index].grad)
        assert torch.equal(layer.bias.grad, old.biases[index].grad)


def test_strict_step_and_rounding_boundaries():
    network = BinaryNetwork(
        BinaryNetworkConfig(1, (BinaryLayerConfig(3),), bias_min=-15)
    )
    with torch.no_grad():
        network.layers[0].weight.copy_(torch.tensor([[0.5], [1.5], [-1.5]]))
        network.layers[0].bias.copy_(torch.tensor([0.0, -2.0, 2.0]))
    assert network(torch.tensor([[1.0], [2.0]]), mode="exact").tolist() == [
        [0, 0, 0],
        [0, 1, 0],
    ]


def test_exact_accumulation_avoids_float32_cancellation():
    network = BinaryNetwork(
        BinaryNetworkConfig(3, (BinaryLayerConfig(1),), input_max=2**24, bias_min=-15)
    )
    with torch.no_grad():
        network.layers[0].weight.copy_(torch.tensor([[1.0, 1.0, -1.0]]))
        network.layers[0].bias.zero_()
    assert network(torch.tensor([[2**24, 1, 2**24]]), mode="exact").item() == 1


def test_debug_truth_table_and_clipping():
    network = build_debug_network()
    model = portable_model(network)
    for x, y, distractor in itertools.product((0, 1), repeat=3):
        xor, both, either, neither = x ^ y, x & y, x | y, int(not (x or y))
        expected = [
            8 * xor + 4 * both + 2 * either + neither,
            min(15, 15 * (xor + both + either)),
            max(0, min(15, 2 - 15 * xor + 15 * neither)),
        ]
        inputs = torch.tensor([[x, y, distractor]], dtype=torch.float32)
        assert network(inputs, mode="exact").int().tolist() == [expected]
        assert network(inputs, mode="ste").int().tolist() == [expected]
        assert infer(model, [x, y, distractor]) == expected


def test_sigmoid_surrogate_has_exact_forward_and_finite_gradients():
    c = BinaryNetworkConfig(
        1, (BinaryLayerConfig(1),), bias_min=-15, surrogate_temperature=2
    )
    network = BinaryNetwork(c)
    with torch.no_grad():
        network.layers[0].weight.fill_(1)
        network.layers[0].bias.zero_()
    inputs = torch.tensor([[0.0], [1.0]])
    assert torch.equal(network(inputs, mode="ste"), network(inputs, mode="exact"))
    network(inputs).sum().backward()
    assert torch.isfinite(network.layers[0].bias.grad).all()
    assert network.layers[0].bias.grad.item() > 0
    relaxed = network(inputs, mode="relaxed")
    assert ((relaxed > 0) & (relaxed < 1)).all()


def test_roundtrips_and_debug_artifacts(tmp_path):
    network = build_debug_network()
    checkpoint = network.save(tmp_path / "model.pt")
    loaded = BinaryNetwork.load(checkpoint)
    json_path = save_portable_model(network, tmp_path / "model.json")
    assert load_portable_model(json_path) == portable_model(network)
    inputs = torch.tensor(list(itertools.product((0.0, 1.0), repeat=3)))
    assert torch.equal(loaded(inputs, mode="exact"), network(inputs, mode="exact"))
    build(tmp_path / "debug")
    assert len((tmp_path / "debug/truth-table.csv").read_text().splitlines()) == 9
    assert (tmp_path / "debug/traces.json").is_file()


@pytest.mark.parametrize(
    "values", [[[0.5, 0, 0]], [[-1.0, 0, 0]], [[float("nan"), 0, 0]], [[2.0, 0, 0]]]
)
def test_invalid_inputs(values):
    with pytest.raises(ValueError):
        build_debug_network()(torch.tensor(values), mode="exact")


def test_invalid_configs_and_artifacts():
    for kwargs in (
        {"input_size": 0},
        {"surrogate_temperature": 0},
        {"weight_min": 16},
        {"bias_min": 0.5},
    ):
        params = {"input_size": 1, "layers": (BinaryLayerConfig(1),)} | kwargs
        with pytest.raises(ValueError):
            BinaryNetworkConfig(**params)
    with pytest.raises(ValueError):
        BinaryLayerConfig(1, activation="unknown")
    network = build_debug_network()
    with pytest.raises(ValueError):
        network(torch.zeros(1, 3), mode="unknown")
    for mutate in (
        lambda m: m.update(format="mcnn.portable.v1"),
        lambda m: m["layers"][0]["weights"][0].append(0),
        lambda m: m["layers"][0]["weights"][0].__setitem__(0, 16),
        lambda m: m["layers"][0]["bias"].__setitem__(0, -16),
    ):
        model = copy.deepcopy(portable_model(network))
        mutate(model)
        with pytest.raises(ValueError):
            validate(model)
