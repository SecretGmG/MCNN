import torch

from mcnn.hex_model import HexClassifier, encode_display
from mcnn.minecraft_network import MinecraftLayer, MinecraftLayerConfig


def test_variable_activation_cap_changes_range_and_timing() -> None:
    layer = MinecraftLayer(
        8,
        MinecraftLayerConfig(output_size=8, shift_depth=0, activation_steps=3),
        initial_weight_std=0.0,
        surrogate_temperature=1.0,
    )
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.threshold.copy_(torch.tensor([[-1.0, 0.0, 1.0]]).expand(8, -1))
    output = layer(torch.ones(1, 8), mode="exact")
    assert output.max() == 3


def test_hex_display_encoding_uses_horizontal_band_temporal_slots() -> None:
    image = torch.zeros(1, 16, 16)
    image[0, 0, 0] = 1
    image[0, 4, 0] = 2
    image[0, 8, 0] = 3
    image[0, 12, 0] = 4
    image[0, 0, 1] = 5
    encoded = encode_display(image)
    assert encoded.shape == (1, 256)
    assert encoded[0, :8].tolist() == [1, 2, 3, 4, 5, 0, 0, 0]


def test_hex_classifier_has_exact_architecture_and_round_trips(tmp_path) -> None:
    model = HexClassifier().project_().eval()
    inputs = torch.randint(0, 2, (2, 16, 16), dtype=torch.float32)
    scores = model(inputs, mode="exact")
    assert scores.shape == (2, 16)
    assert scores.min() >= 0
    assert scores.max() <= 7
    assert [layer.diagonal_width for layer in model.network.layers] == [32, 24, 32]
    assert [layer.activation_steps for layer in model.network.layers] == [3, 3, 7]
    assert model.timing()["first_result_redstone_ticks"] == 824

    path = tmp_path / "hex.pt"
    model.save(path)
    restored = HexClassifier.load(path)
    assert torch.equal(scores, restored(inputs, mode="exact"))
