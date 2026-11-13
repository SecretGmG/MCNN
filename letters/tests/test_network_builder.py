import torch
from mcnn_neural.export import export_network, plan_export

from mcnn_letters.packed import PackedConfig, PackedNetwork
from mcnn_letters.packed.builder import network_from_packed


def test_complete_dense_classifier_graph_matches_integer_model_and_exports_both_parts(
    tmp_path,
):
    torch.set_num_threads(1)
    for bits in (1, 2, 4):
        torch.manual_seed(10)
        config = PackedConfig(
            "builder",
            image=(12, 12),
            hidden=((8, bits),),
            classes=4,
            weight_bits=4,
            rail_mode="auto",
            learned_weight_scale=True,
            score_bits=4,
            score_max=15,
            score_step=1.0,
        )
        source = PackedNetwork(config)
        pixels = torch.randint(2, (16, 1, 12, 12)).float()
        source.calibrate(pixels)
        model = source.compile()
        graph = network_from_packed(model, ["A", "B", "C", "D"])
        assert graph.metadata == {"image": [12, 12], "classes": ["A", "B", "C", "D"]}
        for image, expected in zip(pixels, model(pixels), strict=True):
            assert graph.evaluate(image.flatten().int().tolist()) == expected.tolist()
        sections, boundaries, _ = plan_export(graph)
        assert len(sections) == (1 if bits == 1 else 2)
        assert len(boundaries) == (0 if bits == 1 else 1)
        if bits == 2:
            export_network(graph, tmp_path / "whole-model")
            assert (tmp_path / "whole-model/part-00-binary.schem").exists()
            assert (tmp_path / "whole-model/part-01-binary.schem").exists()
            assert len(sections[0].plans[0].rows[0].subtractions) == 3
            assert len(sections[1].plans[0].rows[0].subtractions) == 15


def test_binary_hidden_classifier_exports_one_connected_schematic(tmp_path):
    import json

    from mcnn_neural import EncodeBits, MonotonicActivation

    torch.manual_seed(64)
    config = PackedConfig(
        "binary-hidden",
        image=(12, 12),
        hidden=((64, 1),),
        classes=16,
        weight_bits=4,
        rail_mode="auto",
        learned_weight_scale=True,
        learned_activation_thresholds=True,
        learned_score_thresholds=True,
        score_bits=4,
        score_max=15,
        score_step=1.0,
    )
    source = PackedNetwork(config)
    pixels = torch.randint(2, (24, 1, 12, 12)).float()
    source.calibrate(pixels)
    with torch.no_grad():
        source.stages[0].activation_offsets.normal_(std=0.2)
        source.stages[1].activation_offsets.normal_(std=0.4)
    compiled = source.compile()
    hidden = compiled.stages[0](pixels)
    assert bool(((hidden == 0) | (hidden == 1)).all())
    graph = network_from_packed(compiled)
    assert not any(isinstance(m, EncodeBits) for m in graph.modules)
    activations = [m for m in graph.modules if isinstance(m, MonotonicActivation)]
    assert all(len(row) == 1 for row in activations[0].thresholds)
    assert all(len(row) == 15 for row in activations[1].thresholds)
    manifest_path = export_network(graph, tmp_path / "binary-hidden")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["internal_interfaces_complete"]
    assert manifest["boundaries"] == []
    assert len(manifest["parts"]) == 1
    section = json.loads((manifest_path.parent / "part-00-binary.json").read_text())
    assert len(section["layers"]) == 2
    assert "routed internally" in section["layers"][0]["readout"]
    for x, y in zip(pixels, compiled(pixels), strict=True):
        assert graph.evaluate(x.flatten().int().tolist()) == y.tolist()
