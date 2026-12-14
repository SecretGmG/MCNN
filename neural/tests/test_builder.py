import itertools
import json

import mcschematic
import pytest
import torch
from mcnn.minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)

from mcnn_neural.builder import (
    BinaryAffine,
    EncodeBits,
    Network,
    Signal,
    Ternary,
    ThresholdActivation,
)
from mcnn_neural.export import export_network, plan_export


def identity(name, width):
    return BinaryAffine(
        name,
        tuple(tuple(int(i == j) for j in range(width)) for i in range(width)),
        (0,) * width,
    )


def step(name, width):
    return ThresholdActivation(name, ((0,),) * width)


def ternary(name, width=4, cap=15, cycles=None, input_max=15):
    torch.manual_seed(1)
    native = MinecraftNetwork(
        MinecraftNetworkConfig(
            width,
            (MinecraftLayerConfig(width, cycles or width + 1, cap),),
            input_max=input_max,
        )
    )
    return Ternary(name, native)


def test_nonbinary_binary_input_is_an_error_and_encoder_is_explicit():
    graph = (
        Network(Signal(4))
        .add(identity("a", 4))
        .add(ThresholdActivation("activation", ((0, 1, 2),) * 4))
    )
    with pytest.raises(ValueError, match="binary engine requires binary inputs"):
        graph.add(identity("invalid", 4))
    graph.add(EncodeBits("bits", 2)).add(identity("b", 8)).add(step("output", 8))
    sections, boundaries, _ = plan_export(graph)
    assert len(sections) == 2 and len(boundaries) == 1
    assert boundaries[0]["adapters"][0]["kind"] == "encode_bits"
    assert sections[0].names == ["a", "activation"]
    assert sections[1].input_signal.width == 8
    for values in itertools.product((0, 1), repeat=4):
        assert graph.evaluate(list(values)) == [bit for v in values for bit in (v, 0)]


def test_binary_stages_fuse_and_build_both_activation_tails(tmp_path):
    graph = Network(Signal(4)).add(identity("a", 4)).add(step("a.act", 4))
    graph.add(EncodeBits("identity", 1)).add(identity("b", 4)).add(
        ThresholdActivation("b.act", ((0, 1, 2),) * 4)
    )
    sections, boundaries, elided = plan_export(graph)
    assert len(sections) == 1 and not boundaries and elided == ["identity"]
    assert len(sections[0].plans) == 2
    path = export_network(graph, tmp_path / "export")
    manifest = json.loads(path.read_text())
    assert manifest["internal_interfaces_complete"]
    data = json.loads((path.parent / manifest["parts"][0]["manifest"]).read_text())
    assert len(data["layers"]) == 2
    actual = mcschematic.MCSchematic(
        str(path.parent / manifest["parts"][0]["schematic"])
    )
    for layer in data["layers"]:
        for row in layer["neurons"]:
            for stage in row["stages"]:
                assert (
                    actual.getBlockStateAt(tuple(stage["constant"]))
                    == "minecraft:chiseled_bookshelf[facing=north]"
                )
    restored = Network.load(path.parent / "network.json")
    assert restored.evaluate([1, 0, 1, 0]) == [1, 0, 1, 0]


def test_mixed_engines_split_only_at_physical_boundary_and_ternary_fuses(tmp_path):
    graph = (
        Network(Signal(4))
        .add(identity("a", 4))
        .add(step("a.act", 4))
        .add(identity("b", 4))
        .add(step("b.act", 4))
    )
    graph.add(ternary("t1", input_max=1)).add(ternary("t2"))
    sections, boundaries, _ = plan_export(graph)
    assert [s.engine for s in sections] == ["binary", "ternary"]
    assert len(sections[0].plans) == 2 and len(sections[1].native.layers) == 2
    assert len(boundaries) == 1
    for values in itertools.product((0, 1), repeat=4):
        expected = graph.evaluate(list(values))
        assert (
            sections[1]
            .native(torch.tensor([values], dtype=torch.float32), mode="exact")[0]
            .long()
            .tolist()
            == expected
        )
    manifest = json.loads(export_network(graph, tmp_path / "mixed").read_text())
    assert len(manifest["parts"]) == 2
    assert (tmp_path / "mixed" / manifest["parts"][1]["schematic"]).exists()
    restored = Network.load(tmp_path / "mixed/network.json")
    assert restored.evaluate([1, 0, 1, 0]) == graph.evaluate([1, 0, 1, 0])


def test_nonbinary_ternary_output_requires_explicit_encoder_for_binary():
    graph = Network(Signal(4, 15, "hex")).add(ternary("t"))
    with pytest.raises(ValueError, match="binary engine requires binary inputs"):
        graph.add(identity("bad", 4))
    graph.add(EncodeBits("bits", 4)).add(identity("b", 16)).add(step("out", 16))
    sections, boundaries, _ = plan_export(graph)
    assert len(sections) == 2 and boundaries[0]["adapters"][0]["bits"] == 4


def test_sparse_ternary_sections_split_when_rephasing_would_change_weights():
    first = ternary("t1", 8, cycles=1)
    second = ternary("t2", 8, cycles=1)
    with torch.no_grad():
        first.network.layers[0].weight.fill_(1)
        second.network.layers[0].weight.fill_(1)
    sections, boundaries, _ = plan_export(
        Network(Signal(8, 15, "hex")).add(first).add(second)
    )
    assert len(sections) == 2 and "sparse" in boundaries[0]["reason"]


def test_invalid_export_creates_no_partial_files(tmp_path):
    graph = (
        Network(Signal(1)).add(BinaryAffine("bad", ((-16,),), (0,))).add(step("out", 1))
    )
    with pytest.raises(ValueError):
        export_network(graph, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_binary_complement_encoder_is_folded_when_real_coefficients_fit():
    graph = Network(Signal(2)).add(identity("first", 2)).add(step("first.act", 2))
    graph.add(EncodeBits("complements", 1, True))
    graph.add(BinaryAffine("second", ((2, 1, 3, 1), (-1, 1, 1, -1)), (0, 0)))
    graph.add(ThresholdActivation("last", ((0, 2, 5), (0, 2, 5))))
    sections, boundaries, _ = plan_export(graph)
    assert len(sections) == 1 and not boundaries
    assert sections[0].lowerings[0]["module"] == "complements"
    from mcnn_binary.activation_export import trace_threshold_plan

    for inputs in itertools.product((0, 1), repeat=2):
        assert trace_threshold_plan(sections[0].plans[1], list(inputs))[
            "outputs"
        ] == graph.evaluate(list(inputs))


def test_binary_complement_fold_does_not_bypass_hardware_bounds():
    graph = Network(Signal(2)).add(identity("first", 2)).add(step("first.act", 2))
    graph.add(EncodeBits("complements", 1, True)).add(
        BinaryAffine("second", ((0, 20, 0, 0),), (0,))
    ).add(step("last", 1))
    sections, boundaries, _ = plan_export(graph)
    assert len(sections) == 2 and len(boundaries) == 1
    assert not sections[0].lowerings


def test_large_logical_activation_rejected_before_any_export_files(tmp_path):
    graph = (
        Network(Signal(1))
        .add(identity("a", 1))
        .add(ThresholdActivation("large", (tuple(range(16)),)))
    )
    assert graph.evaluate([1]) == [1]
    with pytest.raises(ValueError, match="1..15"):
        export_network(graph, tmp_path / "unsupported")
    assert not (tmp_path / "unsupported").exists()


def test_complement_fold_is_tried_before_rejecting_virtual_row_weights():
    graph = Network(Signal(1)).add(identity("first", 1)).add(step("first.act", 1))
    graph.add(EncodeBits("complements", 1, True))
    graph.add(BinaryAffine("second", ((-16, -17),), (0,)))
    graph.add(ThresholdActivation("last", ((-17, -16, 0),)))
    sections, boundaries, _ = plan_export(graph)
    assert len(sections) == 1 and not boundaries
    from mcnn_binary.activation_export import trace_threshold_plan

    for bit in (0, 1):
        assert trace_threshold_plan(sections[0].plans[1], [bit])[
            "outputs"
        ] == graph.evaluate([bit])


def test_monotonic_name_supports_nonuniform_thresholds_and_old_serialization():
    from mcnn_neural import MonotonicActivation

    assert ThresholdActivation is MonotonicActivation
    graph = Network(Signal(1)).add(BinaryAffine("sum", ((9,),), (0,)))
    graph.add(MonotonicActivation("activation", ((0, 2, 8, 12),)))
    assert graph.evaluate([0]) == [0]
    assert graph.evaluate([1]) == [3]
    data = graph.to_dict()
    assert data["modules"][-1]["kind"] == "monotonic_activation"
    assert Network.from_dict(data).evaluate([1]) == [3]
    data["modules"][-1]["kind"] = "threshold_activation"
    assert Network.from_dict(data).evaluate([1]) == [3]
