import itertools

import pytest
import torch
from mcnn_neural import BinaryStack

from mcnn_letters.packed import CompiledNetwork, PackedConfig, PackedNetwork

torch.set_num_threads(1)


@pytest.mark.parametrize(
    "config",
    [
        PackedConfig("dense", image=(4, 4), hidden=((8, 3), (4, 4)), classes=3),
        PackedConfig(
            "one_bit",
            image=(4, 4),
            hidden=((8, 1),),
            classes=3,
            weight_bits=4,
            rail_mode="auto",
        ),
        PackedConfig(
            "lsq",
            image=(4, 4),
            hidden=((8, 3), (4, 3)),
            classes=3,
            weight_bits=3,
            rail_mode="auto",
            learned_weight_scale=True,
        ),
        PackedConfig(
            "direct",
            image=(4, 4),
            hidden=((8, 2), (4, 2)),
            classes=3,
            weight_bits=4,
            rail_mode="auto",
        ),
        PackedConfig(
            "two_conv",
            image=(10, 10),
            conv=((3, 3, 2, 4, 3), (2, 2, 1, 3, 2)),
            hidden=((5, 4),),
            classes=3,
        ),
        PackedConfig(
            "conv", image=(8, 8), conv=((3, 3, 2, 4, 4),), hidden=((8, 3),), classes=3
        ),
    ],
)
def test_training_compilation_and_physical_bitplanes(config, tmp_path):
    torch.manual_seed(1)
    model = PackedNetwork(config)
    x = torch.randint(2, (16, 1, *config.image)).float()
    model.calibrate(x)
    exact = model(x, "exact")
    ste = model(x, "ste", 1)
    assert torch.equal(exact, ste)
    ste.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    compiled = model.compile()
    assert torch.equal(compiled.logits(x), exact)
    assert torch.equal(compiled(x, mode="accelerated"), compiled(x))
    assert compiled.physicality()["valid"]
    values = x.long()
    for stage in compiled.stages:
        reference = stage(values)
        engine = stage.engine_forward(values)
        assert torch.equal(reference, engine)
        if stage.layout["final"]:
            assert torch.equal(reference, stage.engine_forward(values, score_bits=True))
        # Also invoke the actual existing binary engine on its legal rows.
        if not stage.layout["kernel"]:
            z = values.flatten(1).long()
            bits = stage.layout["input_bits"]
            b = ((z[:, :, None] >> torch.arange(bits)) & 1).flatten(1)
            dual = (
                torch.stack((b, 1 - b), -1).flatten(1)
                if stage.layout.get("dual_rails", True)
                else b
            )
            weights, bias, negative, lanes = stage.binary_engine()
            stack = BinaryStack((len(weights[0]), len(weights)), 15)
            with torch.no_grad():
                stack.core.layers[0].weight.copy_(weights.double())
                stack.core.layers[0].bias.copy_(bias.double())
            raw = stack.preactivation(dual.double())
            assert torch.equal(
                raw,
                (z @ stage.weight.long().T + negative).repeat_interleave(lanes, dim=1),
            )
            assert stack.physicality()["valid"]
        values = reference
    compiled.save(tmp_path / "integer.pt", {"classes": ["A", "B", "C"]})
    restored, metadata = CompiledNetwork.load(tmp_path / "integer.pt")
    assert torch.equal(restored(x), compiled(x))
    assert metadata["classes"][0] == "A"


def test_signed_binary_expansion_exhaustive():
    model = PackedNetwork(
        PackedConfig("toy", image=(1, 3), hidden=((3, 2),), classes=2, score_bits=8)
    )
    with torch.no_grad():
        model.stages[0].weight.copy_(
            torch.tensor([[0.3, -0.2, 0.1], [-0.1, 0.5, -0.4], [0.2, 0.3, -0.5]])
        )
    compiled = model.compile()
    x = torch.tensor(list(itertools.product((0, 1), repeat=3))).reshape(-1, 1, 1, 3)
    for stage in compiled.stages:
        a = stage(x)
        b = stage.engine_forward(x)
        assert torch.equal(a, b)
        x = a


def test_binary_input_timing_charges_all_rails():
    config = PackedConfig("wide", conv=((16, 16, 12, 32, 4),), hidden=((128, 4),))
    t = config.timing()
    assert [s["physical_binary_inputs"] for s in t["stages"]] == [512, 1024, 1024]
    assert t["cold_seconds"] == pytest.approx(267.6)
    assert t["under_300_seconds"]
    bad = PackedConfig("too_wide", hidden=((256, 4), (128, 4)))
    assert not bad.timing()["under_300_seconds"]


def test_pooling_exact_integer_compilation_and_gradients(tmp_path):
    config = PackedConfig(
        "pool-toy",
        image=(8, 8),
        conv=((3, 3, 1, 4, 2, 1), (3, 3, 1, 3, 3, 1)),
        conv_replicas=(0, 0),
        pool_after=((0, "max", 2, 2, 2), (1, "mean", 0, 1, 3)),
        hidden=(),
        classes=3,
    )
    torch.manual_seed(4)
    model = PackedNetwork(config)
    x = torch.randint(2, (16, 1, 8, 8)).float()
    model.calibrate(x)
    exact = model(x, "exact")
    ste = model(x, "ste", 1)
    assert torch.equal(exact, ste)
    ste.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    compiled = model.compile()
    assert torch.equal(compiled.logits(x), exact)
    assert torch.equal(compiled(x, mode="accelerated"), compiled(x))
    assert compiled.physicality()["valid"]
    values = x.long()
    from mcnn_letters.packed.certificate import audit_native

    for index, stage in enumerate(compiled.stages):
        assert (
            stage.binary_engine()[0].shape[1]
            == compiled.timing()["stages"][index]["physical_binary_inputs"]
        )
        assert torch.equal(stage(values), stage.engine_forward(values))
        assert audit_native(stage, values)["native_binary_engine_match"]
        values = stage(values)
    compiled.save(tmp_path / "pool.pt")
    loaded, _ = CompiledNetwork.load(tmp_path / "pool.pt")
    assert torch.equal(loaded(x), compiled(x))


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_max_pool_all_possible_input_tuples(bits):
    from mcnn_letters.packed.pool import CompiledPool

    stage = CompiledPool(
        {
            "kind": "pool",
            "pool": "max",
            "dual_rails": False,
            "positive_padding": True,
            "kernel": (2, 2),
            "stride": 2,
            "inputs": 4,
            "outputs": 1,
            "input_bits": bits,
            "output_bits": bits,
            "final": False,
        }
    )
    x = torch.tensor(list(itertools.product(range(2**bits), repeat=4))).reshape(
        -1, 1, 2, 2
    )
    assert torch.equal(stage(x), stage.engine_forward(x))
    assert torch.equal(stage(x).flatten(), x.flatten(1).amax(1))


def test_packed_training_resume_is_identical(tmp_path, monkeypatch):
    from mcnn_letters.packed import training

    generator = torch.Generator().manual_seed(90)
    data = {"format": "mcnn.letters.data.v1", "classes": ["A", "B", "C"], "splits": {}}
    for split, n in [("train", 32), ("validation", 12), ("test", 12)]:
        data["splits"][split] = {
            "images": torch.randint(
                2, (n, 1, 4, 4), generator=generator, dtype=torch.uint8
            ),
            "labels": torch.randint(3, (n,), generator=generator),
        }
    path = tmp_path / "data.pt"
    torch.save(data, path)
    arch = PackedConfig(
        "resume-toy",
        image=(4, 4),
        hidden=((8, 3),),
        classes=3,
        weight_bits=3,
        rail_mode="auto",
        learned_weight_scale=True,
    )
    config = training.PackedTrainConfig(
        steps=8,
        batch_size=8,
        validation_every=2,
        checkpoint_every=2,
        augmentation=False,
    )
    training.train(arch, path, tmp_path / "full", config)
    original = training.atomic_torch_save

    def interrupted(value, path):
        original(value, path)
        if path.name == "last.pt" and value["step"] == 4:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(training, "atomic_torch_save", interrupted)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        training.train(arch, path, tmp_path / "resumed", config)
    monkeypatch.setattr(training, "atomic_torch_save", original)
    training.train(arch, path, tmp_path / "resumed", config)
    full = torch.load(tmp_path / "full" / "last.pt", weights_only=True)
    resumed = torch.load(tmp_path / "resumed" / "last.pt", weights_only=True)
    assert full["history"] == resumed["history"]
    assert torch.equal(full["generator"], resumed["generator"])
    assert all(torch.equal(v, resumed["model"][k]) for k, v in full["model"].items())
    from mcnn_letters.packed.certificate import certificate

    selected, _ = CompiledNetwork.load(tmp_path / "resumed" / "best.pt")
    assert certificate(selected)["valid"]


def test_replication_optimization_preserves_model():
    from mcnn_letters.packed.replication import minimize_replicas

    config = PackedConfig(
        "replicated",
        image=(8, 8),
        conv=((3, 3, 1, 4, 2),),
        conv_replicas=(0,),
        hidden=((8, 2),),
        classes=3,
        weight_bits=4,
        rail_mode="auto",
    )
    model = PackedNetwork(config).compile()
    minimum = model.timing()["total_rt"] - config.decision_rt
    reduced, report = minimize_replicas(model, minimum + 20)
    assert 1 <= report["convolution_replicas"][0] < 36
    assert reduced.timing()["total_rt"] - config.decision_rt <= minimum + 20
    x = torch.randint(2, (16, 1, 8, 8))
    assert torch.equal(reduced(x), model(x))


def test_finer_scores_preserve_hidden_computation_and_timing():
    from dataclasses import replace

    config = PackedConfig("precision", image=(4, 4), hidden=((8, 3),), classes=3)
    trained = PackedNetwork(config)
    finer = PackedNetwork(replace(config, score_step=1 / 64))
    finer.load_state_dict(trained.state_dict())
    old = trained.compile()
    new = finer.compile()
    assert old.timing()["total_rt"] == new.timing()["total_rt"]
    assert torch.equal(old.stages[0].thresholds, new.stages[0].thresholds)
    assert all(
        torch.equal(a.weight, b.weight)
        for a, b in zip(old.stages, new.stages, strict=True)
    )
    x = torch.randint(2, (128, 1, 4, 4))
    assert bool(((old.logits(x) - new.logits(x)).abs() <= (1 / 16 + 1 / 64) / 2).all())


def test_low_resolution_threshold_is_serialized_and_controls_ink():
    from mcnn_letters.packed import preprocess

    image = torch.zeros(1, 1, 28, 28)
    image[0, 0, 0, 0] = 1
    one = preprocess(image, (14, 14), 0.2)
    two = preprocess(image, (14, 14), 0.35)
    assert one[0, 0, 0, 0] == 1 and two[0, 0, 0, 0] == 0
    assert bool(((one == 0) | (one == 1)).all())
    config = PackedConfig("small", image=(14, 14), input_threshold=0.2)
    assert PackedConfig.from_dict(config.to_dict()) == config
    legacy = config.to_dict()
    legacy.pop("input_threshold")
    assert PackedConfig.from_dict(legacy).input_threshold == 0.25


def test_validation_ties_match_the_app_and_preserve_tie_averaged_diagnostic():
    from mcnn_letters.packed.training import metrics_from_scores

    scores = torch.tensor([[5, 5, 0], [0, 2, 2]])
    result = metrics_from_scores(scores, torch.tensor([0, 1]), (4, 1.0, 8))
    assert result["accuracy"] == 1.0
    assert result["tie_averaged_accuracy"] == 0.5
    assert result["unique_best_fraction"] == 0.0
