import torch

from mcnn_letters.packed import PackedConfig, PackedNetwork, load_model
from mcnn_letters.packed.certificate import certificate
from mcnn_letters.packed.training import load_teacher
from mcnn_letters.raster_teacher import RasterTeacher


def test_learned_nonuniform_thresholds_compile_with_identical_integer_outputs(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = PackedConfig(
        "nonuniform",
        image=(12, 12),
        hidden=((64, 2),),
        classes=16,
        weight_bits=4,
        rail_mode="auto",
        learned_weight_scale=True,
        learned_activation_thresholds=True,
    )
    model = PackedNetwork(config)
    x = torch.randint(2, (32, 1, 12, 12)).float()
    model.calibrate(x)
    with torch.no_grad():
        model.stages[0].activation_offsets.normal_(std=0.7)
    exact = model(x, mode="exact")
    ste = model(x, mode="ste")
    assert torch.equal(exact, ste.detach())
    loss = torch.nn.functional.cross_entropy(ste, torch.arange(32) % 16)
    loss.backward()
    assert torch.isfinite(model.stages[0].activation_offsets.grad).all()
    assert model.stages[0].activation_offsets.grad.abs().sum() > 0
    compiled = model.compile()
    assert certificate(compiled)["valid"]
    assert torch.equal(compiled(x), compiled(x, mode="accelerated"))
    assert torch.equal(exact, (compiled(x) - 2048) * config.score_step)
    path = tmp_path / "compiled.pt"
    compiled.save(path, {"classes": list("0123456789ABCDEF")})
    restored, _ = load_model(path)
    assert torch.equal(restored(x), compiled(x))
    assert config.timing()["cold_seconds"] == 36.4


def test_raster_teacher_loader_uses_binary_inputs_and_freezes_parameters(tmp_path):
    teacher = RasterTeacher()
    path = tmp_path / "teacher.pt"
    torch.save(
        {
            "format": "mcnn.raster_teacher.v1",
            "model": teacher.state_dict(),
            "shape": [12, 12],
            "classes": list("0123456789ABCDEF"),
        },
        path,
    )
    restored, classes = load_teacher(path)
    teacher.eval()
    x = torch.randint(2, (8, 1, 12, 12)).float()
    assert classes == list("0123456789ABCDEF")
    assert torch.equal(restored(x), teacher(x))
    assert not restored.training and not any(
        p.requires_grad for p in restored.parameters()
    )


def test_monotonic_warm_start_preserves_both_layers_and_trains_final_thresholds():
    from dataclasses import replace

    from mcnn_neural import MonotonicActivation

    from mcnn_letters.packed.builder import network_from_packed
    from mcnn_letters.packed.training import load_warm_start

    torch.manual_seed(17)
    config = PackedConfig(
        "warm-start",
        rail_mode="auto",
        image=(4, 4),
        hidden=((4, 2),),
        classes=3,
        weight_bits=4,
        learned_weight_scale=True,
        score_bits=4,
        score_step=0.25,
        score_max=15,
    )
    old = PackedNetwork(config)
    x = torch.randint(2, (40, 1, 4, 4)).float()
    old.calibrate(x)
    flexible = PackedNetwork(
        replace(
            config,
            learned_activation_thresholds=True,
            learned_score_thresholds=True,
        )
    )
    load_warm_start(
        flexible, {"architecture": config.to_dict(), "model": old.state_dict()}
    )
    assert torch.equal(old(x, mode="exact"), flexible(x, mode="exact"))
    assert all(
        torch.equal(a.thresholds, b.thresholds)
        for a, b in zip(old.compile().stages, flexible.compile().stages, strict=True)
    )
    logits = flexible(x, mode="ste")
    torch.nn.functional.cross_entropy(logits, torch.arange(len(x)) % 3).backward()
    for stage in flexible.stages:
        assert torch.isfinite(stage.activation_offsets.grad).all()
        assert stage.activation_offsets.grad.abs().sum() > 0
    with torch.no_grad():
        for stage in flexible.stages:
            stage.activation_offsets.normal_(std=0.8)
    compiled = flexible.compile()
    graph = network_from_packed(compiled)
    assert sum(isinstance(m, MonotonicActivation) for m in graph.modules) == 2
    assert torch.equal(flexible(x, mode="exact"), flexible(x, mode="ste").detach())
    assert torch.equal(
        torch.tensor([graph.evaluate(row.flatten().int().tolist()) for row in x]),
        compiled(x),
    )
    assert certificate(compiled)["valid"]
