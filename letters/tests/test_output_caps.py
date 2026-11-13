import pytest
import torch

from mcnn_letters.packed import PackedConfig, PackedNetwork, load_model
from mcnn_letters.packed.certificate import certificate


@pytest.mark.parametrize("score_cap", [1, 2, 3, 7, 15])
def test_small_non_power_of_two_caps_train_compile_and_roundtrip(tmp_path, score_cap):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    hidden_cap = 3
    hb = 2
    sb = score_cap.bit_length()
    cfg = PackedConfig(
        "capped",
        image=(12, 12),
        hidden=((16, hb),),
        classes=16,
        weight_bits=4,
        rail_mode="auto",
        learned_weight_scale=True,
        score_bits=sb,
        score_max=score_cap,
        score_step=2.0,
        decision_rt=20,
    )
    model = PackedNetwork(cfg)
    x = torch.randint(2, (32, 1, 12, 12)).float()
    model.calibrate(x)
    ste = model(x, mode="ste")
    ste.sum().backward()
    assert torch.isfinite(model.stages[0].weight.grad).all()
    exact = model(x, mode="exact")
    assert torch.equal(exact, ste.detach())
    compiled = model.compile()
    values = x
    for stage, cap in zip(compiled.stages, (hidden_cap, score_cap)):
        a = stage(values)
        b = stage(values, accelerated=True)
        assert torch.equal(a, b) and int(a.max()) <= cap and int(a.min()) >= 0
        assert torch.equal(stage.engine_forward(values), a)
        values = a.float()
    assert certificate(compiled)["valid"]
    assert torch.equal(exact, compiled.logits(x))
    path = tmp_path / "capped.pt"
    compiled.save(path, {"classes": list("0123456789ABCDEF")})
    loaded, _ = load_model(path)
    assert torch.equal(loaded(x), compiled(x))


def test_invalid_caps_rejected():
    with pytest.raises(ValueError):
        PackedConfig("bad", score_bits=2, score_max=4)
