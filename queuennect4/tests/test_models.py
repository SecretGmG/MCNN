import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mcnn_binary")

from mcnn_queuennect4.game import Board
from mcnn_queuennect4.learning_data import generate, position_key
from mcnn_queuennect4.models import REGISTRY, create, load
from mcnn_queuennect4.models.components import WindowNetwork
from mcnn_queuennect4.training import TrainConfig, train_all

NAMES = list(REGISTRY)


@pytest.fixture(scope="module")
def observations():
    torch.set_num_threads(1)
    board = Board()
    rows = []
    rng = random.Random(12)
    for _ in range(12):
        rows.append(board.observation())
        board = board.play(rng.choice(board.legal_moves()))
        if board.outcome is not None:
            board = Board()
    return torch.tensor(rows, dtype=torch.float32)


@pytest.mark.parametrize("name", NAMES)
def test_all_models_exact_shapes_roundtrip_gradients_and_capacity(
    name, observations, tmp_path
):
    torch.manual_seed(7)
    model = create(name)
    with torch.no_grad():
        scores = model(observations, mode="exact")
        assert scores.shape == (12, 7)
        assert torch.equal(scores, scores.round())
        assert (scores >= 0).all() and (scores <= REGISTRY[name][0].output_max).all()
        assert torch.equal(scores[:1], model(observations[:1], mode="exact"))
        assert torch.equal(scores, model(observations, mode="ste"))
    restored, _ = load(model.save(tmp_path / "model.pt"))
    assert torch.equal(scores, restored(observations, mode="exact"))
    model(observations, mode="ste").sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    model.constrain_()
    assert model.physicality()["valid"]
    assert (
        model.timing()["total_rt"] == dict(zip(NAMES, [224, 216, 296, 248, 284]))[name]
    )
    with pytest.raises(ValueError):
        model(torch.zeros(2, 42))


def test_window_sharing_and_locations(observations):
    block = WindowNetwork(2, (2, 7), 8, 4)
    images = observations.reshape(-1, 2, 6, 7)
    result = block(images)
    assert result.shape == (12, 4, 5, 1)
    for window in range(5):
        direct = block.network(images[:, :, window : window + 2, :].reshape(-1, 28))
        assert torch.equal(result[:, :, window, 0], direct)
    first = create("stacked_binary")
    a = first.first(images)
    b = first.second(a)
    assert a.shape == (12, 4, 5, 6)
    assert b.shape == (12, 4, 3, 4)


def test_game_disjoint_and_reflection_disjoint_data_and_short_training(tmp_path):
    data = generate(tmp_path / "data.pt", games=20, budget=100)
    keys = {}
    games = {}
    for name, split in data["splits"].items():
        keys[name] = {
            min(
                tuple(r.tolist()), tuple(r.reshape(2, 6, 7).flip(-1).flatten().tolist())
            )
            for r in split["observations"]
        }
        games[name] = set(split["game_ids"].tolist())
        assert torch.allclose(
            split["targets"].sum(1), torch.ones(len(split["targets"]))
        )
        assert not ((split["targets"] > 0) & ~split["legal"]).any()
    for a, b in [("train", "validation"), ("train", "test"), ("test", "validation")]:
        assert not keys[a] & keys[b]
        assert not games[a] & games[b]
    assert position_key("x|-|o|-|-|-|-", 1) == position_key("-|-|-|-|o|-|x", 1)
    summary = train_all(
        tmp_path / "data.pt",
        tmp_path / "models",
        NAMES,
        [4],
        TrainConfig(steps=4, batch_size=8, validation_every=2),
    )
    assert len(summary["runs"]) == 5
    for checkpoint in summary["selected"].values():
        model, _ = load(tmp_path / "models" / checkpoint)
        assert model.physicality()["valid"]
