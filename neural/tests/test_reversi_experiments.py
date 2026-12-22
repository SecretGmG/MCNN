"""Regressions for compressed-array retention and aggregate experiment limits."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "experiments/reversi"


def module(name):
    spec = importlib.util.spec_from_file_location(
        "reversi_" + name, ROOT / (name + ".py")
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_seed_decompresses_each_array_once_and_copies_only_selected_rows(
    tmp_path, monkeypatch
):
    data = module("data")
    x = np.eye(72, dtype=np.uint8)[:32]
    path = tmp_path / "data.npz"
    np.savez_compressed(path, x=x, split=np.arange(32) % 3, game_id=np.arange(32))
    original = np.load
    reads = []

    class Counted:
        def __enter__(self):
            self.source = original(path)
            return self

        def __exit__(self, *args):
            self.source.close()

        def __getitem__(self, key):
            reads.append(key)
            return self.source[key]

    monkeypatch.setattr(data.np, "load", lambda _: Counted())
    allkeys, protected, training = data.training_seed(path)
    assert reads == ["x", "split", "game_id"]
    assert len(allkeys) == 32 and len(training) == 11 and len(protected) == 21
    for row, _, _ in training.values():
        assert row.shape == (72,) and row.flags.owndata
        assert row.nbytes == 72


@pytest.mark.parametrize("limit", [0, 17, float("inf"), float("nan")])
def test_launcher_refuses_invalid_memory_budgets(limit):
    with pytest.raises(ValueError):
        module("limited").command(["true"], limit)


def test_launcher_uses_one_aggregate_unit_and_disables_swap():
    argv = module("limited").command(["python", "train.py"])
    assert "--unit=mcnn_reversi_refinement" in argv
    assert "MemoryMax=12000000000" in argv
    assert "MemorySwapMax=0" in argv
    assert "OOMPolicy=kill" in argv
    assert argv[-2:] == ["python", "train.py"]


def test_d4_tying_survives_hard_integer_export():
    import torch
    from mcnn_binary.v2.stack import plan_stack
    from mcnn_neural.search.policy_value import RawPolicyValue
    from mcnn_neural.sharpening import SharpenedNetwork

    torch.manual_seed(721)
    model = SharpenedNetwork(plan_stack((32, 16, 20), output_max=1), raw_output=True)
    projection = module("equivariance").D4Projection(model, 4)
    projection.project()
    head = model.layers[-1]
    offset = float((head.raw_parameters()[1] - head.bias)[0].detach())
    graph = model.to_network(
        "symmetric",
        {
            "readout": "raw",
            "policy_outputs": 17,
            "value_index": 17,
            "value_offset": offset,
        },
        output_width=18,
    )
    adapter = RawPolicyValue(graph, lambda x: x)
    x = torch.randint(2, (16, 32))
    reference = adapter.predict(x.numpy())
    for g in range(8):
        rotated = adapter.predict(x[:, projection.inputs[g]].numpy())
        for a, b in zip(reference, rotated, strict=True):
            assert b.policy == pytest.approx(
                np.array(a.policy)[projection.outputs[g, :17]], abs=1e-12
            )
            assert b.value == pytest.approx(a.value, abs=1e-12)


def test_wdl_terminal_utility_can_prefer_a_certain_small_win():
    from mcnn_neural.search import Evaluation, SearchConfig, search
    from mcnn_neural.search.reversi_bitboard import WinLossGame

    class Game:
        def player(self, s):
            return -1 if s else 1

        def play(self, s, m):
            return (m,)

        def legal_moves(self, s):
            return () if s == (0,) else (0, 1)

        def terminal_value(self, s):
            return -1 / 36 if s == (0,) else None

    class Model:
        def evaluate(self, states):
            return [Evaluation((2, 1), -0.8 if s else 0) for s in states]

    assert search(Game(), Model(), (), SearchConfig((2,), 0)).move == 1
    assert search(WinLossGame(Game()), Model(), (), SearchConfig((2,), 0)).move == 0


def test_experiment_choice_handles_direct_and_outcome_search():
    from types import SimpleNamespace

    from mcnn_neural.search import Evaluation, SearchConfig

    evaluate = module("evaluate")

    class Game:
        def player(self, s):
            return -1 if s else 1

        def play(self, s, m):
            return (m,)

        def legal_moves(self, s):
            return () if s == (0,) else (0, 1)

        def terminal_value(self, s):
            return -1 / 36 if s == (0,) else None

    class Model:
        graph = SimpleNamespace(metadata={})

        def evaluate(self, states):
            return [Evaluation((2, 1), -0.8 if s else 0) for s in states]

    model = Model()
    assert evaluate.choose(Game(), model, (), None) == 0
    assert evaluate.choose(Game(), model, (), SearchConfig((2,), 0)) == 1
    model.graph = SimpleNamespace(metadata={"utility": "wdl"})
    assert evaluate.choose(Game(), model, (), SearchConfig((2,), 0)) == 0


def test_validation_cache_persists_trailing_reused_baseline(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "evaluate", module("evaluate"))
    matches = module("refine_match")
    checkpoint = tmp_path / "model.json"
    checkpoint.write_text("unchanged")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    config = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "setting": "one_shot",
    }
    selected = {"new": config, "previous_search": config}
    (tmp_path / "match_selection.json").write_text(json.dumps(selected))
    (tmp_path / "openings.json").write_text(json.dumps({"validation": [[]]}))
    record = {**config, "matches": {"4": {"games": 2, "outcomes": [1, 0]}}}
    previous = {
        "opening_pairs": 1,
        "opponent_depths": [4],
        "agents": {"new": record, "previous_search": record},
    }
    (tmp_path / "matches_validation.json").write_text(json.dumps(previous))

    def should_not_run(*args, **kwargs):
        raise AssertionError("unchanged fixture replayed")

    monkeypatch.setattr(matches, "RawPolicyValue", should_not_run)
    matches.run(
        SimpleNamespace(
            folder=tmp_path,
            select=False,
            split="validation",
            openings=1,
            opponents=[4],
            reuse=True,
            controls=False,
        )
    )
    result = json.loads((tmp_path / "matches_validation.json").read_text())
    assert set(result["agents"]) == set(selected)
