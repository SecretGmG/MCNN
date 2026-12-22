import pytest
from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.search.timing import folded_model_latency_gt


def graph():
    network = Network(
        Signal(4),
        metadata={
            "readout": "raw",
            "policy_outputs": 2,
            "value_index": 2,
            "output_score_scale": 2,
            "value_offset": 2,
        },
    )
    network.add(
        BinaryAffine(
            "raw",
            tuple(tuple(2 * int(i == j) for j in range(4)) for i in range(4)),
            (4,) * 4,
        )
    )
    network.add(MonotonicActivation("marker", ((0,),) * 4))
    return network


def test_raw_scores_bypass_the_final_binary_marker_and_decode_the_value():
    model = RawPolicyValue(graph(), lambda x: x)
    prediction = model.evaluate([(1, 0, 1, 0)])[0]
    assert prediction.policy == (3, 2)
    assert prediction.value == 1


def test_software_cache_deduplicates_without_changing_outputs():
    model = RawPolicyValue(graph(), lambda x: x, key=tuple)
    states = [(1, 0, 1, 0)] * 3
    result = model.evaluate(states)
    assert result == [result[0]] * 3
    assert model.unique_inferences == 1
    assert model.evaluate(states) == result
    assert model.unique_inferences == 1


def test_readout_must_be_explicit():
    network = graph()
    network.metadata["readout"] = "hex"
    with pytest.raises(ValueError, match="raw"):
        RawPolicyValue(network, lambda x: x)


def test_folded_latency_reproduces_the_binary_debug_reference():
    assert (
        folded_model_latency_gt((8, 8, 8), active_outputs=1, binary_readout=True) == 85
    )
    assert folded_model_latency_gt((8, 8, 8), binary_readout=True) == 99
    assert folded_model_latency_gt((32, 64, 20), active_outputs=18) == 361
    with pytest.raises(ValueError):
        folded_model_latency_gt((32, 64, 20), active_outputs=21)


@pytest.mark.parametrize(
    "features", [[(1, 0, 2, 0)], [(1, 0)], [(1, 0, float("nan"), 0)]]
)
def test_binary_input_contract(features):
    model = RawPolicyValue(graph(), lambda x: x)
    with pytest.raises(ValueError, match="0/1"):
        model.predict(features)


def test_empty_batch_and_invalid_scale():
    model = RawPolicyValue(graph(), lambda x: x)
    assert model.evaluate([]) == []
    network = graph()
    network.metadata["output_score_scale"] = 0
    with pytest.raises(ValueError, match="scale"):
        RawPolicyValue(network, lambda x: x)


def test_cli_runs_a_trained_checkpoint_and_infers_core_timing(
    tmp_path, monkeypatch, capsys
):
    import json

    from mcnn_neural.search.cli import main

    network = Network(
        Signal(32),
        metadata={
            "readout": "raw",
            "policy_outputs": 17,
            "value_index": 17,
            "output_score_scale": 1,
            "value_offset": 0,
        },
    )
    network.add(BinaryAffine("head", ((0,) * 32,) * 20, (0,) * 20))
    network.add(MonotonicActivation("marker", ((0,),) * 20))
    path = network.save(tmp_path / "network.json")
    monkeypatch.setattr(
        "sys.argv",
        [
            "mcnn-search",
            "--checkpoint",
            str(path),
            "--branching",
            "4",
            "2",
            "2",
            "--rollout-depth",
            "0",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["pipeline"]["latency_gt"] == 115
    assert report["demo"]["evaluator"] == "integer_checkpoint"
    assert report["demo"]["result"]["move"] in (1, 4, 11, 14)


def test_value_gain_improves_integer_resolution_without_rescaling_policy():
    network = graph()
    network.metadata["value_gain"] = 4
    model = RawPolicyValue(network, lambda x: x)
    result = model.evaluate([(1, 0, 1, 0)])[0]
    assert result.policy == (3, 2) and result.value == 0.25
    network.metadata["value_gain"] = 0
    with pytest.raises(ValueError, match="value_gain"):
        RawPolicyValue(network, lambda x: x)


def test_cli_infers_go_adapter_from_checkpoint(tmp_path, monkeypatch, capsys):
    import json

    from mcnn_neural.search.cli import main

    network = Network(
        Signal(52),
        metadata={
            "game": "go5",
            "readout": "raw",
            "policy_outputs": 26,
            "value_index": 26,
            "output_score_scale": 1,
            "value_offset": 0,
            "value_gain": 4,
        },
    )
    network.add(BinaryAffine("head", ((0,) * 52,) * 28, (0,) * 28))
    network.add(MonotonicActivation("marker", ((0,),) * 28))
    path = network.save(tmp_path / "go.json")
    monkeypatch.setattr(
        "sys.argv",
        [
            "mcnn-search",
            "--checkpoint",
            str(path),
            "--branching",
            "2",
            "--rollout-depth",
            "0",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["demo"]["game"] == "go_5"
    assert report["pipeline"]["latency_gt"] == 173
    assert 0 <= report["demo"]["result"]["move"] <= 25


def test_value_bounds_never_change_policy_and_reject_impossible_calibration():
    network = graph()
    network.metadata["value_bounds"] = [-0.5, 0.5]
    model = RawPolicyValue(network, lambda x: x)
    prediction = model.evaluate([(1, 0, 1, 0)])[0]
    assert prediction.policy == (3, 2) and prediction.value == 0.5
    network.metadata["value_bounds"] = [1, -1]
    with pytest.raises(ValueError, match="value_bounds"):
        RawPolicyValue(network, lambda x: x)


def test_max_q_value_decodes_offset_and_ignores_illegal_moves():
    from mcnn_neural.search.policy_value import MaxQValue

    class Game:
        def legal_moves(self, state):
            return (1,)

        def terminal_value(self, state):
            return -0.75 if state[-1] else None

    network = graph()
    network.metadata.update(q_gain=4, q_offset=2)
    model = RawPolicyValue(network, lambda x: x)
    evaluator = MaxQValue(Game(), model)
    result = evaluator.evaluate([(1, 0, 1, 0)])[0]
    # Illegal move 0 scores 3, but legal move 1 scores 2: (2-2)/4 = 0.
    assert result.policy == (3, 2) and result.value == 0
    assert evaluator.evaluate([(1, 0, 1, 1)])[0].value == -0.75
    network.metadata.pop("q_gain")
    with pytest.raises(ValueError, match="q_gain"):
        MaxQValue(Game(), RawPolicyValue(network, lambda x: x))


@pytest.mark.parametrize("size", [6, 8])
def test_cli_infers_larger_reversi_from_checkpoint(tmp_path, monkeypatch, capsys, size):
    import json

    from mcnn_neural.search.cli import main

    area = size * size
    width = 4 * ((area + 5) // 4)
    network = Network(
        Signal(2 * area),
        metadata={
            "game": f"reversi{size}",
            "board_size": size,
            "readout": "raw",
            "policy_outputs": area + 1,
            "value_index": area + 1,
            "output_score_scale": 1,
            "value_offset": 0,
        },
    )
    network.add(BinaryAffine("head", ((0,) * (2 * area),) * width, (0,) * width))
    network.add(MonotonicActivation("marker", ((0,),) * width))
    path = network.save(tmp_path / "larger.json")
    monkeypatch.setattr(
        "sys.argv",
        [
            "mcnn-search",
            "--checkpoint",
            str(path),
            "--branching",
            "2",
            "--rollout-depth",
            "0",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["demo"]["game"] == f"reversi_{size}"
