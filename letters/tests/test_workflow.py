"""The default deployment name also selects the matching screen input order."""

import json

from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal

from mcnn_letters import workflow


def test_default_export_and_weight_patch_use_the_same_screen_layout(
    tmp_path, monkeypatch
):
    model_dir = tmp_path / "models/12x12_digits"
    model_dir.mkdir(parents=True)
    graph = Network(Signal(4), name="12x12_digits", metadata={"image": [2, 2]})
    graph.add(BinaryAffine("hidden", ((1, 0, -1, 0),) * 4, (0,) * 4))
    graph.add(MonotonicActivation("bits", ((0,),) * 4))
    graph.add(BinaryAffine("scores", ((1, -1, 0, 0),) * 4, (0,) * 4))
    graph.add(MonotonicActivation("hex", (tuple(range(15)),) * 4))
    graph.save(model_dir / "network.json")
    registry = tmp_path / "models.json"
    registry.write_text(
        json.dumps(
            {
                "recommended": "12x12_digits",
                "models": [
                    {
                        "id": "12x12_digits",
                        "checkpoint": "models/12x12_digits/network.json",
                    }
                ],
            }
        )
    )
    monkeypatch.setattr(workflow, "LETTERS", tmp_path)
    monkeypatch.setattr(workflow, "MODEL_REGISTRY", registry)

    workflow.export_main([])
    workflow.export_main(["--weights-only"])
    output = tmp_path / "exports/12x12_digits"
    full = json.loads((output / "12x12_digits.manifest.json").read_text())
    patch = json.loads((output / "12x12_digits_weights_only.manifest.json").read_text())
    assert (output / "12x12_digits.schem").is_file()
    assert (output / "12x12_digits_weights_only.schem").is_file()
    assert full["name"] == "12x12_digits"
    assert full["handoff"] == patch["handoff"] == "aligned_rail"
    assert full["pitch"] == patch["pitch"] == 11
    assert full["layout_id"] == patch["layout_id"]
    assert full["facing"] == patch["facing"] == "south"
    assert full["switch"] == [-13, -25, -6]
    assert full["inputs"][1][0] == full["inputs"][0][0] + 1
    assert full["inputs"] == [p["position"] for p in full["input_screen"]["pixels"]]
    assert full["input_guard"]["design"] == "controlled_zero_tick"
    assert full["input_screen"] == patch["input_screen"]
    assert full["physical_to_logical_inputs"] == patch["physical_to_logical_inputs"]
    assert full["paste_origin"] == patch["paste_origin"]
    assert patch["weights_only"] is True

    workflow.export_main(["--input-guard"])
    guarded = json.loads((output / "12x12_digits_guarded.manifest.json").read_text())
    assert "input_guard" in guarded and "input_screen" not in guarded
    workflow.export_main(["--bare"])
    bare = json.loads((output / "12x12_digits_bare.manifest.json").read_text())
    assert "input_guard" not in bare and "input_screen" not in bare
    assert bare["handoff"] == guarded["handoff"] == "aligned_rail"
    assert "buttons" not in guarded
    assert "switch" not in bare
    assert full["variant"] == patch["variant"] == "fast"
    assert full["routes"][0]["start"] == 8
    workflow.export_main(["--fast"])
    workflow.export_main(["--slow"])
    workflow.export_main(["--slow", "--weights-only"])
    for extra in ("", "_weights_only"):
        alternative = json.loads(
            (output / f"12x12_digits_slow{extra}.manifest.json").read_text()
        )
        assert alternative["handoff"] == "observer"
        assert alternative["variant"] == "slow"
        assert alternative["pitch"] == 9
        assert alternative["routes"][0]["start"] == 10
        assert alternative["input_screen"] == full["input_screen"]
        assert (
            alternative["physical_to_logical_inputs"]
            != full["physical_to_logical_inputs"]
        )
    assert json.loads((output / "12x12_digits.manifest.json").read_text()) == full
    assert (
        json.loads((output / "12x12_digits_weights_only.manifest.json").read_text())
        == patch
    )


def test_confidence_retrain_preserves_recipe(tmp_path, monkeypatch):
    from mcnn_letters import confidence_training

    graph = Network(
        Signal(4),
        name="confidence",
        metadata={
            "confidence_outputs": True,
            "fine_tune_recipe": {
                "freeze_hidden": True,
                "residual": True,
                "fixed_activation": True,
                "head_lr": 0.002,
            },
        },
    )
    graph.add(BinaryAffine("affine", ((1, 1, 1, 1),) * 4, (0,) * 4))
    graph.add(MonotonicActivation("activation", (tuple(range(15)),) * 4))
    checkpoint = tmp_path / "network.json"
    graph.save(checkpoint)
    captured = []
    monkeypatch.setattr(confidence_training, "main", captured.extend)
    workflow.train_main(
        [
            "--warm-start",
            str(checkpoint),
            "--output",
            str(tmp_path / "candidate"),
            "--steps",
            "1",
        ]
    )
    assert "--refresh-collection" in captured
    assert captured[captured.index("--mode") + 1] == "rejection"
    assert "--distill" in captured
    assert "--freeze-hidden" in captured
    assert "--residual" in captured
    assert "--fixed-activation" in captured
    assert captured[captured.index("--head-lr") + 1] == "0.002"

    captured.clear()
    workflow.train_main(
        [
            "--warm-start",
            str(checkpoint),
            "--learning-rate",
            "0.007",
            "--validation-every",
            "43",
        ]
    )
    assert captured[captured.index("--head-lr") + 1] == "0.007"
    assert captured[captured.index("--validation-every") + 1] == "43"
    import pytest

    with pytest.raises(SystemExit):
        workflow.train_main(["--warm-start", str(checkpoint), "--grid-fraction=0.2"])


def test_named_registry_checkpoint_outside_model_directory(tmp_path, monkeypatch):
    registry = tmp_path / "models.json"
    registry.write_text(
        json.dumps(
            {
                "recommended": "demo",
                "models": [{"id": "demo", "checkpoint": "frozen/model.json"}],
            }
        )
    )
    monkeypatch.setattr(workflow, "MODEL_REGISTRY", registry)
    assert (
        workflow.model_checkpoint("demo")
        == workflow.model_checkpoint(None)
        == tmp_path / "frozen/model.json"
    )
