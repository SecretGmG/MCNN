import pytest
import torch


def test_development_dataset_can_omit_test_without_weakening_default(tmp_path):
    from mcnn_letters.data import load

    split = {
        "images": torch.zeros(2, 1, 12, 12, dtype=torch.uint8),
        "labels": torch.tensor([0, 1]),
    }
    path = tmp_path / "development.pt"
    torch.save(
        {
            "format": "mcnn.letters.data.v1",
            "classes": ["0", "1"],
            "splits": {"train": split, "validation": split},
        },
        path,
    )
    assert set(load(path, required_splits=("train", "validation"))["splits"]) == {
        "train",
        "validation",
    }
    with pytest.raises(KeyError):
        load(path)


def test_grid_drawings_only_use_authored_training_glyphs_and_protect_reserved_views():
    from mcnn_letters.dataset import prepare_grid_drawings
    from mcnn_letters.pixel_data import hashes

    glyph = torch.zeros(1, 1, 12, 12, dtype=torch.uint8)
    glyph[0, 0, :3, :1] = 1
    reserved = glyph.roll(1, dims=-1)
    answers = [
        {"kind": kind, "action": action, "role": role, "label": label, "pixels": pixels[0, 0].tolist()}
        for kind, action, role, label, pixels in (
            ("draw", "save", "train", "1", glyph),
            ("draw", "save", "validation", "E", reserved),
            ("draw", "save", "personal_check", "F", reserved),
            ("review", "label", "train", "7", reserved),
        )
    ]

    split = prepare_grid_drawings(answers, hashes(reserved))

    assert len(split["labels"]) == 8
    assert split["labels"].eq(1).all()
    assert split["images"].sum(dim=(1, 2, 3)).eq(3).all()
    positions = {tuple(image[0].nonzero().amin(0).tolist()) for image in split["images"]}
    assert positions == {(y, x) for y in range(3) for x in range(3)} - {(0, 1)}
    assert not set(hashes(split["images"])) & set(hashes(reserved))

    centered = glyph.roll((4, 4), dims=(-2, -1))
    centered_answer = answers[0] | {"pixels": centered[0, 0].tolist()}
    assert len(prepare_grid_drawings([centered_answer], ())["labels"]) == 25


def test_grouped_grid_views_split_weight_between_widths_and_protect_holdout():
    from mcnn_letters.grid_views import prepare_grid_views
    from mcnn_letters.pixel_data import hashes

    narrow = torch.zeros(1, 12, 12, dtype=torch.uint8)
    narrow[0, 3:9, 5] = 1
    wide = narrow.clone()
    wide[0, 3:9, 6] = 1
    other = torch.zeros_like(narrow)
    other[0, 5, 3:9] = 1
    reserved = narrow.roll(1, dims=-1)
    answers = [
        {
            "session": "example", "task": task, "kind": "draw", "action": "save",
            "role": "train", "label": label, "pixels": image[0].tolist(),
        }
        for task, label, image in (
            ("grid-0:1", "1", narrow), ("grid-0:2", "1", wide), ("grid-1:1", "7", other)
        )
    ]
    _, sources = prepare_grid_views(
        answers, hashes(reserved[None]), focused=True
    )
    assert sources["prompt_weights"].tolist() == [0.5, 0.5, 1.0]
    assert torch.equal(sources["originals"], torch.stack((narrow, wide, other)))
    assert (sources["positions"][2] > 0).all() and (sources["shapes"][2] > 0).all()
    for pool in ("positions", "shapes"):
        assert not set(hashes(sources[pool][0])) & set(hashes(reserved[None]))
