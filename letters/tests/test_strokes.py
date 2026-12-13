import numpy as np
import pytest

from mcnn_letters.strokes import Glyph, line_cells, load_uji, render


def test_pen_lifts_do_not_join_and_brush_matches_grid():
    glyph = Glyph(
        "test",
        "writer",
        "key",
        "A",
        [np.array([[0, 0], [0, 10]]), np.array([[10, 0], [10, 10]])],
        False,
    )
    thin = render(glyph, width=1, extent=8)
    thick = render(glyph, width=2, extent=8)
    assert not thin[:, 4:8].any()
    assert thin.sum() == 18
    assert thick.sum() == 40
    assert set(np.unique(thick)) == {0, 1}
    assert list(line_cells((1, 1), (3, 3))) == [(1, 1), (2, 2), (3, 3)]
    with pytest.raises(ValueError, match="cropped"):
        render(glyph, width=2, extent=8, offset=(4, 0))


def test_uji_writer_and_pen_lifts(tmp_path):
    path = tmp_path / "uji.txt"
    path.write_text(
        "WORD A tst_UJI_W02-01\n NUMSTROKES 2\n POINTS 2 # 0 0 10 10\n POINTS 2 # 1 1 2 2\n"
    )
    glyph = load_uji(path)[0]
    assert glyph.writer == "tst_UJI_W02"
    assert glyph.official_test
    assert len(glyph.strokes) == 2


def test_training_rasters_are_disjoint_across_sources():
    import torch

    from mcnn_letters.confidence_data import separate_training_rasters

    def split(*values):
        return {
            "images": torch.tensor(values, dtype=torch.uint8)[:, None, None, None],
            "labels": torch.zeros(len(values), dtype=torch.long),
        }

    data = {
        key: split(1)
        for key in (
            "scan_validation",
            "human_validation",
            "scan_test",
            "personal_check",
            "negative_validation",
            "negative_test",
        )
    }
    data.update(train=split(1, 2), grid=split(1, 3), negative_train=split(1, 4))
    strokes = {
        key: split(1)
        for key in ("validation", "test", "other_validation", "other_test")
    }
    strokes.update(train=split(1, 5), other_train=split(1, 6))
    removed = separate_training_rasters(data, strokes)
    assert all(n == 1 for n in removed.values())
    assert data["train"]["images"].flatten().tolist() == [2]
    assert strokes["train"]["images"].flatten().tolist() == [5]
    assert strokes["other_train"]["images"].flatten().tolist() == [6]


def test_grid_translation_augmentation_never_crops_or_wraps():
    from mcnn_letters.grid_supplement import translations

    image = np.zeros((12, 12), dtype=np.uint8)
    image[2:6, 4:7] = 1
    rows = list(translations(image))
    assert len(rows) == 9 * 10
    assert all(row.sum() == image.sum() for row in rows)
    assert len({row.tobytes() for row in rows}) == len(rows)
    assert any(np.array_equal(row, image) for row in rows)


def test_preservation_gate_follows_current_user_split():
    from mcnn_letters.confidence_training import passes_validation_gate

    results = {
        "human_validation": {"accuracy": 77 / 81, "minimum_accuracy": 77 / 81},
        "scan_validation": {"accuracy": 0.896},
        "stroke_validation": {"accuracy": 0.853},
        "negative_validation": {"false_accept_rate": 0.065},
        "other_validation": {"false_accept_rate": 0.228},
        "grid_challenge_validation": {"accuracy": 0.95},
    }
    assert passes_validation_gate(results)
    results["human_validation"]["accuracy"] = 76 / 81
    assert not passes_validation_gate(results)
