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
