import json

import pytest

from mcnn_letters.curation import CollectionStore


def store(tmp_path):
    (tmp_path / "review-queue.json").write_text(json.dumps([
        {"id": "glyph-1", "source_id": 123, "label": "A", "pixels": glyph(1)},
        {"id": "glyph-2", "source_id": 124, "label": "B", "pixels": glyph(2)},
    ]))
    return CollectionStore(tmp_path / "collection")


def glyph(width):
    pixels = [[0] * 12 for _ in range(12)]
    for row in range(4, 4 + width):
        for col in range(4, 4 + width):
            pixels[row][col] = 1
    return pixels


def answer(s, state, action="save", **kwargs):
    return s.answer({
        "session": state["session"],
        "task": state["task"]["id"],
        "mode": state["mode"],
        "source": state["source"],
        "action": action,
        **kwargs,
    })


def test_continuous_draws_and_reviews_can_be_interleaved_and_resumed(tmp_path):
    s = store(tmp_path)
    draw = s.start()
    sid = draw["session"]
    review = s.state(sid, "review", "oracle")
    assert review["task"]["kind"] == "review"
    assert s.state(sid)["task"] == draw["task"]
    roles = set()
    for _ in range(90):
        roles.add(draw["task"]["role"])
        draw = answer(s, draw, drawings={"1": glyph(1)})
    assert roles == {"train", "validation"}
    assert draw["task"]["id"] == "grid-90"
    again = CollectionStore(s.root).state(sid)
    assert again == draw
    assert s.state(sid, "review", "oracle")["task"]["id"] == "glyph-2"


def test_blind_review_is_global_and_unreadable_does_not_create_a_label(tmp_path):
    s = store(tmp_path)
    first = s.start("review", "oracle")
    other = s.start("review")
    assert set(first["task"]) == {"id", "kind", "pixels"}
    with pytest.raises(ValueError, match="hexadecimal"):
        answer(s, first, "label", label="AB")
    next_task = answer(s, first, "unreadable")
    assert next_task["task"]["id"] == "glyph-2"
    assert s.state(other["session"], "review")["task"] == next_task["task"]
    with pytest.raises(ValueError, match="prompt changed"):
        answer(s, other, "label", label="A")
    row = s.export()["answers"][0]
    assert row["label"] is None and row["source_id"] == 123 and row["role"] == "train"


def test_pair_is_saved_together_and_retry_is_idempotent(tmp_path):
    s = store(tmp_path)
    state = s.start()
    with pytest.raises(ValueError, match="binary grid"):
        answer(s, state, drawings={"1": glyph(1), "2": [[0] * 12] * 12})
    assert not s.export()["answers"]
    drawings = {"1": glyph(1), "2": glyph(2)}
    next_state = answer(s, state, drawings=drawings)
    assert answer(s, state, drawings=drawings) == next_state
    rows = s.export()["answers"]
    assert [r["pixels"] for r in rows] == [glyph(1), glyph(2)]
    assert len({r["role"] for r in rows}) == len({r["label"] for r in rows}) == 1
    assert next_state["drawing_count"] == 2 and next_state["task"]["id"] == "grid-1"


def test_skip_moves_forward_without_counting_as_saved(tmp_path):
    s = store(tmp_path)
    state = answer(s, s.start(), "skip")
    assert state["task"]["id"] == "grid-1"
    assert state["drawing_count"] == 0


def test_review_pool_ranks_disagreements_then_margin_and_reserves_holdout(tmp_path):
    import torch

    from mcnn_letters.review_pool import ReviewPool

    images = torch.tensor([glyph(w) for w in (1, 2, 3, 4)], dtype=torch.uint8)[:, None]
    labels = torch.tensor([0, 0, 0, 0])
    pool = {"images": images, "labels": labels}
    torch.save({"splits": {"train": pool}}, tmp_path / "training.pt")
    torch.save({"scan": {"images": images[3:]}}, tmp_path / "validation.pt")
    torch.save({"images": images[3:]}, tmp_path / "test.pt")
    (tmp_path / "provenance.json").write_text('{"base_scan_rows":4}')

    def model(batch):
        count = batch.sum(dim=(1, 2, 3))
        return torch.stack((torch.tensor([3, 0, 5, 0])[count.sqrt().long() - 1],
                            torch.tensor([2, 3, 1, 9])[count.sqrt().long() - 1]), dim=1)

    review = ReviewPool(tmp_path, [], model, [])
    rows = list(review("model"))
    assert [r["id"] for r in rows] == ["scan-1", "scan-0", "scan-2"]
    assert all("label" not in r and "prediction" not in r for r in rows)
