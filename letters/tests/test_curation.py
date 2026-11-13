import json

import pytest

from mcnn_letters.curation import BUDGET, CollectionStore


def store(tmp_path):
    root = tmp_path / "collection"
    root.mkdir()
    (tmp_path / "review-queue.json").write_text(
        json.dumps(
            [
                {
                    "id": "glyph-1",
                    "source_id": 123,
                    "label": "A",
                    "pixels": [[0] * 12 for _ in range(12)],
                }
            ]
        )
    )
    return CollectionStore(root)


def answer(s, state, **kwargs):
    pixels = [[0] * 12 for _ in range(12)]
    pixels[4][4] = 1
    return s.answer(
        {
            "session": state["session"],
            "task": state["task"]["id"],
            "action": "save",
            "pixels": pixels,
            "active_seconds": 1,
            **kwargs,
        }
    )


def test_roles_are_assigned_before_drawing_and_survive_restart(tmp_path):
    s = store(tmp_path)
    state = s.start()
    for i in range(64):
        expected = ("personal_check", "train", "train", "validation")[i // 16]
        assert state["task"]["role"] == expected
        state = answer(s, state)
    assert state["task"]["kind"] == "review"
    assert state["counts"] == {"train": 32, "validation": 16, "personal_check": 16}
    again = CollectionStore(s.root).state(state["session"])
    assert again == state
    assert len(s.export()["answers"]) == 64


def test_review_is_blind_and_unreadable_does_not_create_a_label(tmp_path):
    s = store(tmp_path)
    state = s.start("review")
    assert state["task"]["kind"] == "review" and "label" not in state["task"]
    with pytest.raises(ValueError):
        answer(s, state, action="label", label="AB")
    done = answer(s, state, action="unreadable")
    assert done["closed"]
    row = s.export()["answers"][0]
    assert row["label"] is None and row["source_id"] == 123 and row["role"] == "train"


def test_duplicate_drawing_does_not_count_twice_and_no_blank_or_invalid_pixel(tmp_path):
    s = store(tmp_path)
    state = s.start()
    old = state
    state = answer(s, state)
    assert answer(s, old) == state
    assert state["drawing_count"] == 1
    with pytest.raises(ValueError):
        s.answer(
            {
                "session": state["session"],
                "task": state["task"]["id"],
                "action": "save",
                "pixels": [[0] * 12] * 12,
            }
        )
    with pytest.raises(ValueError):
        answer(s, state, pixels=[[2] * 12] * 12)
    with pytest.raises(ValueError):
        answer(s, state, active_seconds=float("nan"))


def test_budget_stops_collection_and_finishing_is_durable(tmp_path):
    s = store(tmp_path)
    state = s.start()
    state = answer(s, state, active_seconds=BUDGET)
    assert state["closed"] and state["spent_seconds"] == BUDGET
    with pytest.raises(ValueError):
        s.start("unknown")
    other = s.start()
    closed = s.finish(other["session"], 2)
    assert (
        closed["closed"] and CollectionStore(s.root).state(other["session"])["closed"]
    )
