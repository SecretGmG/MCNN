import random

import pytest

from mcnn_queuennect4.bots import TacticalBot
from mcnn_queuennect4.game import LINES, Board
from mcnn_queuennect4.suite import classify


def test_bottom_insertion_and_full_column():
    board = Board()
    for _ in range(6):
        board = board.play(0)
    assert board.columns[0] == (-1, 1, -1, 1, -1, 1)
    with pytest.raises(ValueError):
        board.play(0)
    assert len(board.observation()) == 84
    assert sum(board.observation()) == 6
    assert len(LINES) == 69


def test_supplied_simultaneous_win_uses_highest_participant():
    before = Board.from_rows(
        ["o......", "oo..x..", "xxo.o..", "xoxxo..", "oxxox..", "xooxx.."], turn=-1
    )
    assert not any(before.winning_cells().values())
    child = before.play(3)
    assert all(child.winning_cells().values())
    assert child.outcome == 1
    assert child.legal_moves() == ()
    info = classify(before)
    assert 3 in info["self_losses"]
    assert (
        TacticalBot("tactical").choose(before, random.Random(1))
        not in info["self_losses"]
    )
    swapped = Board(tuple(tuple(-x for x in col) for col in before.columns), turn=1)
    assert swapped.play(3).outcome == -1


def test_tactical_takes_win_and_no_illegal_move():
    board = Board()
    for move in [0, 1, 0, 1, 0, 2]:
        board = board.play(move)
    assert board.play(0).outcome == 1
    assert TacticalBot("tactical").choose(board, random.Random(4)) == 0
    for illegal in (-1, 7, True):
        with pytest.raises(ValueError):
            board.play(illegal)


def test_cell_serialization_and_holes():
    board = Board()
    for move in [1, 2, 1, 4]:
        board = board.play(move)
    assert Board.decode(board.encode(), board.turn) == board
    with pytest.raises(ValueError):
        Board.from_rows(
            [".......", ".......", ".......", ".......", "x......", "......."]
        )


def test_full_board_without_lines_is_draw():
    full = Board.from_rows(
        ["xxooxxo", "ooxxoox", "xxooxxo", "ooxxoox", "xxooxxo", "ooxxoox"]
    )
    assert not any(full.winning_cells().values())
    columns = list(full.columns)
    columns[0] = columns[0][1:]
    before = Board(tuple(columns), -1)
    after = before.play(0)
    assert after.columns == full.columns
    assert after.outcome == 0
