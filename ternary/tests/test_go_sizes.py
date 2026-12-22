from mcnn.tasks.go import BOARD_SIZE, GoBoard


def test_five_by_five_area_capture_and_two_passes():
    board = GoBoard(5)
    assert board.pass_move == 25
    for move in (6, 0, 1, 24, 5):
        board.play(move)
    assert board.cells[0] == 0
    assert board.black_prisoners == 1
    assert board.raw_area_margin() == 3
    copy = board.clone()
    copy.play(copy.pass_move)
    copy.play(copy.pass_move)
    assert copy.legal_moves() == []
    assert board.consecutive_passes == 0
    assert GoBoard().size == BOARD_SIZE


def test_five_by_five_positional_superko_uses_cloned_history():
    board = GoBoard(5)
    for point in (1, 5, 7):
        board.cells[point] = 1
    for point in (6, 10, 12, 16):
        board.cells[point] = -1
    before = tuple(board.cells)
    board.seen = {before}
    board.play(11)
    assert board.cells[6] == 0
    assert 6 not in board.legal_moves()
    assert 6 not in board.clone().legal_moves()
    # Without the prior position the move is a valid recapture.
    board.seen.remove(before)
    assert 6 in board.legal_moves()
