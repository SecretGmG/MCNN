"""Optional tactical input planes for the folded Go experiment."""
from mcnn.tasks.go import AREA, GoBoard


def atari_moves(board):
    """Mark the final liberties of opposing and friendly groups."""
    capture = [0] * AREA
    rescue = [0] * AREA
    visited = set()
    for pos, color in enumerate(board.cells):
        if not color or pos in visited:
            continue
        stones, liberties = board.group(pos)
        visited.update(stones)
        if len(liberties) == 1:
            marks = rescue if color == board.turn else capture
            marks[next(iter(liberties))] = 1
    return capture + rescue


def features_with_atari(board):
    return [*board.features(), *atari_moves(board), 0, 0]


def augment_features(inputs):
    import torch

    moves = []
    for row in inputs.tolist():
        board = GoBoard()
        board.cells = [a - b for a, b in zip(row[:AREA], row[AREA:2 * AREA], strict=True)]
        moves.append(atari_moves(board) + [0, 0])
    return torch.cat((inputs, torch.tensor(moves, dtype=inputs.dtype)), 1)
