"""Independent, explicit-cell rules oracle. Rows are indexed bottom to top."""

from __future__ import annotations

from dataclasses import dataclass

WIDTH, HEIGHT = 7, 6
LINES = tuple(
    tuple((c + i * dc, r + i * dr) for i in range(4))
    for c in range(WIDTH)
    for r in range(HEIGHT)
    for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1))
    if 0 <= c + 3 * dc < WIDTH and 0 <= r + 3 * dr < HEIGHT
)


@dataclass(frozen=True)
class Board:
    columns: tuple[tuple[int, ...], ...] = ((),) * WIDTH
    turn: int = 1
    outcome: int | None = None  # None ongoing; 0 draw; +/-1 winner.

    def __post_init__(self):
        if (
            type(self.turn) is not int
            or self.turn not in (-1, 1)
            or len(self.columns) != WIDTH
        ):
            raise ValueError("invalid board dimensions or turn")
        if any(
            len(col) > HEIGHT
            or any(type(v) is not int or v not in (-1, 1) for v in col)
            for col in self.columns
        ):
            raise ValueError("invalid column contents")

    @classmethod
    def from_rows(cls, rows: list[str], turn: int = 1) -> Board:
        """Parse top-to-bottom x/o/. rows, rejecting holes in a column."""
        if len(rows) != HEIGHT or any(len(row) != WIDTH for row in rows):
            raise ValueError("expected six seven-character rows")
        values = {"x": 1, "o": -1, ".": 0, "-": 0}
        columns = []
        for c in range(WIDTH):
            full = [values[row[c]] for row in reversed(rows)]
            occupied = tuple(v for v in full if v)
            if full[: len(occupied)] != list(occupied):
                raise ValueError("holes in column")
            columns.append(occupied)
        return cls(tuple(columns), turn)

    @classmethod
    def decode(cls, value: str, turn: int = 1) -> Board:
        columns = value.split("|")
        if len(columns) != WIDTH:
            raise ValueError("expected seven columns")
        chars = {"x": 1, "o": -1}
        return cls(
            tuple(
                tuple(chars[v] for v in col) if col != "-" else () for col in columns
            ),
            turn,
        )

    def encode(self) -> str:
        return "|".join(
            "".join("x" if v == 1 else "o" for v in col) or "-" for col in self.columns
        )

    def cell(self, c: int, r: int) -> int:
        return self.columns[c][r] if r < len(self.columns[c]) else 0

    def winning_cells(self) -> dict[int, set[tuple[int, int]]]:
        wins = {1: set(), -1: set()}
        for line in LINES:
            owner = self.cell(*line[0])
            if owner and all(self.cell(*position) == owner for position in line):
                wins[owner].update(line)
        return wins

    def legal_moves(self) -> tuple[int, ...]:
        return (
            ()
            if self.outcome is not None
            else tuple(c for c, col in enumerate(self.columns) if len(col) < HEIGHT)
        )

    def play(self, column: int) -> Board:
        if type(column) is not int or column not in self.legal_moves():
            raise ValueError("illegal move")
        columns = list(self.columns)
        columns[column] = (self.turn,) + columns[column]
        child = Board(tuple(columns), -self.turn)
        wins = child.winning_cells()
        if wins[1] and wins[-1]:
            participants = [
                (r, owner)
                for owner, positions in wins.items()
                for c, r in positions
                if c == column
            ]
            if not participants:
                raise ValueError(
                    "simultaneous lines without a moved-column participant"
                )
            outcome = max(participants)[1]
        elif wins[1] or wins[-1]:
            outcome = 1 if wins[1] else -1
        else:
            outcome = 0 if all(len(col) == HEIGHT for col in columns) else None
        return Board(child.columns, child.turn, outcome)

    def observation(self) -> list[int]:
        """84 bits: own plane then opponent plane, each top-to-bottom row major."""
        return [
            int(self.cell(c, r) == owner)
            for owner in (self.turn, -self.turn)
            for r in reversed(range(HEIGHT))
            for c in range(WIDTH)
        ]
