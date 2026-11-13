import random

from mcnn_queuennect4.bots import LineProcess, SearchBot, search_binary
from mcnn_queuennect4.game import Board
from mcnn_queuennect4.suite import exact_value


def test_independent_rules_parity_over_random_games():
    engine = LineProcess([str(search_binary())])
    rng = random.Random(44)
    checked = 0
    try:
        for _ in range(180):
            board = Board()
            while board.outcome is None:
                move = rng.choice(board.legal_moves())
                response = engine.request(
                    f"step {board.turn} {board.encode()} {move}"
                ).split()
                child = board.play(move)
                assert response[0] == "state"
                assert response[1] == child.encode()
                assert int(response[2]) == child.turn
                assert int(response[3]) == (
                    2 if child.outcome is None else child.outcome
                )
                board = child
                checked += 1
        assert checked > 2000
    finally:
        engine.close()


def test_search_budget_determinism_tactics_and_protocol_errors():
    bot = SearchBot("test", 10000)
    try:
        first = bot.choose(Board(), random.Random(1))
        info = dict(bot.last_info)
        assert bot.choose(Board(), random.Random(999)) == first
        assert bot.last_info == info
        assert info["nodes"] <= 10000 and info["depth"] >= 1
        board = Board()
        for move in [0, 1, 0, 1, 0, 2]:
            board = board.play(move)
        assert bot.choose(board, random.Random(0)) == 0
        assert bot.last_info["solved"]
        assert bot.engine.request("search 0 1 -|-|-|-|-|-|-").startswith("error")
        assert bot.engine.request("search 1 1 -|-|-|-|-|-|-").startswith("move")
        assert bot.engine.request("step 1 -|-|-|-|-|-|- 7").startswith("error")
    finally:
        bot.close()


def test_search_matches_independent_exhaustive_late_games():
    rng = random.Random(151)
    cases = []
    for _ in range(200):
        board = Board()
        while board.outcome is None:
            if sum(map(len, board.columns)) >= 38:
                cases.append(board)
                break
            ongoing = [
                board.play(c)
                for c in board.legal_moves()
                if board.play(c).outcome is None
            ]
            if not ongoing:
                break
            board = rng.choice(ongoing)
        if len(cases) >= 10:
            break
    assert len(cases) == 10
    bot = SearchBot("exact", 100000)
    try:
        for board in cases:
            values = {c: -exact_value(board.play(c)) for c in board.legal_moves()}
            chosen = bot.choose(board, rng)
            assert values[chosen] == max(values.values())
            assert bot.last_info["solved"]
    finally:
        bot.close()
        exact_value.cache_clear()


def test_draw_and_terminal_rejection():
    bot = SearchBot("draw", 10000)
    try:
        board = Board.decode("xoxox|oxoxox|xoxoxo|xoxoxo|oxoxox|oxoxox|xoxoxo", -1)
        assert board.play(0).outcome == 0
        assert bot.choose(board, random.Random(0)) == 0
        assert bot.last_info["score"] == 0 and bot.last_info["solved"]
        after = board.play(0)
        response = bot.engine.request(f"search 10000 {after.turn} {after.encode()}")
        assert response == "error terminal position"
    finally:
        bot.close()
