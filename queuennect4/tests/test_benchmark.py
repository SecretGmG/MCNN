import json
import random
import sys

from mcnn_queuennect4.benchmark import paired_interval, replay, round_robin
from mcnn_queuennect4.bots import ExternalBot
from mcnn_queuennect4.game import Board
from mcnn_queuennect4.suite import evaluate_suite, generate_suite


def test_paired_round_robin_replays_and_is_reproducible(tmp_path):
    names = ["random", "tactical"]
    a = round_robin(names, 3, 31, [0, 2, 4], tmp_path / "a")
    b = round_robin(names, 3, 31, [0, 2, 4], tmp_path / "b")
    games_a = [
        json.loads(line)
        for line in (tmp_path / "a/games.jsonl").read_text().splitlines()
    ]
    games_b = [
        json.loads(line)
        for line in (tmp_path / "b/games.jsonl").read_text().splitlines()
    ]
    assert len(games_a) == 6
    assert [g["moves"] for g in games_a] == [g["moves"] for g in games_b]
    for index in range(0, 6, 2):
        assert games_a[index]["opening"] == games_a[index + 1]["opening"]
        assert games_a[index]["first"] == games_a[index + 1]["second"]
    for game in games_a:
        final = replay(game["moves"])
        assert final.outcome == game["winner"]
        assert final.encode() == game["final_columns"]
    assert a["matchups"][0]["a_score"] == b["matchups"][0]["a_score"]
    assert paired_interval([1.0, 1.0, 1.0], 1)["paired_hoeffding_95"][0] < 1


def test_tactical_suite_and_exact_labels(tmp_path):
    suite_path = tmp_path / "suite.json"
    suite = generate_suite(suite_path, 16, 4, 51)
    assert len(suite["positions"]) == 16
    assert suite["exact_cases"] == 4
    for case in suite["positions"]:
        reconstructed = replay(case["history"])
        assert reconstructed.encode() == case["columns"]
        assert reconstructed.turn == case["turn"]
        assert reconstructed.outcome is None
    result = evaluate_suite(
        suite_path, ["tactical", "search:100000"], tmp_path / "results.json"
    )
    tactical, search = result["results"]
    assert (
        tactical["missed_wins"]
        == tactical["avoidable_self_losses"]
        == tactical["avoidable_reply_losses"]
        == 0
    )
    assert search["exact_optimal"] == search["exact_positions"] == 4


def test_external_score_adapter_masks_illegal_and_passes_relative_planes(tmp_path):
    program = tmp_path / "bot.py"
    program.write_text("""import sys,json
for line in sys.stdin:
    position=json.loads(line)
    assert len(position['observation'])==84
    print(json.dumps({'scores':[100,6,5,4,3,2,1]}),flush=True)
""")
    config = tmp_path / "external.json"
    config.write_text(json.dumps({"command": [sys.executable, str(program)]}))
    bot = ExternalBot("test", config)
    try:
        board = Board()
        for _ in range(6):
            board = board.play(0)
        assert bot.choose(board, random.Random(0)) == 1
    finally:
        bot.close()
