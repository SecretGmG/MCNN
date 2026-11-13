import json
import random
import sys

import pytest

from mcnn_queuennect4.bots import ExternalBot
from mcnn_queuennect4.game import Board


def test_timeout_kills_external_bot(tmp_path):
    config = tmp_path / "bot.json"
    config.write_text(
        json.dumps(
            {
                "command": [sys.executable, "-c", "import time; time.sleep(30)"],
                "timeout_seconds": 0.05,
            }
        )
    )
    bot = ExternalBot("timeout", config)
    try:
        with pytest.raises(TimeoutError):
            bot.choose(Board(), random.Random(0))
        assert bot.engine.process.poll() is not None
    finally:
        bot.close()


def test_illegal_external_move_is_not_substituted(tmp_path):
    config = tmp_path / "bot.json"
    config.write_text(
        json.dumps(
            {
                "command": [
                    sys.executable,
                    "-c",
                    "import sys; sys.stdin.readline(); print('{\"move\":7}',flush=True)",
                ]
            }
        )
    )
    bot = ExternalBot("illegal", config)
    try:
        with pytest.raises(ValueError, match="illegal move"):
            bot.choose(Board(), random.Random(0))
    finally:
        bot.close()
