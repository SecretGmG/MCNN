"""Serve the unified local Connect Four and 7x7 Go application."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

from mcnn.connect4_rules import ConnectFourPosition
from mcnn.go_rules import BLACK, KOMI, WHITE, GoPosition
from mcnn.hex_model import HexClassifier
from mcnn.policy_model import MinecraftPolicyModel, select_legal_move
from scripts.common.server import JSONAppHandler, serve_app


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web"
DEFAULT_CONNECT4_MODEL = ROOT / "artifacts/connect4/policy/model.pt"
DEFAULT_GO_MODEL = ROOT / "artifacts/go7x7/policy/model.pt"
DEFAULT_HEX_MODEL = ROOT / "artifacts/hex16/model.pt"


def _connect4_position(moves: list[int]) -> ConnectFourPosition:
    position = ConnectFourPosition.empty()
    for move in moves:
        successor = position.play(_integer_move(move))
        if successor is None:
            raise ValueError(f"illegal Connect Four move {move}")
        position = successor
    return position


def _go_position(moves: list[int]) -> GoPosition:
    position = GoPosition()
    for move in moves:
        successor = position.play(_integer_move(move))
        if successor is None:
            raise ValueError(f"illegal Go move {move}")
        position = successor
    return position


def _integer_move(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("moves must be integers")
    return value


@torch.no_grad()
def _model_move(
    model: MinecraftPolicyModel, encoded: Any, legal: Any
) -> tuple[int, list[float]]:
    move, scores = select_legal_move(
        model,
        torch.tensor(encoded, dtype=torch.float32),
        torch.tensor(legal, dtype=torch.bool),
    )
    return move, [float(value) for value in scores]


def _connect4_state(
    position: ConnectFourPosition,
    moves: list[int],
    human_player: int,
    *,
    model_scores: list[float] | None = None,
) -> dict[str, Any]:
    if position.is_terminal:
        status = (
            "Draw"
            if position.winner == 0
            else "You win"
            if position.winner == human_player
            else "Model wins"
        )
    else:
        status = "Your turn" if position.to_play == human_player else "Model turn"
    return {
        "game": "connect4",
        "board": position.board.tolist(),
        "moves": moves,
        "humanPlayer": human_player,
        "toPlay": position.to_play,
        "legal": position.legal_mask().tolist(),
        "finished": position.is_terminal,
        "winner": position.winner,
        "lastMove": moves[-1] if moves else None,
        "status": status,
        "modelScores": model_scores,
    }


def _go_state(
    position: GoPosition,
    moves: list[int],
    human_player: int,
    *,
    model_scores: list[float] | None = None,
) -> dict[str, Any]:
    black, white = position.score()
    if position.is_finished:
        status = "You win" if position.winner() == human_player else "Model wins"
    else:
        status = "Your turn" if position.to_play == human_player else "Model turn"
    return {
        "game": "go",
        "board": position.board.tolist(),
        "moves": moves,
        "humanPlayer": human_player,
        "toPlay": position.to_play,
        "legal": position.legal_moves().tolist(),
        "finished": position.is_finished,
        "winner": position.winner() if position.is_finished else 0,
        "lastMove": moves[-1] if moves else None,
        "status": status,
        "score": {"black": black, "white": white + KOMI},
        "stones": {
            "black": int((position.board == BLACK).sum()),
            "white": int((position.board == WHITE).sum()),
        },
        "prisoners": {
            "black": position.black_prisoners,
            "white": position.white_prisoners,
        },
        "modelScores": model_scores,
    }


class GameHandler(JSONAppHandler):
    web_root = WEB_ROOT
    index_file = "play.html"
    connect4_model: MinecraftPolicyModel
    go_model: MinecraftPolicyModel
    hex_model: HexClassifier

    def do_GET(self) -> None:  # noqa: N802
        if urlparse(self.path).path == "/api/models":
            self._json(
                HTTPStatus.OK,
                {
                    "connect4": self._model_info(self.connect4_model),
                    "go": self._model_info(self.go_model),
                    "hex": {
                        "task": "hex16",
                        "classes": 16,
                        "layers": [256, 128, 32, 16],
                        "diagonalWidths": [32, 24, 32],
                        "activationCaps": [3, 3, 7],
                        "latencySeconds": self.hex_model.timing()[
                            "first_result_seconds"
                        ],
                        "singlePass": True,
                    },
                },
            )
            return
        super().do_GET()

    @staticmethod
    def _model_info(model: MinecraftPolicyModel) -> dict[str, Any]:
        timing = model.timing()
        return {
            "game": model.config.game,
            "actions": model.config.action_count,
            "layers": [104, *model.config.hidden_sizes, model.config.output_size],
            "latencySeconds": timing["first_result_seconds"],
            "singlePass": True,
        }

    def do_POST(self) -> None:  # noqa: N802
        try:
            endpoint = urlparse(self.path).path
            if endpoint == "/api/classify":
                self._json(HTTPStatus.OK, self._classify(self._request_json()))
                return
            if endpoint not in ("/api/new", "/api/play"):
                self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
                return
            payload = self._request_json()
            game = payload.get("game")
            human_player = payload.get("humanPlayer", 1)
            if human_player not in (-1, 1):
                raise ValueError("humanPlayer must be 1 or -1")
            moves = [] if endpoint == "/api/new" else payload.get("moves", [])
            if not isinstance(moves, list):
                raise ValueError("moves must be a list")
            if game == "connect4":
                state = self._connect4(endpoint, moves, human_player, payload)
            elif game == "go":
                state = self._go(endpoint, moves, human_player, payload)
            else:
                raise ValueError("game must be connect4 or go")
            self._json(HTTPStatus.OK, state)
        except ValueError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception as error:
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    def _classify(self, payload: dict[str, Any]) -> dict[str, Any]:
        pixels = payload.get("pixels")
        if not isinstance(pixels, list) or len(pixels) != 256:
            raise ValueError("pixels must contain exactly 256 binary values")
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in (0, 1)
            for value in pixels
        ):
            raise ValueError("pixels must contain only integer zeros and ones")
        image = torch.tensor(pixels, dtype=torch.float32).reshape(1, 16, 16)
        with self.model_lock, torch.no_grad():
            scores = self.hex_model(image, mode="exact")[0]
        maximum = int(scores.max())
        winners = torch.nonzero(scores == maximum, as_tuple=False).flatten().tolist()
        return {
            "prediction": winners[0],
            "winners": winners,
            "scores": [int(value) for value in scores],
            "activePixels": int(image.sum()),
        }

    def _connect4(
        self, endpoint: str, moves: list[int], human_player: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        position = _connect4_position(moves)
        scores = None
        if endpoint == "/api/play":
            if position.is_terminal or position.to_play != human_player:
                raise ValueError("it is not the human player's turn")
            successor = position.play(_integer_move(payload.get("move")))
            if successor is None:
                raise ValueError("that column is full")
            moves = [*moves, _integer_move(payload.get("move"))]
            position = successor
        if not position.is_terminal and position.to_play != human_player:
            with self.model_lock:
                move, scores = _model_move(
                    self.connect4_model, position.encode(), position.legal_mask()
                )
            successor = position.play(move)
            if successor is None:
                raise RuntimeError("Connect Four policy selected an illegal move")
            moves.append(move)
            position = successor
        return _connect4_state(position, moves, human_player, model_scores=scores)

    def _go(
        self, endpoint: str, moves: list[int], human_player: int, payload: dict[str, Any]
    ) -> dict[str, Any]:
        position = _go_position(moves)
        scores = None
        if endpoint == "/api/play":
            if position.is_finished or position.to_play != human_player:
                raise ValueError("it is not the human player's turn")
            move = _integer_move(payload.get("move"))
            successor = position.play(move)
            if successor is None:
                raise ValueError("that move is illegal")
            moves = [*moves, move]
            position = successor
        if not position.is_finished and position.to_play != human_player:
            with self.model_lock:
                move, scores = _model_move(
                    self.go_model, position.encode(), position.legal_moves()
                )
            successor = position.play(move)
            if successor is None:
                raise RuntimeError("Go policy selected an illegal move")
            moves.append(move)
            position = successor
        return _go_state(position, moves, human_player, model_scores=scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--connect4-model", type=Path, default=DEFAULT_CONNECT4_MODEL)
    parser.add_argument("--go-model", type=Path, default=DEFAULT_GO_MODEL)
    parser.add_argument("--hex-model", type=Path, default=DEFAULT_HEX_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    for path in (args.connect4_model, args.go_model, args.hex_model):
        if not path.is_file():
            raise FileNotFoundError(f"model artifact not found: {path}")
    GameHandler.connect4_model = MinecraftPolicyModel.load(args.connect4_model).eval()
    GameHandler.go_model = MinecraftPolicyModel.load(args.go_model).eval()
    GameHandler.hex_model = HexClassifier.load(args.hex_model).eval()
    serve_app(GameHandler, args.host, args.port, "MCNN games")


if __name__ == "__main__":
    main()
