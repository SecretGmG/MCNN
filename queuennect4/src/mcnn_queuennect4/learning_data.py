"""Reproducible search distillation data, deduplicated and split by source game."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from .bots import SearchBot, TacticalBot
from .game import Board

FORMAT = "mcnn.queuennect4.training_data.v1"


def position_key(encoded, turn):
    reflected = "|".join(reversed(encoded.split("|")))
    return min(encoded, reflected), turn


def generate(
    path: Path, games=1000, seed=3105, budget=10000, exclude_suite: Path | None = None
):
    if games < 20 or budget < 1:
        raise ValueError("need at least 20 source games and a positive teacher budget")
    rng = random.Random(seed)
    excluded = set()
    if exclude_suite is not None and exclude_suite.exists():
        excluded = {
            position_key(p["columns"], p["turn"])
            for p in json.loads(exclude_suite.read_text())["positions"]
        }
    records = []
    seen = set()
    cache = {}
    teacher = SearchBot("teacher", budget)
    tactical = TacticalBot("tactical")
    try:
        for game_id in range(games):
            board = Board()
            while board.outcome is None:
                key = (board.encode(), board.turn)
                if key not in cache:
                    chosen = teacher.choose(board, rng)
                    wins = [
                        c
                        for c in board.legal_moves()
                        if board.play(c).outcome == board.turn
                    ]
                    cache[key] = (chosen, wins or [chosen])
                chosen, targets = cache[key]
                canonical = position_key(*key)
                if canonical not in seen and canonical not in excluded:
                    legal = [int(c in board.legal_moves()) for c in range(7)]
                    policy = [1 / len(targets) if c in targets else 0 for c in range(7)]
                    records.append(
                        dict(
                            game_id=game_id,
                            observation=board.observation(),
                            legal=legal,
                            target=policy,
                        )
                    )
                    seen.add(canonical)
                roll = rng.random()
                if roll < 0.65:
                    move = chosen
                elif roll < 0.8:
                    move = tactical.choose(board, rng)
                else:
                    move = rng.choice(board.legal_moves())
                board = board.play(move)
            if (game_id + 1) % 100 == 0:
                print(
                    f"data: {game_id + 1}/{games} games, {len(records)} unique positions",
                    flush=True,
                )
    finally:
        teacher.close()
    ids = sorted({r["game_id"] for r in records})
    random.Random(seed + 1).shuffle(ids)
    a, b = int(0.8 * len(ids)), int(0.9 * len(ids))
    groups = {"train": set(ids[:a]), "validation": set(ids[a:b]), "test": set(ids[b:])}
    artifact = {
        "format": FORMAT,
        "seed": seed,
        "teacher_node_budget": budget,
        "source_games": games,
        "deduplication": "global by board, side, and left-right reflection before assigning game-disjoint splits",
        "excluded_suite_sha256": hashlib.sha256(exclude_suite.read_bytes()).hexdigest()
        if exclude_suite is not None and exclude_suite.exists()
        else None,
        "splits": {},
    }
    for split, group in groups.items():
        rows = [r for r in records if r["game_id"] in group]
        if not rows:
            raise ValueError("empty data split; increase games")
        artifact["splits"][split] = {
            "observations": torch.tensor(
                [r["observation"] for r in rows], dtype=torch.float32
            ),
            "legal": torch.tensor([r["legal"] for r in rows], dtype=torch.bool),
            "targets": torch.tensor([r["target"] for r in rows], dtype=torch.float32),
            "game_ids": torch.tensor([r["game_id"] for r in rows], dtype=torch.int64),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, path)
    summary = {k: v for k, v in artifact.items() if k != "splits"}
    summary["split_counts"] = {
        k: len(v["observations"]) for k, v in artifact["splits"].items()
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return artifact


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("unsupported training dataset")
    return data
