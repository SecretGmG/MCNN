"""Train an exact one-pass 7x7 Go policy from grouped KataGo move values."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from mcnn.policy_model import MinecraftPolicyConfig, MinecraftPolicyModel
from mcnn.policy_training import (
    clamp_physical_parameters,
    configure_annealing,
    policy_loss,
    quantization_loss,
)


PASS_MOVE = 49


@dataclass(frozen=True)
class TrainConfig:
    hidden_sizes: tuple[int, ...] = (64, 64)
    shift_depths: tuple[int, ...] = (12, 7, 7)
    relaxed_epochs: int = 16
    exact_epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 0.002
    final_learning_rate: float = 0.00015
    target_temperature: float = 3.0
    quantization_weight: float = 0.02
    split_seed: int = 48001
    seed: int = 48002


def build_policy_dataset(path: Path) -> tuple[Tensor, Tensor, Tensor, np.ndarray]:
    """Recover parent boards exactly from complete grouped successor rows."""
    with np.load(path) as data:
        successors = data["x"].astype(np.uint8)
        action_value = data["action_value"].astype(np.float32)
        parent = data["parent"].astype(np.int64)
        game = data["game"].astype(np.int64)
        move = data["move"].astype(np.int64)

    boards = []
    values = []
    legal = []
    games = []
    order = np.argsort(parent, kind="stable")
    boundaries = np.flatnonzero(np.diff(parent[order])) + 1
    for indices in np.split(order, boundaries):
        if len(indices) < 2:
            continue
        # Own stones survive every legal move; taking the intersection removes
        # each candidate stone. The union restores opponent stones captured by
        # individual candidates. For the retained corpus this reconstruction
        # exactly reproduces every stored successor.
        board = np.stack(
            (successors[indices, 0].min(0), successors[indices, 1].max(0))
        )
        if np.any(board.sum(0) > 1):
            raise ValueError(f"invalid reconstructed parent {parent[indices[0]]}")
        row_values = np.full(50, -100.0, dtype=np.float32)
        row_legal = np.zeros(50, dtype=bool)
        row_values[move[indices]] = action_value[indices]
        row_legal[move[indices]] = True
        if not row_legal[PASS_MOVE]:
            row_legal[PASS_MOVE] = True
            row_values[PASS_MOVE] = float(action_value[indices].min() - 8.0)
        boards.append(board)
        values.append(row_values)
        legal.append(row_legal)
        games.append(game[indices[0]])
    return (
        torch.tensor(np.stack(boards), dtype=torch.float32),
        torch.tensor(np.stack(values), dtype=torch.float32),
        torch.tensor(np.stack(legal), dtype=torch.bool),
        np.asarray(games),
    )


def _augment_d4(
    boards: Tensor, values: Tensor, legal: Tensor, generator: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    transformed_boards = []
    transformed_values = []
    transformed_legal = []
    codes = torch.randint(0, 8, (len(boards),), generator=generator)
    for board, row_values, row_legal, code in zip(
        boards, values, legal, codes.tolist(), strict=True
    ):
        turns = code % 4
        board_grid = torch.rot90(board, turns, dims=(-2, -1))
        value_grid = torch.rot90(row_values[:49].reshape(7, 7), turns)
        legal_grid = torch.rot90(row_legal[:49].reshape(7, 7), turns)
        if code >= 4:
            board_grid = board_grid.flip(-1)
            value_grid = value_grid.flip(-1)
            legal_grid = legal_grid.flip(-1)
        transformed_boards.append(board_grid)
        transformed_values.append(torch.cat((value_grid.flatten(), row_values[49:])))
        transformed_legal.append(torch.cat((legal_grid.flatten(), row_legal[49:])))
    return (
        torch.stack(transformed_boards),
        torch.stack(transformed_values),
        torch.stack(transformed_legal),
    )


@torch.no_grad()
def evaluate(
    model: MinecraftPolicyModel, boards: Tensor, values: Tensor, legal: Tensor
) -> dict[str, float]:
    selections = []
    for start in range(0, len(boards), 1024):
        batch = boards[start : start + 1024]
        batch_legal = legal[start : start + len(batch)]
        logits = model(batch, mode="exact")
        selections.append(logits.masked_fill(~batch_legal, -torch.inf).argmax(1))
    selected = torch.cat(selections)
    row = torch.arange(len(boards))
    chosen = values[row, selected]
    best = values.masked_fill(~legal, -torch.inf).max(1).values
    regret = best - chosen
    return {
        "positions": float(len(boards)),
        "mean_regret_points": float(regret.mean()),
        "p90_regret_points": float(torch.quantile(regret, 0.9)),
        "over_10_points": float((regret > 10).float().mean()),
        "within_3_points": float((regret <= 3).float().mean()),
        "pass_rate": float((selected == PASS_MOVE).float().mean()),
    }


def _score(metrics: dict[str, float]) -> float:
    return metrics["mean_regret_points"] + 5 * metrics["over_10_points"]


def train(dataset: Path, output_dir: Path, config: TrainConfig):
    torch.manual_seed(config.seed)
    boards, values, legal, games = build_policy_dataset(dataset)
    unique_games = np.unique(games)
    rng = np.random.default_rng(config.split_seed)
    rng.shuffle(unique_games)
    validation_games = set(unique_games[: max(1, round(0.2 * len(unique_games)))])
    validation_mask = np.asarray([game in validation_games for game in games])
    train_indices = torch.tensor(np.flatnonzero(~validation_mask))
    validation_indices = torch.tensor(np.flatnonzero(validation_mask))

    model = MinecraftPolicyModel(
        MinecraftPolicyConfig(
            game="go7x7",
            action_count=50,
            hidden_sizes=config.hidden_sizes,
            shift_depths=config.shift_depths,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-5)
    total_epochs = config.relaxed_epochs + config.exact_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, total_epochs, eta_min=config.final_learning_rate
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        TensorDataset(boards[train_indices], values[train_indices], legal[train_indices]),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    best_state = copy.deepcopy(model.state_dict())
    best_score = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(total_epochs + 1):
        temperature, quantization = configure_annealing(
            model, epoch, config.relaxed_epochs, config.exact_epochs
        )
        if epoch >= config.relaxed_epochs and (epoch % 2 == 0 or epoch == total_epochs):
            metrics = evaluate(
                model.eval(),
                boards[validation_indices],
                values[validation_indices],
                legal[validation_indices],
            )
            history.append(
                {
                    "epoch": epoch,
                    "temperature": temperature,
                    "quantization": quantization,
                    **metrics,
                }
            )
            score = _score(metrics)
            if score < best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
        if epoch == total_epochs:
            break
        model.train()
        for batch_boards, batch_values, batch_legal in loader:
            batch_boards, batch_values, batch_legal = _augment_d4(
                batch_boards, batch_values, batch_legal, generator
            )
            logits = model(batch_boards, mode="ste")
            loss = policy_loss(
                logits,
                batch_values,
                batch_legal,
                target_temperature=config.target_temperature,
            )
            loss = loss + config.quantization_weight * quantization * quantization_loss(model)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            clamp_physical_parameters(model)
        scheduler.step()

    model.load_state_dict(best_state)
    model.project_().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.pt")
    summary: dict[str, object] = {
        "training": asdict(config),
        "source": str(dataset),
        "positions": len(boards),
        "selected_epoch": best_epoch,
        "train": evaluate(
            model, boards[train_indices], values[train_indices], legal[train_indices]
        ),
        "validation": evaluate(
            model, boards[validation_indices], values[validation_indices], legal[validation_indices]
        ),
        "physicality": model.physicality(),
        "timing": model.timing(),
    }
    (output_dir / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/go7x7/data.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/go7x7/policy"))
    parser.add_argument("--relaxed-epochs", type=int, default=TrainConfig.relaxed_epochs)
    parser.add_argument("--exact-epochs", type=int, default=TrainConfig.exact_epochs)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()
    _, summary = train(
        args.dataset,
        args.output_dir,
        TrainConfig(
            relaxed_epochs=args.relaxed_epochs,
            exact_epochs=args.exact_epochs,
            seed=args.seed,
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
