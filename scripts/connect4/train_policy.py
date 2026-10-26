"""Train an exact one-pass Minecraft policy for Connect Four."""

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


@dataclass(frozen=True)
class TrainConfig:
    hidden_sizes: tuple[int, ...] = (64, 64)
    shift_depths: tuple[int, ...] = (12, 7, 7)
    relaxed_epochs: int = 8
    exact_epochs: int = 16
    batch_size: int = 512
    learning_rate: float = 0.002
    final_learning_rate: float = 0.00015
    target_temperature: float = 1.5
    quantization_weight: float = 0.02
    seed: int = 47001


def _load(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    with np.load(path) as data:
        return (
            torch.tensor(data["x"], dtype=torch.float32),
            torch.tensor(data["scores"], dtype=torch.float32),
            torch.tensor(data["legal"], dtype=torch.bool),
        )


@torch.no_grad()
def evaluate(
    model: MinecraftPolicyModel, x: Tensor, values: Tensor, legal: Tensor
) -> dict[str, float]:
    selected_parts = []
    for batch in x.split(2048):
        logits = model(batch, mode="exact")
        local_legal = legal[len(selected_parts) * 2048 : len(selected_parts) * 2048 + len(batch)]
        selected_parts.append(logits.masked_fill(~local_legal, -torch.inf).argmax(1))
    selected = torch.cat(selected_parts)
    row = torch.arange(len(x))
    chosen = values[row, selected]
    best = values.masked_fill(~legal, -torch.inf).max(1).values
    optimal = chosen == best
    preserved = torch.where(
        best > 0,
        chosen > 0,
        torch.where(best == 0, chosen >= 0, torch.ones_like(optimal)),
    )
    regret = best - chosen
    return {
        "positions": float(len(x)),
        "optimal_move_rate": float(optimal.float().mean()),
        "outcome_preservation_rate": float(preserved.float().mean()),
        "mean_solver_regret": float(regret.mean()),
        "p95_solver_regret": float(torch.quantile(regret, 0.95)),
    }


def _score(metrics: dict[str, float]) -> float:
    return (
        100 * (1 - metrics["outcome_preservation_rate"])
        + metrics["mean_solver_regret"]
        + 0.1 * metrics["p95_solver_regret"]
    )


def train(
    dataset: Path, validation_dataset: Path, output_dir: Path, config: TrainConfig
) -> tuple[MinecraftPolicyModel, dict[str, object]]:
    torch.manual_seed(config.seed)
    x, values, legal = _load(dataset)
    validation_x, validation_values, validation_legal = _load(validation_dataset)
    model = MinecraftPolicyModel(
        MinecraftPolicyConfig(
            game="connect4",
            action_count=7,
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
        TensorDataset(x, values, legal),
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
            metrics = evaluate(model.eval(), validation_x, validation_values, validation_legal)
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
        for batch_x, batch_values, batch_legal in loader:
            reflected = torch.rand(len(batch_x)) < 0.5
            batch_x[reflected] = batch_x[reflected].flip(-1)
            batch_values[reflected] = batch_values[reflected].flip(1)
            batch_legal[reflected] = batch_legal[reflected].flip(1)
            logits = model(batch_x, mode="ste")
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
        "selected_epoch": best_epoch,
        "train": evaluate(model, x, values, legal),
        "validation": evaluate(model, validation_x, validation_values, validation_legal),
        "physicality": model.physicality(),
        "timing": model.timing(),
    }
    (output_dir / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return model, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("artifacts/connect4/data/positions_150k.npz"),
    )
    parser.add_argument(
        "--validation-dataset",
        type=Path,
        default=Path("artifacts/connect4/data/positions_test_disjoint_10k.npz"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/connect4/policy"))
    parser.add_argument("--relaxed-epochs", type=int, default=TrainConfig.relaxed_epochs)
    parser.add_argument("--exact-epochs", type=int, default=TrainConfig.exact_epochs)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()
    _, summary = train(
        args.dataset,
        args.validation_dataset,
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
