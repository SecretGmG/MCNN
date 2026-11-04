"""Train and export a single-pass 7x7 Minecraft Go policy."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mcnn.portable import portable_model, save_portable_model
from mcnn.tasks.go import (
    AREA,
    BOARD_SIZE,
    KOMI,
    PHYSICAL_WIDTH,
    POLICY_OUTPUTS,
    build_go_network,
)
from mcnn.training import clamp_network_, set_quantization_schedule


def symmetry_maps() -> torch.Tensor:
    maps = []
    for transform in range(8):
        values = []
        for index in range(AREA):
            row, column = divmod(index, BOARD_SIZE)
            if transform >= 4:
                column = BOARD_SIZE - 1 - column
            for _ in range(transform % 4):
                row, column = column, BOARD_SIZE - 1 - row
            values.append(row * BOARD_SIZE + column)
        maps.append(values)
    return torch.tensor(maps, dtype=torch.long)


SYMMETRY = symmetry_maps()


def transform_batch(
    x: torch.Tensor,
    policy: torch.Tensor,
    legal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    transforms = torch.randint(0, 8, (len(x),))
    output_x = x.clone()
    output_policy = policy.clone()
    output_legal = legal.clone()
    for transform in range(8):
        rows = transforms == transform
        if not rows.any():
            continue
        mapping = SYMMETRY[transform]
        inverse = torch.argsort(mapping)
        output_x[rows, :AREA] = x[rows, :AREA][:, inverse]
        output_x[rows, AREA : 2 * AREA] = x[rows, AREA : 2 * AREA][:, inverse]
        output_policy[rows, :AREA] = policy[rows, :AREA][:, inverse]
        output_legal[rows, :AREA] = legal[rows, :AREA][:, inverse]
    return output_x, output_policy, output_legal


def policy_logits(network, x: torch.Tensor, mode: str) -> torch.Tensor:
    output = network(x, mode=mode)
    high = output[:, :POLICY_OUTPUTS]
    low = output[:, POLICY_OUTPUTS : 2 * POLICY_OUTPUTS]
    low_value = low / 16.0
    if mode != "exact":
        # Preserve nibble inference while preventing a 16x weaker low-bit gradient.
        low_value = low_value + (15.0 / 16.0) * (low - low.detach())
    return high + low_value


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * F.log_softmax(logits, dim=1)).sum(1).mean()


@torch.no_grad()
def evaluate(network, x, policy, legal) -> dict[str, float]:
    logits = policy_logits(network, x, "exact").masked_fill(~legal, -1e9)
    target_best = policy.argmax(1)
    prediction = logits.argmax(1)
    target_score = policy.gather(1, prediction[:, None]).squeeze(1)
    optimum = policy.max(1).values
    return {
        "cross_entropy": float(soft_cross_entropy(logits, policy)),
        "top1_agreement": float((prediction == target_best).float().mean()),
        "teacher_probability_retained": float((target_score / optimum.clamp_min(1e-8)).mean()),
        "illegal_rate_before_filter": float(
            (~legal.gather(1, policy_logits(network, x, "exact").argmax(1)[:, None]))
            .float()
            .mean()
        ),
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    data = np.load(args.data)
    x = torch.from_numpy(data["x"]).float()
    policy = torch.from_numpy(data["policy"]).float()
    legal = torch.from_numpy(data["legal"]).bool()
    game_id = data["game_id"]
    unique_games = np.unique(game_id)
    test_games = unique_games[::10]
    validation_games = unique_games[5::10]
    is_test = torch.from_numpy(np.isin(game_id, test_games))
    is_validation = torch.from_numpy(np.isin(game_id, validation_games))
    train_indices = torch.where(~is_test & ~is_validation)[0]
    validation_indices = torch.where(is_validation)[0]
    test_indices = torch.where(is_test)[0]

    network = build_go_network()
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=3e-4)
    generator = torch.Generator().manual_seed(args.seed)
    steps_per_epoch = (len(train_indices) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    history = []
    best_state = None
    best_cross_entropy = float("inf")
    step = 0
    for epoch in range(args.epochs):
        order = train_indices[torch.randperm(len(train_indices), generator=generator)]
        network.train()
        mean_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            batch_x, batch_policy, batch_legal = transform_batch(
                x[indices], policy[indices], legal[indices]
            )
            amount = set_quantization_schedule(
                network,
                step / max(total_steps - 1, 1),
                start=0.12,
                finish=0.82,
                hot_temperature=2.8,
                cold_temperature=0.3,
            )
            optimizer.param_groups[0]["lr"] = args.lr * (1.0 - 0.78 * amount)
            optimizer.zero_grad(set_to_none=True)
            logits = policy_logits(network, batch_x, "ste")
            logits = logits.masked_fill(~batch_legal, -1e4)
            loss = soft_cross_entropy(logits, batch_policy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 4.0)
            optimizer.step()
            clamp_network_(network)
            mean_loss += float(loss.detach()) * len(indices)
            step += 1
        validation_metrics = evaluate(
            network,
            x[validation_indices],
            policy[validation_indices],
            legal[validation_indices],
        )
        row = {
            "epoch": epoch + 1,
            "loss": mean_loss / len(train_indices),
            "quantization": amount,
            **validation_metrics,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if amount >= 0.75 and validation_metrics["cross_entropy"] < best_cross_entropy:
            best_cross_entropy = validation_metrics["cross_entropy"]
            best_state = copy.deepcopy(network.state_dict())

    if best_state is not None:
        network.load_state_dict(best_state)
    network.project_().eval()
    train_metrics = evaluate(
        network, x[train_indices], policy[train_indices], legal[train_indices]
    )
    validation_metrics = evaluate(
        network,
        x[validation_indices],
        policy[validation_indices],
        legal[validation_indices],
    )
    test_metrics = evaluate(
        network, x[test_indices], policy[test_indices], legal[test_indices]
    )
    timing = network.timing(include_output_handoff=True)
    metrics = {
        "task": "single-pass 7x7 Go policy",
        "rules": "Japanese territory, no suicide, positional superko",
        "komi": KOMI,
        "score_encoding": "high_nibble * 16 + low_nibble",
        "seed": args.seed,
        "epochs": args.epochs,
        "samples": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "train": train_metrics,
        "validation": validation_metrics,
        "test": test_metrics,
        "timing": timing,
        "physicality": network.physicality(),
        "history": history,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    network.save(args.output / "model.pt")
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="ascii"
    )
    save_portable_model(
        portable_model(
            network,
            task="go_7x7",
            metadata={
                "board_size": BOARD_SIZE,
                "komi": KOMI,
                "policy_outputs": POLICY_OUTPUTS,
                "score_encoding": "nibbles",
                "timing_seconds": timing["first_result_seconds"],
            },
        ),
        args.app_model,
    )
    print(json.dumps({"train": train_metrics, "test": test_metrics}, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--data", type=Path, default=Path("data/go_7x7.npz"))
    result.add_argument("--output", type=Path, default=Path("artifacts/go_7x7"))
    result.add_argument("--app-model", type=Path, default=Path("app/models/go.json"))
    result.add_argument("--epochs", type=int, default=50)
    result.add_argument("--batch-size", type=int, default=512)
    result.add_argument("--lr", type=float, default=0.0022)
    result.add_argument("--seed", type=int, default=43)
    return result


if __name__ == "__main__":
    train(parser().parse_args())
