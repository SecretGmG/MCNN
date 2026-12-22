"""Train exact-oracle policy/value models with binary hidden communications."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from data import INVERSE, augment, generate, read
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork, SharpeningSchedule
from torch.nn import functional as F


def unshifted(model, x, progress, schedule):
    raw = model(x, progress=progress, schedule=schedule)
    layer = model.layers[-1]
    offset = (layer.raw_parameters()[1] - layer.bias)[0]
    return raw - offset


def objective(scores, q, legal, values):
    logits = scores[:, :17] / 0.25
    target = (q / 0.25).masked_fill(~legal, -1e6).softmax(1)
    log_prob = logits.masked_fill(~legal, -1e6).log_softmax(1)
    policy = -(target * log_prob).sum(1).mean()
    q_error = ((scores[:, :17] - q).square() * legal).sum() / legal.sum()
    value_error = F.mse_loss(scores[:, 17], values)
    return policy + 0.5 * q_error + value_error


@torch.no_grad()
def measure(graph, data):
    model = RawPolicyValue(graph, lambda state: state)
    expanded = {key: [] for key in ("x", "q", "legal", "value", "empty")}
    group_count = len(data["x"])
    for order in INVERSE:
        features = torch.cat((order[:16], order[:16] + 16))
        expanded["x"].append(data["x"][:, features])
        expanded["q"].append(data["q"][:, order])
        expanded["legal"].append(data["legal"][:, order])
        expanded["value"].append(data["value"])
        expanded["empty"].append(data["empty"])
    data = {key: torch.cat(value) for key, value in expanded.items()}
    predictions = []
    for x in data["x"].split(512):
        predictions.extend(model.predict(x.numpy()))
    policy = torch.tensor([p.policy for p in predictions])
    value = torch.tensor([p.value for p in predictions])
    chosen = policy.masked_fill(~data["legal"], -1e9).argmax(1)
    selected = data["q"].gather(1, chosen[:, None]).flatten()
    best = data["q"].masked_fill(~data["legal"], -1e9).max(1).values
    hard = (data["empty"] >= 6) & (data["legal"].sum(1) >= 2)
    regret = 16 * (best - selected)
    return {
        "optimal_move": float((selected == best).double().mean()),
        "mean_disc_regret": float(regret.mean()),
        "value_rmse": float((value - data["value"]).square().mean().sqrt()),
        "hard_count": int(hard.sum()) // 8,
        "symmetry_views": 8,
        "position_groups": group_count,
        "hard_optimal_move": float((selected[hard] == best[hard]).double().mean()),
        "hard_disc_regret": float(regret[hard].mean()),
    }


def graph_from(model, name, step):
    layer = model.layers[-1]
    offset = float((layer.raw_parameters()[1] - layer.bias)[0].detach())
    return model.to_network(
        name,
        {
            "game": "reversi4",
            "board_size": 4,
            "policy_outputs": 17,
            "value_index": 17,
            "value_offset": offset,
            "readout": "raw",
            "input_encoding": "own 16 bits then opponent 16 bits",
            "value_scale": "mover-relative final disc margin / 16",
            "training_step": step,
        },
        output_width=18,
    )


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if not args.data.exists():
        generate(args.data)
    training, valid = read(args.data, 0), read(args.data, 1)
    layout = plan_stack((32, *args.hidden, 20), output_max=1)
    carry = 32 if args.carry and args.hidden else 0
    model = SharpenedNetwork(layout, carry_width=carry, raw_output=True)
    schedule = SharpeningSchedule(
        warmup=0.1, finish=0.60, quantize_start=0.50, quantize_finish=0.70
    )
    generator = torch.Generator().manual_seed(args.seed + 71)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    counts = torch.bincount(training["empty"])
    weights = counts[training["empty"]].double().rsqrt()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    (args.output / "layout.json").write_text(
        json.dumps(layout.to_dict(), indent=2) + "\n"
    )
    best = float("inf")
    started = time.monotonic()
    with (args.output / "progress.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            progress = step / args.steps
            if step % args.every == 0 or step == args.steps:
                model.eval()
                graph = graph_from(model, args.output.name, step)
                metrics = measure(graph, valid)
                record = dict(step=step, seconds=time.monotonic() - started, **metrics)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    args.output.name,
                    step,
                    round(metrics["hard_optimal_move"], 4),
                    round(metrics["hard_disc_regret"], 3),
                    round(metrics["value_rmse"], 3),
                    flush=True,
                )
                selection = metrics["hard_disc_regret"] + 2 * metrics["value_rmse"]
                if progress >= 0.2 and selection < best:
                    best = selection
                    graph.save(args.output / "network.json")
                    (args.output / "validation.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    torch.save(model.state_dict(), args.output / "training_state.pt")
            if step == args.steps:
                break
            model.train()
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (
                    0.10 + 0.90 * (1 + math.cos(math.pi * progress)) / 2
                )
            ids = torch.multinomial(
                weights, args.batch, replacement=True, generator=generator
            )
            x, q, legal, value = augment(training, ids, generator)
            scores = unshifted(model, x, progress, schedule)
            loss = objective(scores, q, legal, value)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            model.project()
    print("saved", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).with_name("data.npz")
    )
    parser.add_argument("--hidden", type=int, nargs="*", default=[64])
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--every", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
