"""Train raw policy/value Go models with binary hidden activations and ±15 weights."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from data import augment, prepare
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork, SharpeningSchedule
from torch.nn import functional as F

GAIN = 4.0


def graph_from(model, name, step):
    head = model.layers[-1]
    offset = float((head.raw_parameters()[1] - head.bias)[0].detach())
    return model.to_network(
        name,
        {
            "game": "go5",
            "board_size": 5,
            "komi": 0,
            "readout": "raw",
            "policy_outputs": 26,
            "value_index": 26,
            "value_offset": offset,
            "value_gain": GAIN,
            "value_scale": "mover-relative raw area / 25",
            "training_step": step,
            "input_encoding": "own25,other25,previous pass,pad",
        },
        output_width=27,
    )


@torch.no_grad()
def measure(graph, data):
    adapter = RawPolicyValue(graph, lambda state: state)
    predictions = []
    for x in data["x"].split(512):
        predictions.extend(adapter.predict(x.numpy()))
    logits = torch.tensor(
        [p.policy for p in predictions], dtype=torch.float64
    ).masked_fill(~data["legal"], -1e6)
    values = torch.tensor([p.value for p in predictions], dtype=torch.float64)
    losses = -(data["policy"] * logits.log_softmax(1)).sum(1)
    squared = (values - data["value"]).square()
    domains = [
        data["fresh"] == flag for flag in (False, True) if (data["fresh"] == flag).any()
    ]
    loss = float(torch.stack([losses[mask].mean() for mask in domains]).mean())
    rmse = float(
        torch.stack([squared[mask].mean() for mask in domains]).mean().sqrt() * 25
    )
    selected = logits.argmax(1)
    return {
        "policy_loss": loss,
        "teacher_top1": float((selected == data["policy"].argmax(1)).double().mean()),
        "teacher_mass": float(data["policy"].gather(1, selected[:, None]).mean()),
        "value_rmse_points": rmse,
    }


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    training, valid, _ = prepare()
    # A fixed validation subset avoids repeatedly converting all training rows.
    old_ids = torch.where(~valid["fresh"])[0]
    order = torch.randperm(len(old_ids), generator=torch.Generator().manual_seed(5112))[
        :1024
    ]
    ids = torch.cat((old_ids[order], torch.where(valid["fresh"])[0]))
    valid = {k: v[ids] for k, v in valid.items()}
    layout = plan_stack((52, *args.hidden, 28), output_max=1)
    model = SharpenedNetwork(
        layout, carry_width=52 if args.carry and args.hidden else 0, raw_output=True
    )
    schedule = SharpeningSchedule(
        warmup=0.10, finish=0.60, quantize_start=0.50, quantize_finish=0.70
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    generator = torch.Generator().manual_seed(args.seed + 71)
    phase = (training["stones"] // 5).clamp(max=5)
    counts = torch.bincount(phase)
    weights = counts[phase].double().rsqrt()
    if training["fresh"].any():
        fresh = training["fresh"]
        base = weights * (~fresh)
        added = weights * fresh
        weights = 0.75 * base / base.sum() + 0.25 * added / added.sum()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    (args.output / "layout.json").write_text(
        json.dumps(layout.to_dict(), indent=2) + "\n"
    )
    best = math.inf
    started = time.monotonic()
    with (args.output / "progress.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            progress = step / args.steps
            if step % args.every == 0 or step == args.steps:
                model.eval()
                graph = graph_from(model, args.output.name, step)
                metrics = measure(graph, valid)
                row = dict(step=step, seconds=time.monotonic() - started, **metrics)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    args.output.name,
                    step,
                    round(metrics["policy_loss"], 3),
                    round(metrics["teacher_top1"], 3),
                    round(metrics["value_rmse_points"], 2),
                    flush=True,
                )
                selection = metrics["policy_loss"] + 0.05 * metrics["value_rmse_points"]
                if progress >= 0.2 and selection < best:
                    best = selection
                    graph.save(args.output / "network.json")
                    (args.output / "validation.json").write_text(
                        json.dumps(row, indent=2) + "\n"
                    )
                    torch.save(model.state_dict(), args.output / "training_state.pt")
            if step == args.steps:
                break
            model.train()
            for p in optimizer.param_groups:
                p["lr"] = args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
            sample = torch.multinomial(
                weights, args.batch, replacement=True, generator=generator
            )
            x, target, legal, value = augment(training, sample, generator)
            raw = model(x, progress=progress, schedule=schedule)
            offset = (model.layers[-1].raw_parameters()[1] - model.layers[-1].bias)[0]
            centered = raw - offset
            logits = centered[:, :26].masked_fill(~legal, -1e6)
            policy_loss = -(target * logits.log_softmax(1)).sum(1).mean()
            value_loss = F.mse_loss(centered[:, 26] / GAIN, value)
            loss = policy_loss + 4 * value_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            model.project()
    print("saved", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", nargs="*", type=int, default=[96])
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--every", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
