"""Train point-calibrated Q and value heads with strictly binary hidden layers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from data import orders
from equivariance import D4Projection
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural.search.policy_value import RawPolicyValue
from mcnn_neural.sharpening import SharpenedNetwork, SharpeningSchedule
from torch.nn import functional as F

GAIN = 4.0


def read(path, split, area, utility="disc_margin"):
    with np.load(path) as source:
        mask = source["split"] == split
        x = torch.tensor(source["x"][mask], dtype=torch.int64)
        q = torch.tensor(source["q"][mask], dtype=torch.float64)
        result = {
            "x": x,
            "q": q / area,
            "legal": q > -999,
            "value": torch.tensor(source["value"][mask], dtype=torch.float64) / area,
            "empty": torch.tensor(source["empty"][mask], dtype=torch.int64),
        }

    if utility == "wdl":
        metadata = json.loads(path.with_suffix(".json").read_text())
        horizon = (
            metadata.get("teacher_depth", metadata.get("depth", 0))
            + metadata["exact_empty"]
        )
        exact = result["empty"] <= horizon
        result["q"] = torch.where(
            exact[:, None], result["q"].sign(), (result["q"] * area / 4).tanh()
        )
        result["value"] = torch.where(
            exact, result["value"].sign(), (result["value"] * area / 4).tanh()
        )
    return result


def graph_from(model, args, step):
    head = model.layers[-1]
    offset = float((head.raw_parameters()[1] - head.bias)[0].detach())
    area = args.size**2
    return model.to_network(
        args.output.name,
        {
            "game": f"reversi{args.size}",
            "board_size": args.size,
            "readout": "raw",
            "policy_outputs": area + 1,
            "value_index": area + 1,
            "value_offset": offset,
            "value_gain": GAIN,
            "value_bounds": [-0.99, 0.99] if args.utility == "wdl" else [-1, 1],
            "q_gain": GAIN,
            "q_offset": offset,
            "utility": args.utility,
            "policy_semantics": "predicted " + args.utility,
            "training_step": step,
            "data_sha256": args.data_sha256,
        },
        output_width=area + 2,
    )


@torch.no_grad()
def measure(graph, data, area):
    adapter = RawPolicyValue(graph, lambda x: x)
    pred = adapter.predict(data["x"].numpy())
    policy = torch.tensor([p.policy for p in pred], dtype=torch.float64)
    values = torch.tensor([p.value for p in pred], dtype=torch.float64)
    chosen = policy.masked_fill(~data["legal"], -1e9).argmax(1)
    selected = data["q"].gather(1, chosen[:, None]).flatten()
    best = data["q"].masked_fill(~data["legal"], -1e9).max(1).values
    qpred = (policy - adapter.value_offset) / GAIN
    qvalues = (
        qpred.masked_fill(~data["legal"], -1e9)
        .max(1)
        .values.clamp(*adapter.value_bounds)
    )
    factor = 1 if graph.metadata.get("utility") == "wdl" else area
    regret = factor * (best - selected)
    result = {
        "positions": len(chosen),
        "teacher_best_agreement": float((regret.abs() < 1e-5).double().mean()),
        "mean_teacher_regret": float(regret.mean()),
        "value_rmse": float((values - data["value"]).square().mean().sqrt() * factor),
        "qmax_rmse": float((qvalues - data["value"]).square().mean().sqrt() * factor),
    }

    suffix = "wdl" if graph.metadata.get("utility") == "wdl" else "discs"
    result[f"value_rmse_{suffix}"] = result["value_rmse"]
    result[f"qmax_rmse_{suffix}"] = result["qmax_rmse"]
    result[
        "mean_teacher_wdl_regret" if suffix == "wdl" else "mean_teacher_disc_regret"
    ] = result["mean_teacher_regret"]
    return result


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    area = args.size**2
    training, valid = (
        read(args.data, 0, area, args.utility),
        read(args.data, 1, area, args.utility),
    )
    # Selection subset is frozen independently of candidate weights.
    ids = torch.randperm(len(valid["x"]), generator=torch.Generator().manual_seed(874))[
        :1024
    ]
    valid = {k: v[ids] for k, v in valid.items()}
    maps = torch.tensor(
        np.concatenate((orders(args.size), np.full((8, 1), area)), axis=1)
    )
    layout = plan_stack((2 * area, *args.hidden, 4 * ((area + 5) // 4)), output_max=1)
    model = SharpenedNetwork(
        layout,
        carry_width=2 * area if args.carry and args.hidden else 0,
        raw_output=True,
    )
    symmetry = D4Projection(model, args.size) if args.equivariant else None
    if symmetry is not None:
        symmetry.project()
    schedule = SharpeningSchedule(
        warmup=0.1, finish=0.6, quantize_start=0.5, quantize_finish=0.7
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    gen = torch.Generator().manual_seed(args.seed + 71)
    counts = torch.bincount(training["empty"])
    weights = counts[training["empty"]].double().rsqrt()
    args.output.mkdir(parents=True, exist_ok=True)
    args.data_sha256 = hashlib.sha256(args.data.read_bytes()).hexdigest()
    (args.output / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    (args.output / "layout.json").write_text(
        json.dumps(layout.to_dict(), indent=2) + "\n"
    )
    started = time.monotonic()
    best = math.inf
    with (args.output / "progress.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            progress = step / args.steps
            if step % args.every == 0 or step == args.steps:
                model.eval()
                graph = graph_from(model, args, step)
                metrics = measure(graph, valid, area)
                record = {
                    "step": step,
                    "seconds": time.monotonic() - started,
                    **metrics,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    args.size,
                    args.output.name,
                    step,
                    round(metrics["mean_teacher_regret"], 2),
                    round(metrics["value_rmse"], 2),
                    round(record["seconds"], 1),
                    flush=True,
                )
                selection = (
                    metrics["mean_teacher_regret"]
                    + 0.25 * metrics[f"{args.select_readout}_rmse"]
                )
                if progress >= 0.25 and selection < best:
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
                    0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
                )
            ids = torch.multinomial(
                weights, args.batch, replacement=True, generator=gen
            )
            order = maps[torch.randint(8, (len(ids),), generator=gen)]
            pos = order[:, :area]
            features = torch.cat((pos, pos + area), 1)
            x = training["x"][ids].gather(1, features)
            q = training["q"][ids].gather(1, order)
            legal = training["legal"][ids].gather(1, order)
            raw = model(x, progress=progress, schedule=schedule)
            offset = (model.layers[-1].raw_parameters()[1] - model.layers[-1].bias)[0]
            scores = (raw - offset) / GAIN
            logits = (scores[:, : area + 1] / args.temperature).masked_fill(
                ~legal, -1e6
            )
            target = (q / args.temperature).masked_fill(~legal, -1e6).softmax(1)
            policy = -(target * logits.log_softmax(1)).sum(1).mean()
            qloss = ((scores[:, : area + 1] - q).square() * legal).sum() / legal.sum()
            value = F.mse_loss(scores[:, area + 1], training["value"][ids])
            consistency = F.mse_loss(
                scores[:, area + 1],
                scores[:, : area + 1].masked_fill(~legal, -1e6).max(1).values,
            )
            loss = (
                policy
                + args.q_weight * qloss
                + args.value_weight * value
                + 0.5 * consistency
            )
            optimizer.zero_grad()
            loss.backward()
            if symmetry is not None:
                symmetry.project(grad=True)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            model.project()
            if symmetry is not None:
                symmetry.project()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=[6, 8], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hidden", type=int, nargs="*", default=[128])
    p.add_argument("--carry", action="store_true")
    p.add_argument("--equivariant", action="store_true")
    p.add_argument("--utility", choices=["disc_margin", "wdl"], default="disc_margin")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--temperature", type=float, default=0.12)
    p.add_argument("--q-weight", type=float, default=4)
    p.add_argument("--value-weight", type=float, default=4)
    p.add_argument("--select-readout", choices=["value", "qmax"], default="value")
    args = p.parse_args()
    if min(args.temperature, args.q_weight, args.value_weight) <= 0:
        p.error("loss weights and temperature must be positive")
    if min(args.steps, args.every, args.batch) < 1:
        p.error("counts must be positive")
    train(args)


if __name__ == "__main__":
    main()
