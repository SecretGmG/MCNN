"""Train the same Go5 circuit by progressively sharpening its communications."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from game import AREA, INPUTS, MOVES, OUTPUTS, RULES
from mcnn_binary.v2.stack import plan_stack, validate_geometry
from mcnn_neural.sharpening import SharpenedNetwork, SharpeningSchedule
from torch import nn
from torch.nn import functional as F
from train import atari_targets, augment, cross_entropy, masked_logits, read_data


@torch.no_grad()
def evaluate(graph, split):
    x = split["x"]
    stages = []
    from mcnn_neural.folded import binary_stages

    for w, t in binary_stages(graph):
        stages.append(
            (
                torch.tensor(w.weights, dtype=torch.float64),
                torch.tensor(w.bias, dtype=torch.float64),
                torch.tensor(t.thresholds, dtype=torch.float64),
            )
        )
    outputs = []
    for batch in x.split(512):
        v = batch.double()
        for i, (w, b, t) in enumerate(stages):
            raw = F.linear(v, w, b)
            v = (
                raw.clamp_min(0)
                if graph.metadata.get("readout") == "raw" and i == len(stages) - 1
                else (raw.unsqueeze(-1) > t).sum(-1).double()
            )
        outputs.append(v)
    scores = torch.cat(outputs)[:, :MOVES]
    logits = masked_logits(
        scores / graph.metadata.get("output_score_scale", 1), split["legal"]
    )
    targets = 0.65 * split["score_policy"] + 0.35 * split["prior"]
    chosen = logits.argmax(1)
    ordered = logits.topk(2).values
    return dict(
        loss=float(cross_entropy(logits, targets)),
        top1=float((chosen == split["search"].argmax(1)).double().mean()),
        tie_rate=float((ordered[:, 0] == ordered[:, 1]).double().mean()),
        scores=scores,
    )


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 101)
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    data, valid, test = read_data(args.data, args.extra)
    with np.load(args.extra) as supplement:
        extra = int((supplement["split"] == 0).sum())
    nbase = len(data["x"]) - extra
    layout = plan_stack(
        (INPUTS, *(100,) * 4, OUTPUTS),
        full_weight_range=args.quantization == "restricted",
        output_max=1 if args.raw_output else 15,
    )
    validate_geometry(layout)
    model = SharpenedNetwork(layout, carry_width=INPUTS, raw_output=args.raw_output)
    schedule = SharpeningSchedule()
    auxiliaries = nn.Linear(100, AREA + 1, dtype=torch.float64)
    atari = nn.Linear(100, 2 * AREA, dtype=torch.float64)
    tactics = atari_targets(data["x"])
    # Initialize a shared smooth function magnitude across both experiments.
    optimizer = torch.optim.AdamW(
        [*model.parameters(), *auxiliaries.parameters(), *atari.parameters()],
        lr=args.lr,
        weight_decay=0.0005,
    )
    (path / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    (path / "layout.json").write_text(json.dumps(layout.to_dict(), indent=2) + "\n")
    best = math.inf
    chosen = None
    start = time.monotonic()
    held_ids = torch.arange(min(len(valid["x"]), 512))
    with (path / "progress.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            progress = step / args.steps
            if step % args.every == 0 or step == args.steps:
                model.eval()
                graph = model.to_network(
                    "go5_sharpened_policy",
                    dict(
                        game="go5",
                        color="white",
                        board_size=5,
                        komi=0,
                        rules=RULES,
                        mode="carry",
                        hidden=[100] * 4,
                        training_step=step,
                        training_seed=args.seed,
                        quantization=args.quantization,
                        features="friendly stones, opposing stones, prev pass, pad",
                        training="progressive sharpening",
                        output_head="direct scores"
                        if args.raw_output
                        else "monotonic hex",
                    ),
                    output_width=MOVES,
                )
                values = evaluate(graph, valid)
                hard_scores = values.pop("scores")
                with torch.no_grad():
                    approximate = model(
                        valid["x"][held_ids], progress=progress, schedule=schedule
                    )[:, :MOVES]
                    difference = float(
                        (
                            approximate
                            - hard_scores[held_ids].double()
                            / graph.metadata.get("output_score_scale", 1)
                        )
                        .abs()
                        .mean()
                    )
                record = dict(
                    step=step,
                    elapsed=time.monotonic() - start,
                    progress=progress,
                    layers=[
                        schedule.activation(progress, i, 5)
                        for i in range(4 if args.raw_output else 5)
                    ],
                    quantization=schedule.quantization(progress),
                    conversion_mean_error=difference,
                    **values,
                )
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    args.quantization,
                    step,
                    round(values["loss"], 4),
                    round(values["top1"], 3),
                    round(difference, 3),
                    flush=True,
                )
                # Every selected checkpoint has completed sharpening and quantization.
                if progress >= schedule.quantize_finish and values["loss"] < best:
                    best = values["loss"]
                    chosen = copy.deepcopy(model.state_dict())
                    graph.save(path / "network.json")
                    (path / "validation.json").write_text(
                        json.dumps(record, indent=2) + "\n"
                    )
                    torch.save(chosen, path / "training_state.pt")
            if step == args.steps:
                break
            model.train()
            half = round(0.30 * args.batch)
            ids = torch.cat(
                (
                    torch.randint(nbase, (args.batch - half,), generator=rng),
                    torch.randint(nbase, nbase + extra, (half,), generator=rng),
                )
            )
            x, positions, action = augment(data, ids, rng)
            y = 0.65 * data["score_policy"][ids].gather(1, action) + 0.35 * data[
                "prior"
            ][ids].gather(1, action)
            legal = data["legal"][ids].gather(1, action)
            h = model.hidden(x, progress=progress, schedule=schedule)
            score = model.layers[-1](
                h,
                hardness=schedule.activation(progress, 4, 5),
                quantization=schedule.quantization(progress),
            )
            loss = cross_entropy(masked_logits(score, legal), y)
            aux = auxiliaries(h)
            owned = data["ownership"][ids].gather(1, positions).double()
            loss += 0.1 * (
                F.smooth_l1_loss(aux[:, 0], data["margin"][ids].double() / 15)
                + F.mse_loss(aux[:, 1:].tanh(), owned)
            )
            target = (
                tactics[ids]
                .gather(2, positions[:, None, :].expand(-1, 2, -1))
                .flatten(1)
                .double()
            )
            loss += 0.1 * F.binary_cross_entropy_with_logits(
                atari(h), target, pos_weight=torch.tensor(3.0)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
            optimizer.param_groups[0]["lr"] = args.lr * (
                0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
            )
            optimizer.step()
            model.project()
    model.load_state_dict(chosen)
    from mcnn_neural import Network

    graph = Network.load(path / "network.json")
    test_metrics = evaluate(graph, test)
    test_metrics.pop("scores")
    (path / "test.json").write_text(json.dumps(test_metrics, indent=2) + "\n")
    # The exact integer simulator and the training module must match after sharpening.
    with torch.no_grad():
        normalized = model(test["x"][:512], progress=1, schedule=schedule)
    exact = evaluate(graph, {k: v[:512] for k, v in test.items()})["scores"]
    if args.raw_output:
        normalized = (normalized * graph.metadata["output_score_scale"]).round()
    agreement = float((normalized[:, :MOVES].long() == exact.long()).double().mean())
    (path / "quantization.json").write_text(
        json.dumps(
            dict(
                exact_output_agreement=agreement,
                scales=graph.metadata["quantization_scales"],
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "test",
        args.quantization,
        test_metrics,
        "exact agreement",
        agreement,
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--extra", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quantization", choices=("five_bit", "restricted"), required=True)
    p.add_argument(
        "--raw-output",
        action="store_true",
        help="train a direct-score head with a shared physical scale",
    )
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=7143)
    p.add_argument("--lr", type=float, default=0.002)
    a = p.parse_args()
    if a.steps < 1 or a.every < 1 or a.batch < 4 or a.lr <= 0:
        p.error("steps, interval, batch size and learning rate must be positive")
    train(a)


if __name__ == "__main__":
    main()
