"""Train and evaluate dense folded policies on a game-separated 7x7 Go dataset."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mcnn.tasks.go import AREA, BOARD_SIZE, PHYSICAL_WIDTH, POLICY_OUTPUTS
from mcnn_binary.v2.stack import plan_stack, validate_geometry
from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network
from mcnn_neural.folded import export_folded
from mcnn_neural.folded_training import FoldedNetwork

from features import augment_features

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "ternary/data/go_7x7.npz"


def load_data(path, target="policy", training_positions=None):
    with np.load(path) as data:
        if "split" in data:
            masks = tuple(data["split"] == split for split in (0, 1, 2))
        else:
            games = np.unique(data["game_id"])
            is_test = np.isin(data["game_id"], games[::10])
            is_valid = np.isin(data["game_id"], games[5::10])
            masks = (~is_test & ~is_valid, is_valid, is_test)
        if training_positions is not None:
            train_rows = np.flatnonzero(masks[0])
            if not 0 < training_positions <= len(train_rows):
                raise ValueError(f"training positions must be in 1..{len(train_rows)}")
            masks = (train_rows[:training_positions], *masks[1:])
        source = tuple(torch.from_numpy(data[k]) for k in ("x", target, "legal"))
        return tuple(tuple(value[mask] for value in source) for mask in masks)


def symmetries():
    board = torch.arange(AREA).view(BOARD_SIZE, BOARD_SIZE)
    return torch.stack([
        torch.rot90(board.flip(1) if reflection else board, turns).flatten()
        for reflection in (False, True) for turns in range(4)
    ])


def augment(x, target, legal, table, rng):
    positions = table[torch.randint(len(table), (len(x),), generator=rng)]
    x = x.clone()
    for start in (0, AREA, PHYSICAL_WIDTH, PHYSICAL_WIDTH + AREA):
        if start < x.shape[1]:
            x[:, start:start + AREA] = x[:, start:start + AREA].gather(1, positions)
    return (
        x,
        torch.cat((target[:, :AREA].gather(1, positions), target[:, AREA:]), 1),
        torch.cat((legal[:, :AREA].gather(1, positions), legal[:, AREA:]), 1),
    )


def logits(output, nibbles):
    high = output[:, :POLICY_OUTPUTS]
    if not nibbles:
        return high * 0.55
    low = output[:, POLICY_OUTPUTS:2 * POLICY_OUTPUTS]
    return high * 0.55 + (0.55 / 16) * low + 0.25 * (low - low.detach())


def policy_loss(scores, target, legal):
    return -(target * F.log_softmax(scores.masked_fill(~legal.bool(), -1e6), dim=1)).sum(1).mean()


@torch.no_grad()
def evaluate(model, split, nibbles):
    model.eval()
    x, target, legal = split
    scores = torch.cat([logits(model(batch), nibbles) for batch in x.split(256)])
    chosen = scores.masked_fill(~legal.bool(), -1e6).argmax(1)
    return {
        "cross_entropy": float(policy_loss(scores, target, legal)),
        "top1": float((chosen == target.argmax(1)).double().mean()),
        "teacher_probability_retained": float(
            (target.gather(1, chosen[:, None]).flatten() / target.amax(1)).mean()
        ),
    }


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    splits = load_data(args.data, args.target, args.training_positions)
    if args.atari_inputs:
        splits = tuple((augment_features(x), policy, legal) for x, policy, legal in splits)
    train_data, validation, test = splits
    width = 100 if args.nibbles else 52
    layout = plan_stack((train_data[0].shape[1], *args.hidden, width))
    validate_geometry(layout)
    model = FoldedNetwork(layout)
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(0, 1.3)
            layer.bias.fill_(-1 if layer.idle_low else 12)
            layer.gaps.fill_(2)
    if args.start:
        old = Network.load(args.start)
        hidden = args.hidden[0]
        identity = tuple(map(tuple, (6 * torch.eye(hidden, dtype=torch.int64)).tolist()))
        graph = Network(old.input, old.modules[:2], name=old.name)
        for index in range(len(args.hidden) - 1):
            graph.add(BinaryAffine(f"identity{index}", identity, (-2,) * hidden))
            graph.add(MonotonicActivation(f"step{index}", ((0,),) * hidden))
        for module in old.modules[-2:]:
            graph.add(module)
        model.initialize_from(graph)
    table = symmetries()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=args.lr * .1
    )
    best_loss = evaluate(model, validation, args.nibbles)["cross_entropy"]
    best = copy.deepcopy(model.state_dict())
    history = []
    for epoch in range(args.epochs):
        model.train()
        for ids in torch.randperm(len(train_data[0]), generator=rng).split(args.batch):
            x, target, legal = augment(*(d[ids] for d in train_data), table, rng)
            loss = policy_loss(logits(model(x), args.nibbles), target, legal)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            with torch.no_grad():
                for layer in model.layers:
                    layer.weight.clamp_(-15, 15)
        scheduler.step()
        metric = evaluate(model, validation, args.nibbles)
        history.append(metric)
        if metric["cross_entropy"] < best_loss:
            best_loss = metric["cross_entropy"]
            best = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(epoch + 1, metric, flush=True)

    model.load_state_dict(best)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "board_size": BOARD_SIZE, "pass_move": AREA, "legal_mask": "external",
        "score_encoding": "high * 16 + low" if args.nibbles else "hex",
        "active_moves": POLICY_OUTPUTS,
        "atari_inputs": args.atari_inputs,
    }
    network = model.to_network("go7-folded", metadata)
    network.save(args.output / "network.json")
    result = {
        "widths": layout.widths, "seed": args.seed, "epochs": args.epochs,
        "target": args.target, "training_positions": len(train_data[0]),
        "nibbles": args.nibbles, "validation": evaluate(model, validation, args.nibbles),
        "test": evaluate(model, test, args.nibbles), "history": history,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.export:
        export_folded(network, args.output / "network.schem", layout=layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE)
    parser.add_argument("--training-positions", type=int)
    parser.add_argument("--target", choices=("policy", "search_policy"), default="policy")
    parser.add_argument("--hidden", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--lr", type=float, default=0.012)
    parser.add_argument("--nibbles", action="store_true")
    parser.add_argument("--atari-inputs", action="store_true")
    parser.add_argument("--start", type=Path)
    parser.add_argument("--export", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
