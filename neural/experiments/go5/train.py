"""Train folded 5×5 policies with exact binary copies and integer scores."""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from game import AREA, INPUTS, MOVES, OUTPUTS, RULES, SIZE, SYMMETRIES, WHITE, Policy
from mcnn.tasks.go import GoBoard
from mcnn_binary.v2.stack import plan_stack, validate_geometry
from mcnn_neural import Network
from mcnn_neural.builder import BinaryAffine, MonotonicActivation
from mcnn_neural.folded import binary_stages
from mcnn_neural.folded_training import FoldedNetwork
from torch import nn
from torch.nn import functional as F


def grow(source, depth):
    """Insert exact bit copies before the policy head."""
    stages = binary_stages(source)
    old_depth = len(stages) - 1
    if not 1 <= old_depth < depth:
        raise ValueError("growth needs a source with fewer hidden layers")
    graph = Network(source.input, [mod for pair in stages[:-1] for mod in pair])
    width = source.signals[-3].width
    diagonal = tuple(
        tuple(6 if i == j else 0 for j in range(width)) for i in range(width)
    )
    for index in range(old_depth, depth):
        graph.add(BinaryAffine(f"copy{index}.affine", diagonal, (-2,) * width))
        graph.add(MonotonicActivation(f"copy{index}.step", ((0,),) * width))
    for mod in stages[-1]:
        graph.add(mod)
    return graph, old_depth


class GoNetwork(FoldedNetwork):
    def __init__(self, layout, *, carry=False, copy_gradients=(), surrogate="sigmoid"):
        super().__init__(layout)
        self.carry = carry
        self.copy_gradients = set(copy_gradients)
        self.surrogate = surrogate
        self.auxiliary = nn.Linear(layout.widths[-2], AREA + 1, dtype=torch.float64)

    def activations(self, x):
        values = x.double()
        blocks = []
        for i, layer in enumerate(self.layers[:-1]):
            if self.surrogate == "sigmoid" or not self.training:
                new = layer(values)
            else:
                w, b, _ = layer.integers()
                w = w.detach() + (layer.weight - layer.weight.detach())
                b = b.detach() + (layer.bias - layer.bias.detach())
                margin = F.linear(values.index_select(1, layer.order), w, b)
                soft = 0.5 * F.softsign(margin / 4) + 0.5
                new = (margin > 0).double() + (soft - soft.detach())
            if self.training and i in self.copy_gradients:
                scaled = (6 * values - 2) / 4
                copy_proxy = (
                    scaled.sigmoid()
                    if self.surrogate == "sigmoid"
                    else 0.5 * F.softsign(scaled) + 0.5
                )
                gradient = values - copy_proxy
                new = new + (gradient - gradient.detach())
            if self.carry:
                new = torch.cat((values[:, :INPUTS], new[:, INPUTS:]), dim=1)
            values = new
            blocks.append(values)
        return blocks

    def forward(self, x):
        return self.layers[-1](self.activations(x)[-1])

    @torch.no_grad()
    def project_fixed_rows(self):
        if self.carry:
            for layer in self.layers[:-1]:
                layer.weight[:INPUTS].zero_()
                row = torch.arange(INPUTS)
                layer.weight[row, layer.order.argsort()[:INPUTS]] = 6
                layer.bias[:INPUTS].fill_(-2)
        self.layers[-1].weight[MOVES:].zero_()
        self.layers[-1].bias[MOVES:].zero_()


def read_data(path, extra=None, limit=None):
    fields = (
        "x",
        "prior",
        "search",
        "score_policy",
        "legal",
        "move_score",
        "margin",
        "ownership",
    )
    with np.load(path) as source:
        ids = [set(source["game_id"][source["split"] == split]) for split in (0, 1, 2)]
        if any(ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("rollout games overlap splits")
        sections = [
            {
                key: torch.from_numpy(source[key][source["split"] == split])
                for key in fields
            }
            for split in (0, 1, 2)
        ]
    if limit:
        if not 1 <= limit <= len(sections[0]["x"]):
            raise ValueError("training limit exceeds the base training set")
        sections[0] = {k: v[:limit] for k, v in sections[0].items()}
    if extra:
        with np.load(extra) as added:
            allowed = added["split"] == 0
            sections[0] = {
                key: torch.cat(
                    (sections[0][key], torch.from_numpy(added[key][allowed]))
                )
                for key in fields
            }
    return sections


def atari_targets(inputs):
    board = GoBoard(SIZE)
    output = torch.zeros((len(inputs), 2, AREA), dtype=torch.uint8)
    for i, features in enumerate(inputs.tolist()):
        board.cells = [
            opponent - own
            for own, opponent in zip(
                features[:AREA], features[AREA : 2 * AREA], strict=True
            )
        ]
        seen = set()
        for point, color in enumerate(board.cells):
            if not color or point in seen:
                continue
            stones, liberties = board.group(point)
            seen.update(stones)
            if len(liberties) == 1:
                output[i, int(color == WHITE), next(iter(liberties))] = 1
    return output


def masked_logits(scores, legal):
    return (scores[:, :MOVES] * 0.60).masked_fill(~legal, -1e6)


def cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=1)).sum(1).mean()


def augment(batch, indices, generator):
    table = torch.from_numpy(SYMMETRIES)
    moves = table[torch.randint(len(table), (len(indices),), generator=generator)]
    moves_pass = torch.cat((moves, torch.full((len(indices), 1), AREA)), dim=1)
    x = batch["x"][indices].clone()
    for s in (0, AREA):
        x[:, s : s + AREA] = x[:, s : s + AREA].gather(1, moves)
    return x, moves, moves_pass


@torch.no_grad()
def diagnostics(model, split):
    model.eval()
    all_scores = []
    blocks = [[] for _ in model.layers[:-1]]
    for batch in split["x"].split(512):
        states = model.activations(batch)
        all_scores.append(model.layers[-1](states[-1]))
        for vectors, state in zip(blocks, states, strict=True):
            vectors.append(state.byte())
    scores = torch.cat(all_scores)
    legal = split["legal"]
    logits = masked_logits(scores, legal)
    moved = logits.argmax(dim=1)
    chosen = moved[:, None]
    visit_mass = split["search"].gather(1, chosen).flatten()
    move_scores = split["move_score"].double()
    chosen_values = move_scores.gather(1, chosen).flatten()
    evaluated = torch.isfinite(chosen_values)
    best_values = move_scores.masked_fill(~move_scores.isfinite(), -torch.inf).amax(1)
    tied = (logits == logits.amax(1, keepdim=True)).sum(1) > 1
    result = dict(
        search_loss=float(cross_entropy(logits, split["search"])),
        prior_loss=float(cross_entropy(logits, split["prior"])),
        score_loss=float(cross_entropy(logits, split["score_policy"])),
        top1=float((moved == split["search"].argmax(1)).double().mean()),
        retained_visit_mass=float((visit_mass / split["search"].amax(1)).mean()),
        root_score_regret=float(
            (best_values[evaluated] - chosen_values[evaluated]).mean()
        )
        if evaluated.any()
        else None,
        root_score_coverage=float(evaluated.double().mean()),
        tie_rate=float(tied.double().mean()),
    )
    layers = []
    legal_bytes = np.packbits(legal.numpy(), axis=1)
    target = split["search"].numpy()
    in_bytes = np.packbits(split["x"].numpy(), axis=1)
    for block in blocks:
        values = torch.cat(block)
        means = values.double().mean(0)
        groups = defaultdict(list)
        for index, (bits, mask) in enumerate(
            zip(np.packbits(values.numpy(), axis=1), legal_bytes, strict=True)
        ):
            groups[(bits.tobytes(), mask.tobytes())].append(index)
        collisions = 0
        for indices in groups.values():
            if len(indices) < 2 or len({in_bytes[i].tobytes() for i in indices}) < 2:
                continue
            best = [
                set(np.flatnonzero(target[i] >= target[i].max() - 0.04))
                for i in indices
            ]
            if not set.intersection(*best):
                collisions += 1
        layers.append(
            dict(
                active_fraction=float(means.mean()),
                nearly_constant=int(((means < 0.01) | (means > 0.99)).sum()),
                incompatible_teacher_groups=collisions,
            )
        )
    result["layers"] = layers
    return result


def build(args):
    layout = plan_stack((INPUTS, *((args.width,) * args.depth), OUTPUTS))
    validate_geometry(layout)
    opening = None
    inserted = ()
    if args.start:
        opening = Policy(args.start)
        graph, old_depth = grow(opening.network, args.depth)
        inserted = tuple(range(old_depth, args.depth))
    if args.warm_start:
        opening = Policy(args.warm_start)
        graph = opening.network
    model = GoNetwork(
        layout,
        carry=args.mode in ("carry", "grow-carry"),
        copy_gradients=inserted if args.mode in ("grow-grad", "grow-carry") else (),
        surrogate=args.surrogate,
    )
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.normal_(0, 1.35)
            layer.bias.fill_(-1 if layer.idle_low else 12)
            layer.gaps.fill_(2)
    if opening:
        model.initialize_from(graph)
    model.project_fixed_rows()
    return model, opening, inserted


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 101)
    data, valid, test = read_data(args.data, args.extra, args.limit)
    extra_count = 0
    if args.extra:
        with np.load(args.extra) as supplement:
            extra_count = int((supplement["split"] == 0).sum())
    if args.extra and not extra_count:
        raise ValueError("supplemental dataset has no training rows")
    base_count = len(data["x"]) - extra_count
    extra_batch = round(args.batch * args.extra_fraction) if args.extra_fraction else 0
    model, opening, inserted = build(args)
    if args.tactical_aux:
        tactics = atari_targets(data["x"])
        model.tactics = nn.Linear(args.width, 2 * AREA, dtype=torch.float64)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "layout.json").write_text(
        json.dumps(model.layout.to_dict(), indent=2) + "\n"
    )
    (args.output / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    if opening:
        model.eval()
        with torch.no_grad():
            old = opening.predict(valid["x"].numpy())
            torch.testing.assert_close(
                model(valid["x"]), torch.from_numpy(old).double(), rtol=0, atol=0
            )
        print("Exact score parity with the starting checkpoint", flush=True)
        if args.freeze and inserted:
            for i, layer in enumerate(model.layers):
                if i not in inserted:
                    layer.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.002)
    best = math.inf
    saved = None
    gradient = []
    with (args.output / "validation.jsonl").open("w") as log:
        for step in range(args.steps + 1):
            if step % args.every == 0 or step == args.steps:
                result = diagnostics(model, valid)
                key = (
                    "score_loss"
                    if args.target == "score_policy"
                    else f"{args.target}_loss"
                )
                selection = (1 - args.prior_mix) * result[
                    key
                ] + args.prior_mix * result["prior_loss"]
                row = dict(step=step, **result, gradient_norm_through_layers=gradient)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if (step or opening) and selection < best:
                    best = selection
                    saved = copy.deepcopy(model.state_dict())
                    meta = dict(
                        game="go5",
                        color="white",
                        board_size=5,
                        komi=0,
                        rules=RULES,
                        features="friendly stones, opposing stones, prev pass, pad",
                        outputs="25 moves, pass, two pads",
                        teacher_target=args.target,
                        training_positions=len(data["x"]),
                        hidden=[args.width] * args.depth,
                        mode=args.mode,
                        training_step=step,
                        training_seed=args.seed,
                        prior_mix=args.prior_mix,
                    )
                    pending = args.output / "network.pending.json"
                    model.to_network("go5_white_policy", meta).save(pending)
                    pending.replace(args.output / "network.json")
                    (args.output / "validation.json").write_text(
                        json.dumps(row, indent=2) + "\n"
                    )
                    print(
                        args.output.name,
                        step,
                        round(selection, 4),
                        round(result["top1"], 3),
                        flush=True,
                    )
            if step == args.steps:
                break
            if step == args.freeze and inserted:
                model.requires_grad_(True)
            model.train()
            if extra_batch:
                ids = torch.cat(
                    (
                        torch.randint(
                            base_count, (args.batch - extra_batch,), generator=generator
                        ),
                        torch.randint(
                            base_count,
                            base_count + extra_count,
                            (extra_batch,),
                            generator=generator,
                        ),
                    )
                )
            else:
                ids = torch.randint(len(data["x"]), (args.batch,), generator=generator)
            x, moves, actions = augment(data, ids, generator)
            label = data[args.target][ids].gather(1, actions)
            if args.prior_mix:
                label = label.lerp(
                    data["prior"][ids].gather(1, actions), args.prior_mix
                )
            legal = data["legal"][ids].gather(1, actions)
            hidden = model.activations(x)[-1]
            out = model.layers[-1](hidden)
            loss = cross_entropy(masked_logits(out, legal), label)
            if args.aux:
                aux = model.auxiliary(hidden)
                margin = data["margin"][ids].double() / 15
                ownership = data["ownership"][ids].gather(1, moves).double()
                loss += args.aux * (
                    F.smooth_l1_loss(aux[:, 0], margin)
                    + F.mse_loss(aux[:, 1:].tanh(), ownership)
                )
            if args.tactical_aux:
                target = (
                    tactics[ids]
                    .gather(2, moves[:, None, :].expand(-1, 2, -1))
                    .flatten(1)
                    .double()
                )
                loss += args.tactical_aux * F.binary_cross_entropy_with_logits(
                    model.tactics(hidden), target, pos_weight=torch.tensor(3.0)
                )
            lr = args.lr * (
                0.12 + 0.88 * (1 + math.cos(math.pi * step / args.steps)) / 2
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad()
            loss.backward()
            if step % args.every == 0:
                gradient = [
                    float(layer.weight.grad.norm())
                    if layer.weight.grad is not None
                    else None
                    for layer in model.layers
                ]
            optimizer.step()
            model.project_fixed_rows()
    model.load_state_dict(saved)
    (args.output / "test.json").write_text(
        json.dumps(diagnostics(model, test), indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument(
        "--extra-fraction",
        type=float,
        default=0.0,
        help="Reserve this share of each batch for supplemental training rows",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--start", type=Path, help="Shallower checkpoint for identity growth"
    )
    p.add_argument(
        "--warm-start", type=Path, help="Checkpoint with the same architecture"
    )
    p.add_argument(
        "--mode",
        choices=("plain", "carry", "grow", "grow-grad", "grow-carry"),
        default="plain",
    )
    p.add_argument(
        "--target", choices=("prior", "search", "score_policy"), default="score_policy"
    )
    p.add_argument("--prior-mix", type=float, default=0.0)
    p.add_argument("--surrogate", choices=("sigmoid", "softsign"), default="sigmoid")
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--steps", type=int, default=6500)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=5891)
    p.add_argument("--lr", type=float, default=0.014)
    p.add_argument("--aux", type=float, default=0)
    p.add_argument("--tactical-aux", type=float, default=0)
    p.add_argument("--freeze", type=int, default=500)
    a = p.parse_args()
    if (
        a.depth < 1
        or (a.mode in ("carry", "grow-carry") and a.width < INPUTS + 4)
        or not 0 < a.steps
        or not 0 < a.every
    ):
        p.error("invalid depth, carry width or training budget")
    if not 0 <= a.extra_fraction < 1 or (a.extra_fraction and not a.extra):
        p.error("extra fraction requires supplemental data and must be in [0, 1)")
    if not 0 <= a.prior_mix <= 1:
        p.error("prior mix must lie in [0, 1]")
    if a.start and a.warm_start:
        p.error("select one source checkpoint")
    if a.mode.startswith("grow") != bool(a.start):
        p.error("growth uses --start and a grow mode together")
    train(a)


if __name__ == "__main__":
    main()
