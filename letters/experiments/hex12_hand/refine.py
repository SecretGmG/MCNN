"""Retrain both layers of the 12x12 network with digits drawn by hand on the grid.

The previous network read scans well but only three quarters of clean 12x12 grid
drawings: small ones, ones in a corner and blocky ones. This recipe adds hand-made
drawings from ``data/hex12/hand_drawings`` in every position on the grid.

Part of the scans is unreadable or mislabelled. A larger convolutional teacher is
trained on the same pool first, and the small network follows its judgement rather
than the raw labels, so it wastes no neurons on scribbles.

Every forward pass uses the exact integer semantics of the hardware. Gradients pass
through the rounding unchanged and through the hidden step as a sigmoid. Model
selection uses validation data only. ``test.txt`` is never read here except to keep
its rasters out of the training pool.
"""

import argparse
import sys
from pathlib import Path

import torch
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural import BinaryAffine, MonotonicActivation, Network
from torch import nn
from torch.nn import functional as F

from mcnn_letters.confidence_data import metrics, save_json, sha
from mcnn_letters.hand_drawings import DRAWINGS, load_drawings, load_strokes

sys.path.insert(0, str(Path(__file__).parents[1] / "hex12_margin"))
import refine as margin  # noqa: E402  (shared data loading and evaluation)

PARENT = Path(__file__).with_name("parent") / "network.json"
TEACHER = Path(__file__).with_name("teacher.pt")
VALIDATION_PER_CLASS = 4
# Draws per batch: scan, stroke, grid, grid styles, regression, noise, other, hand, styled.
MIX = (320, 256, 192, 96, 4, 80, 64, 160, 224)
TEACHER_MIX = (256, 192, 64, 96, 4, 48, 64, 128, 128)


def crop(image):
    rows, columns = image.any(1).nonzero()[:, 0], image.any(0).nonzero()[:, 0]
    return image[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def stretched(image):
    """Repeat a row or column, or drop one that equals its neighbour."""
    yield image
    for flip in (False, True):
        x = image.T if flip else image
        for i in range(len(x)):
            taller = torch.cat([x[: i + 1], x[i:]])
            if len(taller) <= 12:
                yield taller.T if flip else taller
            if i and torch.equal(x[i], x[i - 1]) and len(x) > 5:
                shorter = torch.cat([x[:i], x[i + 1 :]])
                yield shorter.T if flip else shorter


def positions(image):
    height, width = image.shape
    for top in range(13 - height):
        for left in range(13 - width):
            out = torch.zeros(12, 12, dtype=torch.uint8)
            out[top : top + height, left : left + width] = image
            yield out


def drawing_pool(images, labels, reserved, generator, size=192):
    """The same number of stretched and moved variants for every drawing."""
    pool = []
    for image in images:
        shapes = {tuple(map(tuple, s.tolist())) for s in stretched(crop(image))}
        shapes |= {
            tuple(map(tuple, t.tolist()))
            for s in list(shapes)
            for t in stretched(torch.tensor(s, dtype=torch.uint8))
        }
        rows = [
            list(positions(torch.tensor(s, dtype=torch.uint8))) for s in sorted(shapes)
        ]
        picks = []
        while len(picks) < size:
            group = rows[torch.randint(len(rows), (), generator=generator)]
            x = group[torch.randint(len(group), (), generator=generator)]
            if x.numpy().tobytes() not in reserved:
                picks.append(x)
        pool.append(torch.stack(picks))
    return torch.cat(pool).flatten(1).float(), labels.repeat_interleave(size)


def draw(train, mix):
    """A batch of rows from every pool, with all columns the pools have."""
    picks = [
        torch.randint(0, len(p[1]), (size,)) for p, size in zip(train, mix, strict=True)
    ]
    return [
        torch.cat([column[ix] for column, ix in zip(columns, picks)])
        for columns in zip(*train)
    ]


def hold_out(labels, generator):
    """Mark a few drawings of every class for validation."""
    held = torch.zeros(len(labels), dtype=torch.bool)
    for label in range(16):
        own = (labels == label).nonzero()[:, 0]
        order = torch.randperm(len(own), generator=generator)
        held[own[order[:VALIDATION_PER_CLASS]]] = True
    return held


def teacher_model():
    def block(a, b):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

    return nn.Sequential(
        nn.Unflatten(1, (1, 12, 12)),
        *block(1, 32),
        *block(32, 32),
        nn.MaxPool2d(2),
        *block(32, 64),
        *block(64, 64),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(576, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 17),
    )


def train_teacher(train, val, path, steps):
    """Seventeen classes: the digits and "nothing readable"."""
    model = teacher_model()
    if path.is_file():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 6e-3, total_steps=steps)
    for step in range(steps):
        x, y = draw(train, TEACHER_MIX)
        loss = F.cross_entropy(
            model(x), torch.where(y < 0, 16, y), label_smoothing=0.05
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        found = {
            k: model(x).argmax(1) == torch.where(y < 0, 16, y)
            for k, (x, y) in val.items()
        }
    print(
        "teacher",
        {k: round(float(v.float().mean()), 3) for k, v in found.items()},
        flush=True,
    )
    torch.save(model.state_dict(), path)
    return model


def ste_round(p):
    return p.round().detach() + (p - p.detach())


def hidden_bits(x, w, c, tau=None):
    pre = F.linear(x, w, c)
    hard = (pre > 0).float()
    if tau is None:
        return hard
    soft = torch.sigmoid(pre / tau)
    return hard + (soft - soft.detach())


@torch.no_grad()
def evaluate(data, params, levels):
    w, c, u, k = (p.detach().round() for p in params)
    out = {}
    for key, (x, y) in data.items():
        z = F.linear(hidden_bits(x, w, c), u, k)
        out[key] = metrics((z[:, :, None] > levels).sum(2), y)
    return out


def objective(stats):
    """Drawings on the grid count most, since that is how the machine is used."""
    accuracy = {k: s["accuracy"] for k, s in stats.items() if "accuracy" in s}
    drawn = (accuracy["human"] + accuracy["frozen"] + accuracy["grid"]) / 3
    return (
        accuracy["scan"]
        + accuracy["stroke"]
        + 0.5 * accuracy["hand"]
        + accuracy["styled"]
        + drawn
        - 0.15 * stats["noise"]["false_accept_rate"]
        - 0.10 * stats["other"]["false_accept_rate"]
    )


def main(args):
    torch.set_num_threads(args.threads)
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train, val, overlap, version = margin.inputs()

    generator = torch.Generator().manual_seed(1)
    files = sorted(p.name for p in DRAWINGS.glob("train_*.txt"))
    images, labels = (torch.cat(v) for v in zip(*map(load_drawings, files)))
    held = hold_out(labels, generator)
    reserved = {x.byte().numpy().tobytes() for x, _ in val.values() for x in x}
    reserved |= {x.numpy().tobytes() for x in load_drawings("test.txt")[0]}
    reserved |= {x.numpy().tobytes() for x in images[held]}
    # Validate every held drawing in several places, not just where it was drawn.
    val["hand"] = drawing_pool(images[held], labels[held], set(), generator, size=16)
    train.append(drawing_pool(images[~held], labels[~held], reserved, generator))

    # The same for drawings in the author's own style, each with both pens.
    pairs, labels = load_strokes("strokes.txt")
    held = hold_out(labels, generator)
    for keep, size in ((held, 16), (~held, 96)):
        pool = drawing_pool(
            pairs[keep].flatten(0, 1),
            labels[keep].repeat_interleave(2),
            set() if size == 16 else reserved,
            generator,
            size=size,
        )
        if size == 16:
            val["styled"] = pool
            reserved |= {x.numpy().tobytes() for x in pairs[keep].flatten(0, 1)}
        else:
            train.append(pool)

    teacher = train_teacher(train, val, args.teacher, args.teacher_steps)
    if not args.steps:
        return
    with torch.no_grad():
        targets = [
            torch.cat([teacher(part).softmax(1)[:, :16] for part in x.split(4096)])
            for x, _ in train
        ]
    # Keep the label where the teacher finds it plausible, drop unreadable scans.
    for i, (x, y) in enumerate(train):
        good = y >= 0
        trust = torch.ones(len(y), dtype=torch.bool)
        if i in (0, 1):
            trust[good] = targets[i][good].gather(1, y[good, None])[:, 0] > args.trust
        print(i, len(y), "kept", int(trust.sum()), flush=True)
        # The teacher's opinion among the sixteen digits.
        soft = targets[i][trust]
        train[i] = x[trust], y[trust], soft / soft.sum(1, keepdim=True).clamp(min=1e-9)
    graph = Network.load(args.start)
    a, h, b, t = graph.modules
    levels = torch.tensor(t.thresholds[0])
    params = [
        torch.tensor(v, dtype=torch.float32).requires_grad_()
        for v in (a.weights, a.bias, b.weights, b.bias)
    ]
    baseline = evaluate(val, params, levels)
    print("start", round(objective(baseline), 4), short(baseline), flush=True)
    groups = [
        {"params": params[:1], "lr": args.lr},
        {"params": params[1:2], "lr": args.lr},
        {"params": params[2:3], "lr": args.lr},
        {"params": params[3:], "lr": 2 * args.lr},
    ]
    optimizer = torch.optim.Adam(groups)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.1
    )
    best = None
    for step in range(1, args.steps + 1):
        x, y, soft = draw(train, args.mix)
        w, c, u, k = (ste_round(p) for p in params)
        z = F.linear(hidden_bits(x, w, c, tau=args.tau), u, k)
        good = y >= 0
        target = z[good].gather(1, y[good, None]).squeeze(1)
        rivals = z[good].masked_fill(F.one_hot(y[good], 16).bool(), -10000.0)
        loss = (
            (1 - args.distill) * F.cross_entropy(z[good] / 18, y[good])
            + args.distill * F.cross_entropy(z[good] / 18, soft[good])
            + 0.35 * F.softplus((-target - 32) / 16).mean()
            + 0.12 * F.softplus((rivals.max(1).values + 60) / 16).mean()
            + 0.13 * F.softplus((z[~good].max(1).values + 96) / 14).mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            # The hardware's weight range, and silence on an empty screen.
            params[0].clamp_(-15, 15)
            params[1].clamp_(max=0)
            params[2].clamp_(-15, 15)
            params[3].clamp_(max=-84)
        if step % args.eval_every == 0:
            stats = evaluate(val, params, levels)
            score = objective(stats)
            if best is None or score > best[0]:
                best = score, step, [p.detach().round().clone() for p in params], stats
            if step % (10 * args.eval_every) == 0:
                print(step, round(score, 4), short(stats), flush=True)
    score, step, params, stats = best
    w, c, u, k = (v.int().tolist() for v in params)
    out = Network(
        graph.input,
        [
            BinaryAffine(a.name, tuple(map(tuple, w)), tuple(c)),
            h,
            BinaryAffine(b.name, tuple(map(tuple, u)), tuple(k)),
            MonotonicActivation(t.name, t.thresholds),
        ],
        name=graph.name,
        metadata={**graph.metadata, "refinement": "hand_drawings_v1"},
    )
    assert not any(out.evaluate([0] * 144))
    out.save(args.directory / "network.json")
    save_json(args.directory / "layout.json", plan_stack((144, 128, 16)).to_dict())
    save_json(
        args.directory / "metrics.json",
        dict(
            step=step, objective=score, validation=stats, baseline_validation=baseline
        ),
    )
    save_json(
        args.directory / "training_source.json",
        dict(
            recipe="hand_drawings_v1",
            recipe_sha256=sha(__file__),
            torch_version=str(torch.__version__),
            parent_sha256=sha(args.start),
            selected_sha256=sha(args.directory / "network.json"),
            selection_step=step,
            hyperparameters={
                key: getattr(args, key)
                for key in ("seed", "steps", "lr", "tau", "mix", "distill", "trust")
            },
            drawings_sha256={f: sha(DRAWINGS / f) for f in (*files, "strokes.txt")},
            removed_training_overlaps=overlap,
            collection_version=version,
            thresholds=levels.tolist(),
            test_used_for_selection=False,
        ),
    )
    print("selected", step, round(score, 4), short(stats))


def short(stats):
    return {
        k: round(s.get("accuracy", s["accepted"] / s["total"]), 3)
        for k, s in stats.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--start", type=Path, default=PARENT)
    parser.add_argument("--seed", type=int, default=408)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--tau", type=float, default=5.0)
    parser.add_argument("--teacher", type=Path, default=TEACHER, help="cached weights")
    parser.add_argument("--teacher-steps", type=int, default=2000)
    parser.add_argument("--distill", type=float, default=0.9)
    parser.add_argument("--trust", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--mix", type=int, nargs=9, default=MIX)
    main(parser.parse_args())
