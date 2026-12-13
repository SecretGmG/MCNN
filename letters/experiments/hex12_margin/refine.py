"""Quantization-aware refinement of the existing integer 12x12 network.

The cutoff is fixed, training includes hard negatives and a smooth L1 logit
anchor to the published checkpoint. Use validation scores to rank models and retain the reported training case as a regression check.
"""

import argparse
from pathlib import Path

import torch
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural import BinaryAffine, MonotonicActivation, Network
from torch.nn import functional as F

from mcnn_letters.confidence_data import (
    LETTERS,
    ROOT,
    metrics,
    save_json,
    separate_training_rasters,
    sha,
)
from mcnn_letters.dataset import prepare_current_data
from mcnn_letters.grid_supplement import regression_pool

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def inputs():
    d = load(ROOT / "frozen.pt")
    st = load(ROOT / "strokes.pt")
    extra = load(LETTERS / "data/hex12/grid_supplement.pt")
    saved = d["human_validation"]
    current, valid, version = prepare_current_data(
        include_grid_drawings=True, reserve_positions=True
    )
    d.update(
        frozen_human_validation=saved,
        train=current["splits"]["train"],
        grid=current["splits"]["grid"],
        human_validation=valid["human"],
        grid_supplement_train=extra["splits"]["train"],
        grid_challenge_validation=extra["splits"]["validation"],
        grid_challenge_test=extra["splits"]["test"],
        grid_regression_train=regression_pool(
            LETTERS / "data/hex12/grid_regressions.json"
        ),
    )
    overlap = separate_training_rasters(d, st)

    def tensors(split):
        return split["images"].flatten(1).float(), split["labels"].long()

    train = list(
        map(
            tensors,
            (
                d["train"],
                st["train"],
                d["grid"],
                d["grid_supplement_train"],
                d["grid_regression_train"],
                d["negative_train"],
                st["other_train"],
            ),
        )
    )
    val = {
        k: tensors(v)
        for k, v in dict(
            scan=d["scan_validation"],
            stroke=st["validation"],
            human=valid["human"],
            frozen=saved,
            grid=d["grid_challenge_validation"],
            noise=d["negative_validation"],
            other=st["other_validation"],
            reported=extra["regression"],
        ).items()
    }
    return train, val, overlap, version


def objective(stats):
    # Count a strict win more highly than a tie won by class order.
    gain = sum(
        (stats[k]["correct"] + 0.45 * stats[k]["strict"]) / stats[k]["total"]
        for k in ("scan", "stroke")
    )
    gain += 0.10 * stats["grid"]["accuracy"] + 0.15 * stats["human"]["accuracy"]
    gain -= (
        0.12 * stats["noise"]["false_accept_rate"]
        + 0.09 * stats["other"]["false_accept_rate"]
    )
    return gain


def eligible(stats, baseline):
    return (
        all(
            stats[k]["correct"] >= baseline[k]["correct"]
            for k in ("human", "frozen", "grid")
        )
        and stats["reported"]["strict"] == stats["reported"]["total"]
        and all(
            stats[k]["accepted"] <= baseline[k]["accepted"] for k in ("noise", "other")
        )
    )


def diagnostics(logits, thresholds):
    return {
        k: metrics((x[:, :, None] > thresholds).sum(2), y)
        for k, (x, y) in logits.items()
    }


def main(directory):
    directory.mkdir(exist_ok=True, parents=True)
    checkpoint = Path(__file__).with_name("parent") / "network.json"
    if checkpoint.resolve() == (directory / "network.json").resolve():
        raise ValueError("Choose a separate output folder")
    seed = 406
    steps = 4200
    torch.manual_seed(seed)
    train, val, overlap, version = inputs()
    graph = Network.load(checkpoint)
    a, h, b, t = graph.modules
    assert all(r == (0,) for r in h.thresholds)
    thresholds = torch.tensor(t.thresholds)
    w, c, u, k = [
        torch.tensor(v, dtype=torch.float32)
        for v in (a.weights, a.bias, b.weights, b.bias)
    ]
    params = [v.clone().requires_grad_() for v in (u, k)]

    def hidden(x):
        return (F.linear(x, w, c) > 0).float()

    features = {key: (hidden(x), y) for key, (x, y) in val.items()}

    def logits(ps):
        return {key: (F.linear(x, *ps), y) for key, (x, y) in features.items()}

    optimizer = torch.optim.Adam(params, lr=0.01)
    baseline = diagnostics(logits([u, k]), thresholds)
    best = None
    for step in range(steps + 1):
        if step % 100 == 0:
            ps = [v.detach().round() for v in params]
            stats = diagnostics(logits(ps), thresholds)
            if eligible(stats, baseline) and (
                best is None or objective(stats) > best[0]
            ):
                best = (objective(stats), step, ps)
        if step == steps:
            break
        if step in (int(0.7 * steps), int(0.9 * steps)):
            optimizer.param_groups[0]["lr"] *= 0.4
        draws = []
        for (x, y), size in zip(train, [208, 144, 64, 16, 4, 32, 40], strict=True):
            ix = torch.randint(0, len(y), (size,))
            draws.append((x[ix], y[ix]))
        x, y = [torch.cat(v) for v in zip(*draws)]
        bits = hidden(x)
        # Integer forward pass with straight-through gradients.
        ps = [p.round().detach() + (p - p.detach()) for p in params]
        z = F.linear(bits, *ps)
        old = F.linear(bits, u, k)
        good = y >= 0
        target = z[good].gather(1, y[good, None]).squeeze(1)
        rivals = z[good].masked_fill(F.one_hot(y[good], 16).bool(), -10000.0)
        loss = (
            F.cross_entropy(z[good] / 18, y[good])
            + 0.35 * F.softplus((-target - 32) / 16).mean()
        )
        loss += 0.12 * F.softplus((rivals.max(1).values + 60) / 16).mean()
        loss += 0.13 * F.softplus((z[~good].max(1).values + 96) / 14).mean()
        loss += 3 * F.smooth_l1_loss(z / 35, old / 35)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            params[0].clamp_(-15, 15)
            params[1].clamp_(max=-84)
    if best is None:
        raise RuntimeError("No eligible model on this collection")
    _, step, ps = best
    # Keep the original rejection threshold and all 15 physical taps.
    # Split the gaps into three at each end and eight in the middle.
    values = logits(ps)
    calibrated = None
    for middle in range(7, 16):
        for edge in range(9, 16):
            levels = torch.tensor(
                [-84] + [edge] * 3 + [middle] * 8 + [edge] * 3
            ).cumsum(0)
            stats = diagnostics(values, levels)
            if eligible(stats, baseline) and (
                calibrated is None or objective(stats) > calibrated[0]
            ):
                calibrated = (objective(stats), levels, stats)
    if calibrated is None:
        raise RuntimeError("No eligible threshold spacing on this collection")
    _, levels, stats = calibrated
    head = BinaryAffine(
        b.name, tuple(map(tuple, ps[0].int().tolist())), tuple(ps[1].int().tolist())
    )
    activation = MonotonicActivation(t.name, (tuple(levels.tolist()),) * 16)
    out = Network(
        graph.input,
        [a, h, head, activation],
        name=graph.name,
        metadata={**graph.metadata, "refinement": "margin_replay_v1"},
    )
    assert not any(out.evaluate([0] * 144))
    out.save(directory / "network.json")
    names = dict(
        scan="scan_validation",
        human="human_validation",
        stroke="stroke_validation",
        noise="negative_validation",
        other="other_validation",
        grid="grid_challenge_validation",
        frozen="frozen_human_validation",
    )
    save_json(
        directory / "metrics.json",
        dict(
            step=step,
            scan_correct=stats["scan"]["correct"],
            scan_samples=stats["scan"]["total"],
            scan_accuracy=stats["scan"]["accuracy"],
            human_correct=stats["human"]["correct"],
            human_samples=stats["human"]["total"],
            validation={v: stats[k] for k, v in names.items()},
            frozen_human_correct=stats["frozen"]["correct"],
            frozen_human_samples=stats["frozen"]["total"],
            latest_human_validation=stats["human"],
        ),
    )
    save_json(
        directory / "training_source.json",
        dict(
            recipe="margin_replay_v1",
            recipe_sha256=sha(__file__),
            torch_version=str(torch.__version__),
            selection_step=step,
            parent_sha256=sha(checkpoint),
            selected_sha256=sha(directory / "network.json"),
            seed=seed,
            steps=steps,
            removed_training_overlaps=overlap,
            collection_version=version,
            hidden_layer_identical=True,
            thresholds=levels.tolist(),
            reported_training_example=stats["reported"],
            test_used_for_selection=False,
            stroke_sha256=sha(ROOT / "strokes.pt"),
            frozen_sha256=sha(ROOT / "frozen.pt"),
            grid_supplement_sha256=sha(LETTERS / "data/hex12/grid_supplement.pt"),
            grid_regressions_sha256=sha(LETTERS / "data/hex12/grid_regressions.json"),
        ),
    )
    save_json(directory / "layout.json", plan_stack((144, 128, 16)).to_dict())
    print(
        step,
        levels.tolist(),
        {k: v.get("correct", v["accepted"]) for k, v in stats.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
