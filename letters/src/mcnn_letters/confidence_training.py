"""Serial controlled comparison: stroke replay, then independent rejection evidence.

Training uses integer affine margins; export uses the existing monotonic 0..15
activation. All hyperparameter selection uses validation; test is separate.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from mcnn_binary.v2.stack import load_stack_layout
from mcnn_neural import Network
from mcnn_neural.builder import MonotonicActivation
from mcnn_neural.folded_training import FoldedNetwork
from torch.nn import functional as F

from .confidence_data import (
    CLASSES,
    LETTERS,
    ROOT,
    metrics,
    save_json,
    separate_training_rasters,
    sha,
)


def raw(model, images):
    hidden = model.layers[0](images.flatten(1).double())
    layer = model.layers[1]
    w, b, _ = layer.integers()
    if model.training:
        w = w.detach() + layer.weight - layer.weight.detach()
        b = b.detach() + layer.bias - layer.bias.detach()
    return F.linear(hidden[:, layer.order], w, b)


@torch.no_grad()
def margins(model, images):
    model.eval()
    return torch.cat([raw(model, x) for x in images.split(512)])


def sample(pool, count, balanced=False):
    x, y = pool["images"], pool["labels"]
    if "sampling_weights" in pool:
        index = torch.multinomial(pool["sampling_weights"], count, replacement=True)
    elif balanced:
        # Cache indexes once; do not rebuild a large mask every training batch.
        if "_indexes" not in pool:
            pool["_indexes"] = [torch.where(y == i)[0] for i in range(16)]
        labels = torch.randint(16, (count,))
        index = torch.empty(count, dtype=torch.long)
        for c, positions in enumerate(pool["_indexes"]):
            mask = labels == c
            n = int(mask.sum())
            if n:
                index[mask] = positions[torch.randint(len(positions), (n,))]
    else:
        index = torch.randint(len(x), (count,))
    return x[index], y[index]


def passes_validation_gate(results):
    if "grid_challenge_validation" in results:
        return (
            results["human_validation"]["accuracy"]
            >= results["human_validation"].get("minimum_accuracy", 68 / 71)
            and results["scan_validation"]["accuracy"] >= 0.891
            and results["stroke_validation"]["accuracy"] >= 0.84
            and results["negative_validation"]["false_accept_rate"] <= 0.10
            and results["other_validation"]["false_accept_rate"] <= 0.30
        )
    return (
        results["human_validation"]["accuracy"] >= 66 / 71
        and results["scan_validation"]["accuracy"] >= 0.878
        and results["negative_validation"]["false_accept_rate"] <= 0.10
    )


def validation_objective(results):
    scan = results["scan_validation"]["accuracy"]
    human = results["human_validation"]["accuracy"]
    stroke = results["stroke_validation"]["accuracy"]
    junk = results["negative_validation"]["false_accept_rate"]
    other = results["other_validation"]["false_accept_rate"]
    score = 3 * human + scan + stroke - 0.6 * junk - 0.2 * other
    if "grid_challenge_validation" in results:
        score += (
            0.5 * results["grid_challenge_validation"]["accuracy"]
            + 0.5 * results["grid_8B_validation"]["accuracy"]
        )
    return score - max(0, 0.88 - scan) * 8 - max(0, 0.93 - human) * 12


def calibration(model, data, rejection):
    names = (
        "scan_validation",
        "human_validation",
        "stroke_validation",
        "negative_validation",
        "other_validation",
    )
    names += tuple(
        k for k in ("grid_challenge_validation", "grid_8B_validation") if k in data
    )
    zs = {k: margins(model, data[k]["images"]) for k in names}
    blank = margins(model, torch.zeros(1, 1, 12, 12))[0]

    def diagnostics(thresholds):
        result = {
            k: metrics((z[:, :, None] > thresholds).sum(2), data[k]["labels"])
            for k, z in zs.items()
        }
        if "minimum_human_accuracy" in data:
            result["human_validation"]["minimum_accuracy"] = data[
                "minimum_human_accuracy"
            ]
        return result

    if "fixed_thresholds" in data:
        thresholds = torch.maximum(data["fixed_thresholds"], blank[:, None])
        results = diagnostics(thresholds)
        return (
            validation_objective(results),
            thresholds,
            results,
            int(thresholds[:, 0].min()),
            int((thresholds[:, 1] - thresholds[:, 0]).median()),
        )
    best = None
    best_rank = None
    # Common cutoff/spacing keeps raw class ranking except intentional ties.
    # Blanks are always rejected by the actual exported integer network.
    cutoffs = {-64, -48, -32, -24, -16, -8, 0, 8, 16, 24, 32, 48, 64, 80, 96, 128}
    cutoffs.add(data.get("initial_cutoff", 0))
    for cutoff in sorted(cutoffs):
        first = torch.maximum(torch.full((16,), cutoff, dtype=torch.float64), blank)
        for spacing in (4, 8, 12, 16, 24, 32, 48):
            thresholds = first[:, None] + torch.arange(15)[None, :] * spacing
            results = diagnostics(thresholds)
            scan = results["scan_validation"]["accuracy"]
            human = results["human_validation"]["accuracy"]
            stroke = results["stroke_validation"]["accuracy"]
            junk = results["negative_validation"]["false_accept_rate"]
            other = results["other_validation"]["false_accept_rate"]
            # Objective declared before testing; personal native-grid quality dominates.
            score = (
                3 * human
                + scan
                + stroke
                - (0.6 * junk + 0.2 * other if rejection else 0)
            )
            if "grid_challenge_validation" in results:
                score += (
                    0.5 * results["grid_challenge_validation"]["accuracy"]
                    + 0.5 * results["grid_8B_validation"]["accuracy"]
                )
            # A sharp additional penalty prevents buying rejection via valid rejection.
            score -= max(0, 0.88 - scan) * 8 + max(0, 0.93 - human) * 12
            rank = (not rejection or passes_validation_gate(results), score)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = (score, thresholds, results, cutoff, spacing)
    return best


def make_graph(model, thresholds, mode):
    graph = model.to_network(
        "12x12_digits_" + mode,
        {
            "image": [12, 12],
            "classes": list(CLASSES),
            "confidence_outputs": True,
            "rejection": "all_zero",
            "recipe": "stroke_confidence_v1",
            "training_mode": mode,
            "input_resize": "adaptive",
            "input_threshold": 0.25,
        },
    )
    graph.modules[-1] = MonotonicActivation(
        graph.modules[-1].name, tuple(map(tuple, thresholds.long().tolist()))
    )
    # Rebuild to validate signal types, including the unchanged binary hidden layer.
    return Network(graph.input, graph.modules, name=graph.name, metadata=graph.metadata)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("stroke", "rejection"), required=True)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--validation-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=19217)
    parser.add_argument("--name")
    parser.add_argument("--warm-start", type=str)
    parser.add_argument("--distill", type=float, default=0)
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--hidden-lr", type=float, default=0.006)
    parser.add_argument("--head-lr", type=float, default=0.035)
    parser.add_argument("--negative-weight", type=float, default=1.2)
    parser.add_argument("--refresh-collection", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--no-grid-supplement", action="store_true")
    parser.add_argument(
        "--grid-supplement",
        type=Path,
        default=LETTERS / "data/hex12/grid_supplement.pt",
    )
    parser.add_argument("--supplement-batch-size", type=int, default=32)
    parser.add_argument("--regression-batch-size", type=int, default=16)
    parser.add_argument("--freeze-hidden", action="store_true")
    parser.add_argument("--hard-replay", action="store_true")
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--anchor-strength", type=float, default=8)
    parser.add_argument("--fixed-activation", action="store_true")
    parser.add_argument("--focus-classes", default="")
    parser.add_argument("--preserve-pairs", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.steps < 1
        or args.validation_every < 1
        or args.head_lr <= 0
        or args.hidden_lr <= 0
        or args.supplement_batch_size < 1
        or args.regression_batch_size < 1
        or args.anchor_strength <= 0
    ):
        parser.error(
            "training counts, learning rates and anchor strength must be positive"
        )
    if any(c not in CLASSES for c in args.focus_classes):
        parser.error("focus classes must be uppercase hexadecimal characters")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    data = torch.load(ROOT / "frozen.pt", weights_only=True)
    strokes = torch.load(ROOT / "strokes.pt", weights_only=True)
    version = "frozen_baseline"
    if args.refresh_collection:
        from .dataset import prepare_current_data

        current, validation, version = prepare_current_data(
            include_grid_drawings=True, reserve_positions=True
        )
        data["train"] = current["splits"]["train"]
        data["grid"] = current["splits"]["grid"]
        data["scan_validation"] = validation["scan"]
        data["human_validation"] = validation["human"]
        from .curation import CollectionStore
        from .pixel_data import human_pixels

        answers = CollectionStore(
            LETTERS / "artifacts/hex12-clean/collection"
        ).export()["answers"]
        px, py = human_pixels(answers, "personal_check")
        data["personal_check"] = {"images": px, "labels": py}
    supplement = None
    if not args.no_grid_supplement and args.grid_supplement.is_file():
        supplement = torch.load(args.grid_supplement, weights_only=True)
        data["grid_supplement_train"] = supplement["splits"]["train"]
        data["grid_challenge_validation"] = supplement["splits"]["validation"]
        data["grid_challenge_test"] = supplement["splits"]["test"]
        val = data["grid_challenge_validation"]
        pair = (val["labels"] == 8) | (val["labels"] == 11)
        data["grid_8B_validation"] = {
            "images": val["images"][pair],
            "labels": val["labels"][pair],
        }
    regression_path = LETTERS / "data/hex12/grid_regressions.json"
    if supplement is not None and regression_path.exists():
        from .grid_supplement import regression_pool

        data["grid_regression_train"] = regression_pool(regression_path)
    if args.residual and supplement is None:
        parser.error("residual fine-tuning requires the grid supplement")
    removed = separate_training_rasters(data, strokes)
    data["stroke_validation"] = strokes["validation"]
    data["other_validation"] = strokes["other_validation"]
    layout = load_stack_layout(ROOT / "baseline/layout.json")
    model = FoldedNetwork(layout)
    model.initialize_from(
        Network.load(args.warm_start or ROOT / "baseline/network.json"),
        clip_weights=True,
    )
    teacher = FoldedNetwork(layout)
    teacher.initialize_from(
        Network.load(
            args.teacher_checkpoint or args.warm_start or ROOT / "baseline/network.json"
        )
    )
    teacher.eval()
    if supplement is not None:
        human = data["human_validation"]
        with torch.no_grad():
            reference_scores = torch.cat(
                [teacher(x) for x in human["images"].split(512)]
            )
        data["minimum_human_accuracy"] = metrics(reference_scores, human["labels"])[
            "accuracy"
        ]
    if args.freeze_hidden:
        for parameter in model.layers[0].parameters():
            parameter.requires_grad_(False)
    if args.hard_replay:
        for key in ("train", "grid", "grid_supplement_train"):
            if key not in data:
                continue
            pool = data[key]
            with torch.no_grad():
                outputs = torch.cat([teacher(x) for x in pool["images"].split(512)])
            y = pool["labels"]
            true = outputs.gather(1, y[:, None]).squeeze(1)
            rival = outputs.scatter(1, y[:, None], -1).max(1).values
            pool["sampling_weights"] = (
                1 + 4 * (rival >= true).double() + 2 * (true - rival <= 1).double()
            )
    with torch.no_grad():
        center = F.pad(model.layers[1].gaps.cumsum(1), (1, 0))[:, 7]
        model.layers[1].bias.sub_(center)
        data["initial_cutoff"] = -int(center.median())
        if args.fixed_activation:
            data["fixed_thresholds"] = (
                F.pad(model.layers[1].gaps.round().cumsum(1), (1, 0)) - center[:, None]
            )
    initial = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.Adam(
        [
            {
                "params": [model.layers[0].weight, model.layers[0].bias],
                "lr": args.hidden_lr,
            },
            {
                "params": [model.layers[1].weight, model.layers[1].bias],
                "lr": args.head_lr,
            },
        ]
    )
    destination = args.output or ROOT / (args.name or args.mode)
    destination.mkdir(parents=True, exist_ok=True)
    save_json(
        destination / "protocol.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "cross_source_rasters_removed": removed,
            "grid_regressions_sha256": sha(regression_path)
            if "grid_regression_train" in data
            else None,
            "grid_supplement_sha256": sha(args.grid_supplement)
            if supplement is not None
            else None,
            "architecture": [144, 128, 16],
            "weight_range": [-15, 15],
            "memory_limit_gb": 12,
            "selection": "validation only; 3*human + scan + strokes - rejection penalties; quality penalties below scan .88, human .93",
            "heldout_tests_used_for_training_or_selection": False,
            "frozen_sha256": sha(ROOT / "frozen.pt"),
            "strokes_sha256": sha(ROOT / "strokes.pt"),
        },
    )
    best_rank = (False, -float("inf"))
    history = []
    started = time.monotonic()
    for step in range(args.steps + 1):
        if step % args.validation_every == 0 or step == args.steps:
            score, thresholds, results, cutoff, spacing = calibration(
                model, data, args.mode == "rejection"
            )
            entry = {
                "step": step,
                "objective": score,
                "validation_gate_passed": args.mode != "rejection"
                or passes_validation_gate(results),
                "cutoff": cutoff,
                "spacing": spacing,
                "validation": results,
            }
            history.append(entry)
            print(
                args.mode,
                step,
                {
                    k: round(v.get("accuracy", v.get("false_accept_rate", 0)), 4)
                    for k, v in results.items()
                },
                "cutoff",
                cutoff,
                "spacing",
                spacing,
                flush=True,
            )
            regression_fit = None
            reported_ok = True
            if supplement is not None:
                scores = (
                    margins(model, supplement["regression"]["images"])[:, :, None]
                    > thresholds
                ).sum(2)
                expected = supplement["regression"]["labels"]
                regression_fit = metrics(scores, expected)
                rival = scores.scatter(1, expected[:, None], -1).max(1).values
                reported_ok = bool(
                    (scores.gather(1, expected[:, None]).squeeze(1) > rival).all()
                )
                entry["reported_training_case"] = regression_fit
                entry["reported_case_unique_correct"] = reported_ok
            rank = (
                (args.mode != "rejection" or passes_validation_gate(results))
                and reported_ok,
                score,
            )
            if rank > best_rank:
                best_rank = rank
                graph = make_graph(model, thresholds, args.mode)
                graph.metadata["fine_tune_recipe"] = {
                    "freeze_hidden": args.freeze_hidden,
                    "residual": args.residual,
                    "hard_replay": args.hard_replay,
                    "hidden_lr": args.hidden_lr,
                    "head_lr": args.head_lr,
                    "supplement_batch_size": args.supplement_batch_size,
                    "regression_batch_size": args.regression_batch_size,
                    "anchor_strength": args.anchor_strength,
                    "fixed_activation": args.fixed_activation,
                }
                graph.save(destination / "network.json")
                save_json(destination / "selection.json", entry)
                torch.save(model.state_dict(), destination / "training.pt")
            save_json(destination / "history.json", history)
        if step == args.steps:
            break
        # Keep the scan baseline, native user drawings and new trajectories in replay.
        rows = [
            sample(data["train"], 128),
            sample(data["grid"], 96),
            sample(strokes["train"], 160, balanced=True),
        ]
        if args.preserve_pairs:
            if "pair_train" not in data:
                source = data["train"]
                mask = (source["labels"] == 8) | (source["labels"] == 11)
                data["pair_train"] = {
                    "images": source["images"][mask],
                    "labels": source["labels"][mask],
                }
            rows.append(sample(data["pair_train"], 64))
        replay_count = sum(len(row[1]) for row in rows)
        distill_count = sum(len(row[1]) for row in rows[:2])
        if supplement is not None:
            rows.append(
                sample(data["grid_supplement_train"], args.supplement_batch_size)
            )
        regression_count = 0
        if "grid_regression_train" in data:
            regression_count = args.regression_batch_size
            rows.append(sample(data["grid_regression_train"], regression_count))
        x = torch.cat([r[0] for r in rows])
        y = torch.cat([r[1] for r in rows])
        model.train()
        z = raw(model, x)
        logits = z / 24
        true = logits.gather(1, y[:, None]).squeeze(1)
        mask = F.one_hot(y, 16).bool()
        if args.residual:
            with torch.no_grad():
                reference = raw(teacher, x[:replay_count]) - center
            loss = args.anchor_strength * F.mse_loss(
                (z[:replay_count] - reference) / 24, torch.zeros_like(reference)
            )
            if args.refresh_collection:
                # Fresh human labels must influence training even when the
                # previous model disagrees; replay alone would ignore them.
                with torch.no_grad():
                    previous = teacher(x[:replay_count])
                    wrong = (previous.argmax(1) != y[:replay_count]) | (
                        previous.max(1).values == 0
                    )
                if wrong.any():
                    loss += 0.25 * F.cross_entropy(
                        logits[:replay_count][wrong], y[:replay_count][wrong]
                    )
            tx = logits[replay_count:]
            ty = y[replay_count:]
            target = tx.gather(1, ty[:, None]).squeeze(1)
            loss += F.softplus(-target).mean() + 0.5 * F.cross_entropy(tx, ty)
        else:
            loss = (
                F.softplus(-true).mean()
                + 0.65 * F.softplus(logits[~mask]).mean()
                + 0.5 * F.cross_entropy(logits, y)
            )
        if args.preserve_pairs:
            with torch.no_grad():
                baseline = raw(teacher, x[:replay_count]) - center
                teacher_scores = teacher(x[:replay_count])
                base_labels = y[:replay_count]
                keep = (
                    ((base_labels == 8) | (base_labels == 11))
                    & (teacher_scores.argmax(1) == base_labels)
                    & (teacher_scores.max(1).values > 0)
                )
            if keep.any():
                labels = base_labels[keep]
                opposite = torch.where(labels == 8, 11, 8)
                current = z[:replay_count][keep]
                prior = baseline[keep]
                desired = (
                    (
                        prior.gather(1, labels[:, None])
                        - prior.gather(1, opposite[:, None])
                    )
                    .squeeze(1)
                    .clamp(12, 24)
                )
                difference = (
                    current.gather(1, labels[:, None])
                    - current.gather(1, opposite[:, None])
                ).squeeze(1)
                loss += 4 * ((desired - difference).clamp_min(0) / 24).square().mean()
        if regression_count:
            rz = z[-regression_count:]
            ry = y[-regression_count:]
            pair = (ry == 8) | (ry == 11)
            own = rz[pair].gather(1, ry[pair, None]).squeeze(1)
            opposite = torch.where(ry[pair] == 8, 11, 8)
            rival = rz[pair].gather(1, opposite[:, None]).squeeze(1)
            loss += 0.5 * F.softplus((24 - (own - rival)) / 12).mean()
        if args.mode == "rejection":
            nx = torch.cat(
                [
                    sample(data["negative_train"], 64)[0],
                    sample(strokes["other_train"], 64)[0],
                ]
            )
            nz = raw(model, nx)
            if args.residual:
                with torch.no_grad():
                    negative_reference = raw(teacher, nx) - center
                loss += args.anchor_strength * F.mse_loss(
                    (nz - negative_reference) / 24, torch.zeros_like(nz)
                )
            else:
                loss = loss + args.negative_weight * F.softplus(nz / 24).mean()
        if args.distill and not args.residual:
            with torch.no_grad():
                target = F.softmax(teacher(x[:distill_count]) / 2, dim=1)
            loss += args.distill * F.kl_div(
                F.log_softmax(logits[:distill_count], dim=1),
                target,
                reduction="batchmean",
            )
        # Stay near the well-tested representation instead of erasing user examples.
        loss += (
            0.0001
            * (model.layers[0].weight - initial["layers.0.weight"]).square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        if args.focus_classes:
            rows = [CLASSES.index(c) for c in args.focus_classes]
            mask = torch.zeros(16, dtype=torch.float64)
            mask[rows] = 1
            model.layers[1].weight.grad.mul_(mask[:, None])
            model.layers[1].bias.grad.mul_(mask)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        optimizer.step()
        with torch.no_grad():
            for layer in model.layers:
                layer.weight.clamp_(-15, 15)
            model.layers[0].bias.clamp_(max=0)
    save_json(destination / "runtime.json", {"seconds": time.monotonic() - started})
    save_json(destination / "layout.json", layout.to_dict())
    selected = json.loads((destination / "selection.json").read_text())
    scan = selected["validation"]["scan_validation"]
    human = selected["validation"]["human_validation"]
    save_json(
        destination / "metrics.json",
        {
            "step": selected["step"],
            "scan_correct": scan["correct"],
            "scan_samples": scan["total"],
            "scan_accuracy": scan["accuracy"],
            "human_correct": human["correct"],
            "human_samples": human["total"],
            "validation": selected["validation"],
        },
    )
    save_json(
        destination / "training_source.json",
        {
            "recipe": "stroke_confidence_v1",
            "collection_version": version,
            "warm_start": args.warm_start,
            "validation_every": args.validation_every,
            "stroke_sha256": sha(ROOT / "strokes.pt"),
            "test_used_for_selection": False,
        },
    )
    if args.result_file or args.output:
        from mcnn_neural.binary_export import export_binary

        schematic, manifest = export_binary(
            Network.load(destination / "network.json"),
            destination / "12x12_digits_candidate.schem",
            layout=layout,
            with_input_screen=True,
        )
        if args.result_file:
            save_json(
                args.result_file,
                {
                    "candidate": str(schematic),
                    "manifest": str(manifest),
                    "published": False,
                    "validation_gate_passed": selected["validation_gate_passed"],
                    "reported_case_unique_correct": selected.get(
                        "reported_case_unique_correct"
                    ),
                },
            )
    print("saved", destination, flush=True)


if __name__ == "__main__":
    main()
