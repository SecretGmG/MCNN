"""Plan, train and export folded classifiers."""

import argparse
import json
from pathlib import Path

import torch
from mcnn_binary.v2.stack import load_stack_layout, plan_stack, validate_geometry
from mcnn_neural import Network
from mcnn_neural.binary_export import export_binary
from mcnn_neural.folded import export_folded, idle_low_network
from mcnn_neural.folded_training import FoldedNetwork
from mcnn_neural.snake import add_layout_options
from torch.nn import functional as F

from .checkpointing import atomic_json_save
from .dataset import prepare_current_data
from .grid_batches import GridBatches
from .packed import load_model
from .packed.builder import network_from_packed
from .packed.model import preprocess
from .pixel_data import hashes
from .position import mean_source_accuracy, sample_translations, shifted_split

LETTERS = Path(__file__).resolve().parents[2]
MODEL_REGISTRY = LETTERS / "artifacts/hex12-clean/models.json"


def model_checkpoint(name: str | None) -> Path:
    if MODEL_REGISTRY.is_file():
        registry = json.loads(MODEL_REGISTRY.read_text())
        selected = name or registry["recommended"]
        for entry in registry["models"]:
            if entry["id"] == selected:
                return (MODEL_REGISTRY.parent / entry["checkpoint"]).resolve()
    if name:
        return LETTERS / "models" / name / "network.json"
    raise ValueError("No recommended checkpoint in the model registry")


@torch.no_grad()
def count_correct(model: FoldedNetwork, split: dict) -> int:
    images = preprocess(split["images"], (12, 12))
    return sum(
        int((model(x).argmax(1) == y).sum())
        for x, y in zip(images.split(256), split["labels"].split(256), strict=True)
    )


@torch.no_grad()
def shifted_accuracy(model, split):
    correct = torch.cat(
        [
            model(x).argmax(1) == y
            for x, y in zip(
                split["images"].split(512), split["labels"].split(512), strict=True
            )
        ]
    )
    return mean_source_accuracy(correct, split["source"], split["sources"])


def plan_main(argv=None):
    parser = argparse.ArgumentParser(description="Write a folded hardware layout plan")
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--full-weight-range", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    layout = plan_stack(tuple(args.widths), full_weight_range=args.full_weight_range)
    validate_geometry(layout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_save(layout.to_dict(), args.output)


def train_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train a folded v2 hex classifier", allow_abbrev=False
    )
    parser.add_argument("--layout", type=Path, help="layout from the plan command")
    parser.add_argument(
        "--full-weight-range",
        action="store_true",
        help="use full folded bounds when generating a layout",
    )
    parser.add_argument(
        "--model", help="checkpoint name; defaults to the recommended model"
    )
    parser.add_argument(
        "--warm-start", type=Path, help="typed checkpoint for a matching layout"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=LETTERS / "artifacts/hex12-clean/training/12x12_digits_candidate",
    )
    parser.add_argument("--steps", type=int, default=10_000)
    sampling = parser.add_argument_group("Layout training only")
    sampling.add_argument("--batch-size", type=int)
    sampling.add_argument(
        "--grid-fraction",
        type=float,
        help="fraction of each batch drawn from native 12×12 training drawings",
    )
    sampling.add_argument(
        "--grid-recipe",
        choices=("focused", "flat"),
        help="sample drawings by prompt with hard-example weighting, or uniformly by bitmap",
    )
    sampling.add_argument(
        "--hard-example-reference",
        type=Path,
        help="checkpoint used to rank difficult drawings during focused training",
    )
    sampling.add_argument(
        "--shift-fraction",
        type=float,
        help="probability of sampling an uncropped translation during training",
    )
    sampling.add_argument(
        "--shift-limit",
        type=int,
        help="maximum pixel translation along either axis",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Override the output learning rate for confidence models, or the full rate otherwise",
    )
    parser.add_argument("--validation-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=6415)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    if min(args.steps, args.validation_every) < 1 or (
        args.learning_rate is not None and args.learning_rate <= 0
    ):
        parser.error("training sizes and learning rate must be positive")

    sampling_defaults = dict(
        batch_size=128,
        grid_fraction=0.0,
        grid_recipe="focused",
        shift_fraction=0.0,
        shift_limit=4,
        hard_example_reference=None,
    )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    checkpoint = args.warm_start
    if checkpoint is None and args.layout is None:
        checkpoint = model_checkpoint(args.model)
    graph = Network.load(checkpoint) if checkpoint is not None else None
    if graph is not None and graph.metadata.get("confidence_outputs"):
        if args.layout or args.full_weight_range:
            parser.error(
                "Confidence retraining preserves its stored 144 → 128 → 16 layout and ±15 weights"
            )
        unsupported = [
            "--" + key.replace("_", "-")
            for key in sampling_defaults
            if getattr(args, key) is not None
        ]
        if unsupported:
            parser.error(
                "Confidence models use their stored sampling recipe. Remove "
                + ", ".join(sorted(unsupported))
            )
        from .confidence_training import main as confidence_train

        confidence_args = [
            "--mode",
            "rejection",
            "--warm-start",
            str(checkpoint),
            "--output",
            str(args.output),
            "--steps",
            str(args.steps),
            "--seed",
            str(args.seed),
            "--refresh-collection",
            "--distill",
            ".75",
            "--validation-every",
            str(args.validation_every),
        ]
        recipe = {
            "hidden_lr": 0.0015,
            "head_lr": 0.015,
            **graph.metadata.get("fine_tune_recipe", {}),
        }
        if args.learning_rate is not None:
            recipe["head_lr"] = args.learning_rate
        for flag in ("freeze_hidden", "residual", "hard_replay", "fixed_activation"):
            if recipe.get(flag):
                confidence_args.append("--" + flag.replace("_", "-"))
        for flag in (
            "hidden_lr",
            "head_lr",
            "supplement_batch_size",
            "regression_batch_size",
            "anchor_strength",
        ):
            if flag in recipe:
                confidence_args += ["--" + flag.replace("_", "-"), str(recipe[flag])]
        if args.result_file:
            confidence_args += ["--result-file", str(args.result_file)]
        confidence_train(confidence_args)
        return
    for key, default in sampling_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 <= args.shift_fraction <= 1 or not 1 <= args.shift_limit <= 11:
        parser.error(
            "shift fraction must be in [0, 1] and shift limit must be in [1, 11]"
        )
    if not 0 <= args.grid_fraction < 1:
        parser.error("--grid-fraction must be in [0, 1)")
    grid_count = round(args.batch_size * args.grid_fraction)
    if args.grid_fraction and not 0 < grid_count < args.batch_size:
        parser.error(
            "--grid-fraction and --batch-size must allocate examples to both pools"
        )

    if args.layout:
        layout = load_stack_layout(args.layout)
        if args.full_weight_range and not layout.layers[0].full_weight_range:
            parser.error(
                "--full-weight-range requires a matching layout from the plan command"
            )
    else:
        layout = plan_stack(
            tuple(
                signal.width for signal in graph.signals if signal.maximum is not None
            ),
            output_max=graph.signals[-1].maximum,
            full_weight_range=args.full_weight_range,
        )

    validate_geometry(layout)
    focused = grid_count > 0 and args.grid_recipe == "focused"
    if args.hard_example_reference is not None and not focused:
        parser.error("--hard-example-reference requires focused grid training")
    data, validation, version = prepare_current_data(
        include_grid_drawings=bool(grid_count),
        focused_grid=focused,
        reserve_positions=bool(args.shift_fraction),
    )
    grid = data["splits"].get("grid")
    if grid is not None and not len(grid["labels"]):
        parser.error(
            "--grid-fraction requires saved grid drawings assigned to training"
        )
    if (
        layout.widths[0] != 144
        or layout.widths[-1] != len(data["classes"])
        or layout.layers[-1].output_max != 15
    ):
        parser.error(
            "this dataset requires 144 binary pixels and one hex score per class"
        )
    model = FoldedNetwork(layout)
    if graph is not None:
        model.initialize_from(graph, clip_weights=True)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json_save(layout.to_dict(), args.output / "layout.json")
    metadata = {"image": [12, 12], "classes": data["classes"], "data_version": version}
    if grid is not None:
        metadata.update(
            grid_drawings_per_batch=grid_count,
            training_batch_size=args.batch_size,
            grid_recipe=args.grid_recipe,
        )
    shifted = {}
    reserved = set()
    if args.shift_fraction:
        seen = set(hashes(data["splits"]["train"]["images"]))
        if grid is not None:
            seen.update(hashes(grid["images"]))
        if focused:
            seen.update(hashes(data["grid_sources"]["shapes"][0]))
        shifted = {
            name: shifted_split(items, seen) for name, items in validation.items()
        }
        reserved = data["reserved_pixels"]
        for items in shifted.values():
            reserved.update(hashes(items["images"]))
        metadata.update(
            shift_fraction=args.shift_fraction, shift_limit=args.shift_limit
        )
    reference = model
    if args.hard_example_reference is not None:
        reference = FoldedNetwork(layout)
        reference.initialize_from(
            Network.load(args.hard_example_reference), clip_weights=True
        )
    batcher = (
        GridBatches(
            data,
            reference,
            batch_size=args.batch_size,
            grid_count=grid_count,
            seed=args.seed,
        )
        if focused
        else None
    )
    if batcher is None:
        train = data["splits"]["train"]
        images, labels = train["images"], train["labels"]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate or 0.025)
    generator = torch.Generator().manual_seed(args.seed)
    shift_generator = torch.Generator().manual_seed(args.seed + 512)
    best = -1.0
    for step in range(args.steps + 1):
        if step % args.validation_every == 0 or step == args.steps:
            model.eval()
            scan = count_correct(model, validation["scan"])
            human = count_correct(model, validation["human"])
            scan_accuracy = scan / len(validation["scan"]["labels"])
            human_count = len(validation["human"]["labels"])
            objective = (
                0.8 * scan_accuracy + 0.2 * human / human_count
                if human_count
                else scan_accuracy
            )
            extra_metrics = {}
            if shifted:
                scan_shifted = shifted_accuracy(model, shifted["scan"])
                human_shifted = shifted_accuracy(model, shifted["human"])
                extra_metrics = {
                    "scan_shifted_accuracy": scan_shifted,
                    "human_shifted_accuracy": human_shifted,
                }
                if scan_shifted is not None:
                    objective = 0.6 * scan_accuracy + 0.4 * scan_shifted
                    if human_shifted is not None:
                        objective = (
                            0.5 * objective
                            + 0.2 * human / human_count
                            + 0.3 * human_shifted
                        )
            if step > 0 and objective > best:
                best = objective
                network = model.to_network("hex12-folded-v2", metadata)
                network.save(args.output / "network.json")
                atomic_json_save(
                    {
                        "step": step,
                        "scan_accuracy": scan_accuracy,
                        "scan_correct": scan,
                        "scan_samples": len(validation["scan"]["labels"]),
                        "human_correct": human,
                        "human_samples": human_count,
                        "objective": best,
                        **extra_metrics,
                    },
                    args.output / "metrics.json",
                )
        if step < args.steps:
            model.train()
            if batcher is not None:
                batch_images, batch_labels = batcher.draw()
            else:
                indices = torch.randint(
                    len(labels), (args.batch_size - grid_count,), generator=generator
                )
                batch_images, batch_labels = images[indices], labels[indices]
                if grid is not None:
                    grid_indices = torch.randint(
                        len(grid["labels"]), (grid_count,), generator=generator
                    )
                    batch_images = torch.cat(
                        (batch_images, grid["images"][grid_indices])
                    )
                    batch_labels = torch.cat(
                        (batch_labels, grid["labels"][grid_indices])
                    )
            if args.shift_fraction:
                batch_images = sample_translations(
                    batch_images,
                    shift_generator,
                    limit=args.shift_limit,
                    fraction=args.shift_fraction,
                    reserved=reserved,
                )
            optimizer.zero_grad()
            F.cross_entropy(model(batch_images), batch_labels).backward()
            optimizer.step()
    trained = Network.load(args.output / "network.json")
    output = args.output / "network.schem"
    if layout.layers[0].full_weight_range:
        # This training plan fixes the exact physical order of its asymmetric weights.
        schematic, manifest = export_folded(
            idle_low_network(trained), output, layout=layout
        )
    else:
        schematic, manifest = export_binary(trained, output, layout=layout)
    result = {
        "candidate": str(schematic),
        "manifest": str(manifest),
        "published": False,
    }
    if args.result_file:
        atomic_json_save(result, args.result_file)
    print(json.dumps(result))


def export_main(argv=None):
    parser = argparse.ArgumentParser(description="Export a binary snake classifier")
    add_layout_options(parser)
    parser.add_argument(
        "--model", help="checkpoint name; defaults to the recommended model"
    )
    parser.add_argument("--checkpoint", type=Path)
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument(
        "--with-input-screen",
        dest="hardware",
        action="store_const",
        const="screen",
        help="include the input screen and guard (default)",
    )
    hardware.add_argument(
        "--input-guard",
        dest="hardware",
        action="store_const",
        const="guarded",
        help="include the guard without the screen",
    )
    hardware.add_argument(
        "--bare",
        dest="hardware",
        action="store_const",
        const="bare",
        help="export the network without a screen or guard",
    )
    parser.set_defaults(hardware="screen")
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="export only learned bookshelf values",
    )
    parser.add_argument(
        "--output", type=Path, help="destination .schem file or directory"
    )
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint or model_checkpoint(args.model)
    model_name = args.model or (
        checkpoint.parent.name if checkpoint.stem == "network" else checkpoint.stem
    )
    if checkpoint.suffix == ".json":
        graph = Network.load(checkpoint)
    else:
        model, metadata = load_model(checkpoint)
        graph = network_from_packed(model, metadata.get("classes"))
    with_screen = args.hardware == "screen"
    with_guard = args.hardware == "guarded"
    layout_file = checkpoint.with_name("layout.json")
    layout = load_stack_layout(layout_file) if layout_file.is_file() else None
    output = args.output or LETTERS / "exports" / model_name
    if output.suffix != ".schem":
        if args.weights_only:
            suffix = (
                "_weights_only" if with_screen else "_weights_only_for_standard_inputs"
            )
        else:
            suffix = "" if with_screen else "_guarded" if with_guard else "_bare"
        turned = args.facing and args.facing != ("south" if with_screen else "east")
        tag = "_" + args.facing if turned else ""
        if args.display:
            tag += "_display"
        elif args.argmax:
            tag += "_argmax"
        output /= f"{model_name}{tag}{suffix}.schem"
    print(
        export_binary(
            graph,
            output,
            layout=layout,
            facing=args.facing,
            input_guard=with_guard,
            with_input_screen=with_screen,
            weights_only=args.weights_only,
            argmax=args.argmax,
            display=args.display,
        )
    )
