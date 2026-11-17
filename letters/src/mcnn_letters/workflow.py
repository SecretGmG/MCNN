"""Plan, train and export folded classifiers."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from mcnn_binary.v2.stack import load_stack_layout, plan_stack, validate_geometry
from mcnn_neural import Network
from mcnn_neural.folded import export_folded, idle_low_network
from mcnn_neural.folded_training import FoldedNetwork

from .checkpointing import atomic_json_save
from .dataset import prepare_current_data
from .grid_batches import GridBatches
from .packed import load_model
from .packed.builder import network_from_packed
from .packed.model import preprocess

LETTERS = Path(__file__).resolve().parents[2]
MODEL_REGISTRY = LETTERS / "artifacts/hex12-clean/models.json"


def model_checkpoint(name: str | None) -> Path:
    if name is not None:
        return LETTERS / "models" / name / "network.json"
    registry = json.loads(MODEL_REGISTRY.read_text())
    entry = next(model for model in registry["models"] if model["id"] == registry["recommended"])
    return (MODEL_REGISTRY.parent / entry["checkpoint"]).resolve()


@torch.no_grad()
def count_correct(model: FoldedNetwork, split: dict) -> int:
    images = preprocess(split["images"], (12, 12))
    return sum(
        int((model(x).argmax(1) == y).sum())
        for x, y in zip(images.split(256), split["labels"].split(256), strict=True)
    )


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
    parser = argparse.ArgumentParser(description="Train a folded v2 hex classifier")
    parser.add_argument("--layout", type=Path, help="layout from the plan command")
    parser.add_argument("--full-weight-range", action="store_true", help="use full folded bounds when generating a layout")
    parser.add_argument("--model", help="checkpoint name; defaults to the recommended model")
    parser.add_argument("--warm-start", type=Path, help="typed checkpoint for a matching layout")
    parser.add_argument("--output", type=Path, default=LETTERS / "artifacts/hex12-clean/training/folded-v2")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grid-fraction", type=float, default=0.0,
                        help="fraction of each batch drawn from native 12×12 training drawings")
    parser.add_argument("--grid-recipe", choices=("focused", "flat"), default="focused",
                        help="sample drawings by prompt with hard-example weighting, or uniformly by bitmap")
    parser.add_argument("--hard-example-reference", type=Path,
                        help="checkpoint used to rank difficult drawings during focused training")
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--validation-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=6415)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.validation_every) < 1 or args.learning_rate <= 0:
        parser.error("training sizes and learning rate must be positive")

    if not 0 <= args.grid_fraction < 1:
        parser.error("--grid-fraction must be in [0, 1)")
    grid_count = round(args.batch_size * args.grid_fraction)
    if args.grid_fraction and not 0 < grid_count < args.batch_size:
        parser.error("--grid-fraction and --batch-size must allocate examples to both pools")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    checkpoint = args.warm_start
    if checkpoint is None and args.layout is None:
        checkpoint = model_checkpoint(args.model)
    graph = Network.load(checkpoint) if checkpoint is not None else None
    if args.layout:
        layout = load_stack_layout(args.layout)
        if args.full_weight_range and not layout.layers[0].full_weight_range:
            parser.error("--full-weight-range requires a matching layout from the plan command")
    else:
        layout = plan_stack(tuple(
            signal.width for signal in graph.signals if signal.maximum is not None
        ), output_max=graph.signals[-1].maximum, full_weight_range=args.full_weight_range)

    validate_geometry(layout)
    focused = grid_count > 0 and args.grid_recipe == "focused"
    if args.hard_example_reference is not None and not focused:
        parser.error("--hard-example-reference requires focused grid training")
    data, validation, version = prepare_current_data(
        include_grid_drawings=bool(grid_count), focused_grid=focused
    )
    grid = data["splits"].get("grid")
    if grid is not None and not len(grid["labels"]):
        parser.error("--grid-fraction requires saved grid drawings assigned to training")
    if layout.widths[0] != 144 or layout.widths[-1] != len(data["classes"]) or layout.layers[-1].output_max != 15:
        parser.error("this dataset requires 144 binary pixels and one hex score per class")
    model = FoldedNetwork(layout)
    if graph is not None:
        model.initialize_from(graph, clip_weights=True)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json_save(layout.to_dict(), args.output / "layout.json")
    metadata = {"image": [12, 12], "classes": data["classes"], "data_version": version}
    if grid is not None:
        metadata.update(grid_drawings_per_batch=grid_count, training_batch_size=args.batch_size,
                        grid_recipe=args.grid_recipe)
    reference = model
    if args.hard_example_reference is not None:
        reference = FoldedNetwork(layout)
        reference.initialize_from(Network.load(args.hard_example_reference), clip_weights=True)
    batcher = GridBatches(data, reference, batch_size=args.batch_size, grid_count=grid_count,
                          seed=args.seed) if focused else None
    if batcher is None:
        train = data["splits"]["train"]
        images, labels = train["images"], train["labels"]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed)
    best = -1.0
    for step in range(args.steps + 1):
        if step % args.validation_every == 0 or step == args.steps:
            model.eval()
            scan = count_correct(model, validation["scan"])
            human = count_correct(model, validation["human"])
            scan_accuracy = scan / len(validation["scan"]["labels"])
            human_count = len(validation["human"]["labels"])
            objective = 0.8 * scan_accuracy + 0.2 * human / human_count if human_count else scan_accuracy
            if step > 0 and objective > best:
                best = objective
                network = model.to_network("hex12-folded-v2", metadata)
                network.save(args.output / "network.json")
                atomic_json_save(
                    {"step": step, "scan_accuracy": scan_accuracy, "scan_correct": scan,
                     "scan_samples": len(validation["scan"]["labels"]), "human_correct": human,
                     "human_samples": human_count, "objective": best},
                    args.output / "metrics.json",
                )
        if step < args.steps:
            model.train()
            if batcher is not None:
                batch_images, batch_labels = batcher.draw()
            else:
                indices = torch.randint(len(labels), (args.batch_size - grid_count,), generator=generator)
                batch_images, batch_labels = images[indices], labels[indices]
                if grid is not None:
                    grid_indices = torch.randint(len(grid["labels"]), (grid_count,), generator=generator)
                    batch_images = torch.cat((batch_images, grid["images"][grid_indices]))
                    batch_labels = torch.cat((batch_labels, grid["labels"][grid_indices]))
            optimizer.zero_grad()
            F.cross_entropy(model(batch_images), batch_labels).backward()
            optimizer.step()
    schematic, manifest = export_folded(
        Network.load(args.output / "network.json"), args.output / "network.schem", layout=layout
    )
    result = {"candidate": str(schematic), "manifest": str(manifest), "published": False}
    if args.result_file:
        atomic_json_save(result, args.result_file)
    print(json.dumps(result))


def export_main(argv=None):
    parser = argparse.ArgumentParser(description="Export the folded v2 classifier")
    parser.add_argument("--model", help="checkpoint name; defaults to the recommended model")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--full-weight-range", action="store_true")
    parser.add_argument("--input-guard", action="store_true")
    parser.add_argument("--with-input-screen", action="store_true")
    parser.add_argument("--weights-only", action="store_true", help="export only learned bookshelf values")
    parser.add_argument("--output", type=Path, help="destination .schem file or directory")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint or model_checkpoint(args.model)
    model_name = args.model or (checkpoint.parent.name if checkpoint.stem == "network" else checkpoint.stem)
    if checkpoint.suffix == ".json":
        graph = Network.load(checkpoint)
    else:
        model, metadata = load_model(checkpoint)
        graph = network_from_packed(model, metadata.get("classes"))
    output = args.output or LETTERS / "exports" / f"{model_name}-v2"
    if output.suffix != ".schem":
        if args.weights_only:
            input_order = "screen" if args.with_input_screen else "standard"
            suffix = f"_weights_only_for_{input_order}_inputs"
        else:
            suffix = "_screen" if args.with_input_screen else "_guarded" if args.input_guard else ""
        output /= f"{model_name}{suffix}.schem"
    layout_file = checkpoint.with_name("layout.json")
    layout = load_stack_layout(layout_file) if layout_file.is_file() else None
    print(export_folded(
        idle_low_network(graph), output, layout=layout,
        full_weight_range=args.full_weight_range, input_guard=args.input_guard,
        with_input_screen=args.with_input_screen, weights_only=args.weights_only,
    ))
