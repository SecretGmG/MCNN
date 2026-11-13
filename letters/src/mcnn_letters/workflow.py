"""One current-model training entry point; no experiment-specific code paths."""

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import torch
from mcnn_neural import Network
from mcnn_neural.export import export_network

from mcnn_letters.checkpointing import atomic_json_save, atomic_torch_save
from mcnn_letters.data import select_classes
from mcnn_letters.dataset import prepare_current_data
from mcnn_letters.packed import PackedConfig, load_model
from mcnn_letters.packed.builder import network_from_packed
from mcnn_letters.packed.training import PackedTrainConfig, train

LETTERS = Path(__file__).resolve().parents[2]


@torch.no_grad()
def measure(model, split):
    if not len(split["labels"]):
        return {"samples": 0, "correct": 0, "accuracy": None}
    scores = torch.cat(
        [
            model(model.config.preprocess(x), mode="accelerated")
            for x in split["images"].split(256)
        ]
    )
    correct = scores.argmax(1) == split["labels"]
    return {
        "samples": len(correct),
        "correct": int(correct.sum()),
        "accuracy": float(correct.double().mean()),
    }


def recommended_model_name():
    registry = json.loads((LETTERS / "artifacts/hex12-clean/models.json").read_text())
    selected = registry.get("recommended", registry["default"])
    entry = next(row for row in registry["models"] if row["id"] == selected)
    return Path(entry["checkpoint"]).parent.name


def train_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", type=Path, default=LETTERS / "configs/train.json")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--monotonic",
        action="store_true",
        help="learn ordered thresholds for hidden features and final scores",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    args.model = args.model or recommended_model_name()
    torch.set_num_threads(1)
    folder = LETTERS / "models" / args.model
    if folder.parent != LETTERS / "models" or not folder.is_dir():
        raise ValueError("unknown current model")
    settings = json.loads(args.config.read_text())
    shadow = folder / "shadow.pt"
    architecture = PackedConfig.from_dict(
        torch.load(shadow, weights_only=True)["architecture"]
    )
    if args.monotonic:
        architecture = replace(
            architecture,
            learned_activation_thresholds=True,
            learned_score_thresholds=True,
        )
    current, metadata = load_model(folder / "model.pt")
    data, validation, version = prepare_current_data()
    classes = metadata.get("classes", data["classes"])
    if classes != data["classes"]:
        version += json.dumps(classes)
        indices = [data["classes"].index(label) for label in classes]
        data["classes"] = classes
        data["splits"] = {
            name: select_classes(split, indices)
            for name, split in data["splits"].items()
        }
        validation = {
            name: select_classes(split, indices) for name, split in validation.items()
        }
    key = hashlib.sha256(
        (
            version
            + json.dumps(architecture.to_dict(), sort_keys=True)
            + json.dumps(settings, sort_keys=True)
            + hashlib.sha256(shadow.read_bytes()).hexdigest()
        ).encode()
    ).hexdigest()[:16]
    output = args.output or LETTERS / "artifacts/hex12-clean/training" / key
    output.mkdir(parents=True, exist_ok=True)
    version_path = output / "data-version.json"
    if version_path.exists():
        if json.loads(version_path.read_text())["key"] != key:
            raise ValueError(
                "output contains a different data/model/config version; use a fresh directory"
            )
    else:
        if (output / "data.pt").exists():
            raise ValueError(
                "unversioned dataset already exists; use a fresh output directory"
            )
        atomic_json_save({"key": key}, version_path)
    if not (output / "data.pt").exists():
        atomic_torch_save(data, output / "data.pt")
    config = replace(PackedTrainConfig(**settings), warm_start=str(shadow))
    train(
        architecture,
        output / "data.pt",
        output,
        config,
        teacher_path=LETTERS / "teachers/teacher-0.pt"
        if config.teacher_weight
        else None,
    )
    candidate, candidate_metadata = load_model(output / "best.pt")

    def score(model):
        scan = measure(model, validation["scan"])
        human = measure(model, validation["human"])
        return (
            (
                0.8 * scan["accuracy"] + 0.2 * human["accuracy"]
                if human["samples"]
                else scan["accuracy"]
            ),
            scan,
            human,
        )

    new, scan, human = score(candidate)
    old, _, _ = score(current)
    published = False
    if args.publish and new > old and scan["accuracy"] >= 0.9:
        backup = folder / "previous"
        backup.mkdir(exist_ok=True)
        for filename in ("model.pt", "shadow.pt", "metrics.json"):
            shutil.copyfile(folder / filename, backup / filename)
        temporary = folder / "model.pt.tmp"
        shutil.copyfile(output / "best.pt", temporary)
        os.replace(temporary, folder / "model.pt")
        shutil.copyfile(output / "best-shadow.pt", shadow)
        metrics = {
            "validation": scan,
            "human_validation": human,
            "test": "not recomputed after retraining",
            "personal_diagnostic": "not used or recomputed",
            "checkpoint_sha256": hashlib.sha256(
                (folder / "model.pt").read_bytes()
            ).hexdigest(),
        }
        atomic_json_save(metrics, folder / "metrics.json")
        atomic_json_save(architecture.to_dict(), folder / "architecture.json")
        index_path = LETTERS / "models/index.json"
        index = json.loads(index_path.read_text())
        for row in index:
            if row["directory"] == args.model:
                row["pruned_test_accuracy"] = None
                row["checkpoint_sha256"] = metrics["checkpoint_sha256"]
        atomic_json_save(index, index_path)
        graph = network_from_packed(candidate, candidate_metadata.get("classes"))
        graph.save(folder / "network.json")
        if architecture.score_bits <= 4:
            export_network(graph, LETTERS / "exports" / args.model)
        registry_path = LETTERS / "artifacts/hex12-clean/models.json"
        registry = json.loads(registry_path.read_text())
        for entry in registry["models"]:
            if (registry_path.parent / entry["checkpoint"]).resolve() == (
                folder / "model.pt"
            ).resolve():
                entry["validation_accuracy"] = scan["accuracy"]
        registry["benchmark"] = (
            f"Retrained using current teacher-agreed data. Scanned validation {scan['accuracy']:.2%}; human validation {human['correct']}/{human['samples']}. Test not recomputed; previous model metrics are in its previous/ folder."
        )
        atomic_json_save(registry, registry_path)
        published = True
    atomic_json_save(
        {
            "published": published,
            "validation_objective": new,
            "previous_objective": old,
            "scan": scan,
            "human": human,
        },
        output / "result.json",
    )
    if args.result_file:
        atomic_json_save(
            {"published": published, "scan": scan, "human": human}, args.result_file
        )
    print(
        json.dumps(
            {
                "published": published,
                "output": str(output),
                "scan": scan,
                "human": human,
            }
        )
    )


def export_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export every network module with explicit necessary hardware boundaries"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    args.model = args.model or recommended_model_name()
    folder = LETTERS / "models" / args.model
    checkpoint = args.checkpoint or folder / "model.pt"
    if not args.checkpoint and not checkpoint.exists():
        checkpoint = folder / "network.json"
    if checkpoint.suffix == ".json":
        graph = Network.load(checkpoint)
    else:
        model, metadata = load_model(checkpoint)
        graph = network_from_packed(model, metadata.get("classes"))
    print(export_network(graph, args.output or LETTERS / "exports" / args.model))
