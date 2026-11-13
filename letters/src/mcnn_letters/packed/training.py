"""Resumable quantization-aware training and exact validation for bit-plane models."""

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch.nn import functional as F

from ..checkpointing import atomic_json_save, atomic_torch_save
from ..data import load
from ..optimization import augment
from .model import CompiledNetwork, PackedConfig, PackedNetwork


@dataclass(frozen=True)
class PackedTrainConfig:
    steps: int = 12000
    batch_size: int = 128
    learning_rate: float = 0.0015
    validation_every: int = 1000
    checkpoint_every: int = 1000
    quant_start: float = 0.1
    quant_finish: float = 0.6
    teacher_weight: float = 0.25
    teacher_temperature: float = 2.0
    label_smoothing: float = 0.02
    weight_decay: float = 0.0001
    augmentation: bool = True
    seed: int = 1
    warm_start: str | None = None
    initialize_teacher_convs: bool = False
    recalibrate_weight_scales: bool = True
    classification_loss: str = "cross_entropy"
    one_hot_positive_weight: float = 2.0

    def __post_init__(self):
        if (
            self.classification_loss not in ("cross_entropy", "one_hot_bce")
            or self.one_hot_positive_weight <= 0
        ):
            raise ValueError("invalid classification objective")
        if (
            min(
                self.steps,
                self.batch_size,
                self.validation_every,
                self.checkpoint_every,
            )
            < 1
            or not 0 <= self.quant_start <= self.quant_finish <= 1
        ):
            raise ValueError("invalid packed training budget or quantization interval")


def load_teacher(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["format"] != "mcnn.raster_teacher.v1":
        raise ValueError(
            "unsupported teacher checkpoint; use the current binary-raster teacher"
        )
    from ..raster_teacher import RasterTeacher

    model = RasterTeacher(len(d["classes"]), tuple(d["shape"]))
    model.load_state_dict(d["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, d["classes"]


@torch.no_grad()
def initialize_convolutions(model, teacher):
    """Fold training-only teacher BN into matching student convolution weights."""
    from .model import QuantizedAffine

    if not hasattr(teacher, "features"):
        raise ValueError("teacher has no convolution features")
    modules = list(teacher.features)
    source = []
    for i, layer in enumerate(modules):
        if isinstance(layer, torch.nn.Conv2d):
            weight = layer.weight.detach().clone()
            bias = layer.bias.detach().clone()
            if i + 1 < len(modules) and isinstance(
                modules[i + 1], torch.nn.BatchNorm2d
            ):
                bn = modules[i + 1]
                factor = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                weight = weight * factor[:, None, None, None]
                bias = (bias - bn.running_mean) * factor + bn.bias
            source.append((weight, bias))
    index = 0
    for stage in model.stages:
        if not isinstance(stage, QuantizedAffine) or not stage.layout["kernel"]:
            continue
        if index >= len(source):
            break
        weight, bias = source[index]
        index += 1
        flat = weight.flatten(1)
        if stage.weight.shape[1] != flat.shape[1]:
            continue
        outputs = min(len(flat), len(stage.weight))
        stage.weight[:outputs].copy_(flat[:outputs])
        stage.bias[:outputs].copy_(bias[:outputs])


def metrics_from_scores(scores, labels, step):
    best = scores == scores.max(1, keepdim=True).values
    expected = best[torch.arange(len(labels)), labels].double() / best.sum(1)
    offset = step[2] if len(step) > 2 else 2 ** (step[0] - 1)
    logits = (scores.float() - offset) * step[1]
    return {
        "samples": len(labels),
        "accuracy": float((scores.argmax(1) == labels).double().mean()),
        "tie_averaged_accuracy": float(expected.mean()),
        "tie_policy": "first-index argmax, matching the app",
        "cross_entropy": float(F.cross_entropy(logits, labels)),
        "unique_best_fraction": float((best.sum(1) == 1).double().mean()),
    }


@torch.no_grad()
def evaluate(model, split, batch_size=256, return_scores=False):
    compiled = model.compile() if isinstance(model, PackedNetwork) else model
    scores = torch.cat(
        [
            compiled(
                compiled.config.preprocess(split["images"][i : i + batch_size]),
                mode="accelerated",
            ).cpu()
            for i in range(0, len(split["labels"]), batch_size)
        ]
    )
    m = metrics_from_scores(
        scores,
        split["labels"],
        (
            compiled.config.score_bits,
            compiled.config.score_step,
            compiled.config.score_zero,
        ),
    )
    return (m, scores) if return_scores else m


def load_warm_start(model, checkpoint):
    """Enable monotonic thresholds without changing the starting predictions."""
    previous = PackedConfig.from_dict(checkpoint["architecture"])
    target = model.config
    compatible = replace(
        previous,
        learned_activation_thresholds=target.learned_activation_thresholds,
        learned_score_thresholds=target.learned_score_thresholds,
    )
    if compatible != target:
        raise ValueError("warm-start architecture mismatch")
    # Disabling learned thresholds would silently discard the trained function.
    if (
        previous.learned_activation_thresholds
        and not target.learned_activation_thresholds
    ) or (previous.learned_score_thresholds and not target.learned_score_thresholds):
        raise ValueError(
            "cannot discard learned monotonic thresholds during warm-start"
        )
    expected = model.state_dict()
    supplied = dict(checkpoint["model"])
    for key in expected.keys() - supplied.keys():
        if not key.endswith(".activation_offsets"):
            raise ValueError(f"missing warm-start parameter {key}")
        supplied[key] = torch.zeros_like(expected[key])
    model.load_state_dict(supplied, strict=True)


def train(
    architecture,
    data_path,
    output,
    config=PackedTrainConfig(),
    teacher_path=None,
    resume=True,
):
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not architecture.timing()["under_300_seconds"]:
        raise ValueError("runtime budget exceeded")
    dataset = load(data_path, required_splits=("train", "validation"))
    if len(dataset["classes"]) != architecture.classes:
        raise ValueError("class mismatch")
    data_sha = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    teacher = None
    teacher_sha = None
    if teacher_path:
        teacher, classes = load_teacher(teacher_path)
        if not set(dataset["classes"]).issubset(classes):
            raise ValueError("teacher labels mismatch")
        teacher_indices = [classes.index(label) for label in dataset["classes"]]
        teacher_sha = hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest()
    if (output / "training.json").exists():
        report = json.loads((output / "training.json").read_text())
        if (
            PackedConfig.from_dict(report["architecture"]) != architecture
            or PackedTrainConfig(**report["training"]) != config
            or report["data_sha256"] != data_sha
            or report["teacher_sha256"] != teacher_sha
        ):
            raise ValueError("completed experiment differs")
        return report
    model = PackedNetwork(architecture)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_split = dataset["splits"]["train"]
    validation = dataset["splits"]["validation"]
    best = (-1.0, -math.inf)
    history = []
    first = 0
    scales_calibrated = False
    prior_seconds = 0.0
    start = time.perf_counter()
    if resume and (output / "last.pt").exists():
        d = torch.load(output / "last.pt", weights_only=True)
        if (
            PackedConfig.from_dict(d["architecture"]) != architecture
            or PackedTrainConfig(**d["training"]) != config
            or d["data_sha256"] != data_sha
            or d["teacher_sha256"] != teacher_sha
        ):
            raise ValueError("resume experiment differs")
        model.load_state_dict(d["model"])
        optimizer.load_state_dict(d["optimizer"])
        generator.set_state(d["generator"])
        first = d["step"]
        scales_calibrated = d.get("weight_scales_calibrated", False)
        history = d["history"]
        best = tuple(d["best"])
        prior_seconds = d["seconds"]
    else:
        if config.warm_start:
            d = torch.load(config.warm_start, weights_only=True)
            load_warm_start(model, d)
        else:
            if config.initialize_teacher_convs:
                if teacher is None:
                    raise ValueError(
                        "teacher convolution initialization requires a teacher"
                    )
                initialize_convolutions(model, teacher)
            ids = torch.randperm(len(train_split["labels"]), generator=generator)[:512]
            model.calibrate(architecture.preprocess(train_split["images"][ids]))

    def validate(step):
        nonlocal best
        m = evaluate(model, validation)
        history.append({"step": step, "validation": m})
        key = (m["accuracy"], -m["cross_entropy"])
        if key > best:
            best = key
            compiled = model.compile()
            assert compiled.physicality()["valid"]
            compiled.save(
                output / "best.pt",
                {
                    "classes": dataset["classes"],
                    "step": step,
                    "data_sha256": data_sha,
                    "training": asdict(config),
                    "teacher_sha256": teacher_sha,
                },
            )
            atomic_torch_save(
                {
                    "format": "mcnn.letters.packed_shadow.v1",
                    "architecture": architecture.to_dict(),
                    "model": model.state_dict(),
                    "step": step,
                    "data_sha256": data_sha,
                },
                output / "best-shadow.pt",
            )
        atomic_json_save(history, output / "history.json")
        print(
            f"{architecture.name} seed={config.seed} step={step}: exact val {m['accuracy']:.2%}",
            flush=True,
        )

    def save(step):
        atomic_torch_save(
            {
                "format": "mcnn.letters.packed_training.v1",
                "architecture": architecture.to_dict(),
                "training": asdict(config),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "generator": generator.get_state(),
                "weight_scales_calibrated": scales_calibrated,
                "step": step,
                "history": history,
                "best": best,
                "data_sha256": data_sha,
                "teacher_sha256": teacher_sha,
                "seconds": prior_seconds + time.perf_counter() - start,
            },
            output / "last.pt",
        )

    if first == 0:
        validate(0)
        save(0)
    for step in range(first + 1, config.steps + 1):
        if (
            config.recalibrate_weight_scales
            and not scales_calibrated
            and step >= max(1, math.ceil(config.quant_start * config.steps))
        ):
            calibrated = 0
            for stage in model.stages:
                if getattr(stage, "log_weight_scale", None) is not None:
                    stage.reset_weight_scale()
                    optimizer.state.pop(stage.log_weight_scale, None)
                    calibrated += 1
            scales_calibrated = True
            if calibrated:
                history.append(
                    {
                        "step": step,
                        "event": "learned weight scales recalibrated after floating warmup",
                        "layers": calibrated,
                    }
                )
                print(
                    f"{architecture.name}: recalibrated {calibrated} weight scales at step {step}",
                    flush=True,
                )
        ids = torch.randint(
            len(train_split["labels"]), (config.batch_size,), generator=generator
        )
        images = train_split["images"][ids].float()
        labels = train_split["labels"][ids]
        if config.augmentation:
            images = augment(images, generator)
        x = architecture.preprocess(images)
        progress = step / config.steps
        t = (
            1.0
            if config.quant_finish == config.quant_start
            else min(
                1.0,
                max(
                    0.0,
                    (progress - config.quant_start)
                    / (config.quant_finish - config.quant_start),
                ),
            )
        )
        amount = t * t * (3 - 2 * t)
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * (
                0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
            )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, "ste", amount)
        if config.classification_loss == "one_hot_bce":
            cap = (
                architecture.score_max
                if architecture.score_max is not None
                else 2**architecture.score_bits - 1
            )
            centered = (
                logits + (architecture.score_zero - cap / 2) * architecture.score_step
            )
            targets = F.one_hot(labels, architecture.classes).to(logits.dtype)
            loss = F.binary_cross_entropy_with_logits(
                centered,
                targets,
                pos_weight=logits.new_tensor(config.one_hot_positive_weight),
            )
        else:
            loss = F.cross_entropy(
                logits, labels, label_smoothing=config.label_smoothing
            )
        if teacher is not None and config.teacher_weight:
            with torch.no_grad():
                target = teacher(images)[:, teacher_indices]
            temperature = config.teacher_temperature
            kd = (
                F.kl_div(
                    F.log_softmax(logits / temperature, 1),
                    F.softmax(target / temperature, 1),
                    reduction="batchmean",
                )
                * temperature**2
            )
            loss = (1 - config.teacher_weight) * loss + config.teacher_weight * kd
        loss = loss + 1e-5 * sum(
            F.softplus(s.log_alpha).square()
            for s in model.stages
            if s.log_alpha is not None
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite packed loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model.constrain_()
        if step % config.validation_every == 0 or step == config.steps:
            validate(step)
        if step % config.checkpoint_every == 0 or step == config.steps:
            save(step)
    selected, metadata = CompiledNetwork.load(output / "best.pt")
    result = {
        "architecture": architecture.to_dict(),
        "training": asdict(config),
        "selected_step": metadata["step"],
        "validation": evaluate(selected, validation),
        "history": history,
        "data_sha256": data_sha,
        "teacher_sha256": teacher_sha,
        "timing": selected.timing(),
        "physicality": selected.physicality(),
        "training_seconds": prior_seconds + time.perf_counter() - start,
        "test": "not evaluated during exploration",
    }
    atomic_json_save(result, output / "training.json")
    return result
