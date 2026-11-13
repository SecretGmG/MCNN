"""Architecture-independent fitting, exact validation, and checkpoint selection."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .learning_data import load as load_data
from .models import REGISTRY, create
from .models import load as load_policy
from .models.components import TernaryHead


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 2000
    batch_size: int = 128
    learning_rate: float = 0.01
    warmup_fraction: float = 0.3
    validation_every: int = 100
    threads: int = 1


@torch.no_grad()
def metrics(model, split, batch_size=256):
    total = loss = agreement = 0
    unique = 0
    ties = 0
    for start in range(0, len(split["observations"]), batch_size):
        x = split["observations"][start : start + batch_size]
        legal = split["legal"][start : start + batch_size]
        targets = split["targets"][start : start + batch_size]
        scores = model(x, mode="exact").float().masked_fill(~legal, -1e9)
        loss += float(-(targets * F.log_softmax(scores, dim=1)).sum())
        best = scores == scores.max(1, keepdim=True).values
        agreement += float((best * targets).sum(1).div(best.sum(1)).sum())
        ties += int((best.sum(1) > 1).sum())
        unique += int((best.sum(1) == 1).sum())
        total += len(x)
    return {
        "positions": total,
        "cross_entropy": loss / total,
        "teacher_agreement_uniform_ties": agreement / total,
        "tied_best_fraction": ties / total,
        "unique_best_fraction": unique / total,
    }


def train_one(name, seed, dataset, output: Path, config: TrainConfig, data_sha256: str):
    torch.set_num_threads(config.threads)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = create(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train = dataset["splits"]["train"]
    validation = dataset["splits"]["validation"]
    history = []
    best = math.inf
    begin = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    initial = metrics(model, validation)
    model.save(
        output / "best.pt",
        {
            "seed": seed,
            "training": asdict(config),
            "step": 0,
            "data_sha256": data_sha256,
        },
    )
    best = initial["cross_entropy"]
    history.append({"step": 0, "validation": initial})
    for step in range(1, config.steps + 1):
        ids = torch.randint(
            len(train["observations"]), (config.batch_size,), generator=generator
        )
        x = train["observations"][ids].clone()
        targets = train["targets"][ids].clone()
        legal = train["legal"][ids].clone()
        flip = torch.rand(config.batch_size, generator=generator) < 0.5
        x[flip] = x[flip].reshape(-1, 2, 6, 7).flip(-1).reshape(-1, 84)
        targets[flip] = targets[flip].flip(1)
        legal[flip] = legal[flip].flip(1)
        progress = step / config.steps
        mode = "relaxed" if progress < config.warmup_fraction else "ste"
        for component in model.modules():
            if isinstance(component, TernaryHead):
                for layer in component.core.layers:
                    layer.quantization_progress = 1.0
                    layer.surrogate_temperature = 2.0 * (0.25**progress)
        optimizer.zero_grad(set_to_none=True)
        scores = model(x, mode=mode).float().masked_fill(~legal, -1e9)
        loss = -(targets * F.log_softmax(scores, dim=1)).sum(1).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite loss for {name}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model.constrain_()
        if step % config.validation_every == 0 or step == config.steps:
            validation_metrics = metrics(model, validation)
            history.append(
                {
                    "step": step,
                    "mode": mode,
                    "training_loss": float(loss.detach()),
                    "validation": validation_metrics,
                }
            )
            if validation_metrics["cross_entropy"] < best:
                best = validation_metrics["cross_entropy"]
                model.save(
                    output / "best.pt",
                    {
                        "seed": seed,
                        "training": asdict(config),
                        "step": step,
                        "data_sha256": data_sha256,
                    },
                )
            print(
                f"{name} seed={seed} step={step}: exact val CE={validation_metrics['cross_entropy']:.3f}, agreement={validation_metrics['teacher_agreement_uniform_ties']:.1%}",
                flush=True,
            )
    model, artifact = load_policy(output / "best.pt")
    report = {
        "architecture": name,
        "seed": seed,
        "training": asdict(config),
        "selected_step": artifact["metadata"]["step"],
        "seconds": time.perf_counter() - begin,
        "data_sha256": data_sha256,
        "parameters": sum(p.numel() for p in model.parameters()),
        "timing": model.timing(),
        "physicality": model.physicality(),
        "validation": metrics(model, validation),
        "test": metrics(model, dataset["splits"]["test"]),
        "history": history,
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def train_all(
    data_path: Path, output: Path, names=None, seeds=(1, 2, 3), config=TrainConfig()
):
    if (
        config.steps < 1
        or config.batch_size < 1
        or config.validation_every < 1
        or not 0 <= config.warmup_fraction < 1
    ):
        raise ValueError("invalid training configuration")
    if not seeds:
        raise ValueError("need at least one training seed")
    dataset = load_data(data_path)
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    names = list(REGISTRY) if names is None else names
    if (
        not names
        or len(set(names)) != len(names)
        or any(name not in REGISTRY for name in names)
    ):
        raise ValueError("need distinct registered model names")
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seeds must be distinct")
    reports = []
    selected = {}
    for name in names:
        candidates = []
        for seed in seeds:
            path = output / name / f"seed-{seed}"
            report = train_one(name, seed, dataset, path, config, digest)
            reports.append(report)
            candidates.append((report["validation"]["cross_entropy"], path / "best.pt"))
        selected[name] = str(
            min(candidates, key=lambda item: item[0])[1].relative_to(output)
        )
    result = {
        "format": "mcnn.queuennect4.training_run.v1",
        "data_sha256": digest,
        "config": asdict(config),
        "selection": "minimum exact validation cross-entropy; no tactical-suite or match results used",
        "selected": selected,
        "runs": reports,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
