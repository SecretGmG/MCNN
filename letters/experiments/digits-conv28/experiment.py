"""Compare compact shared binary window filters and integer score heads."""

import argparse
import hashlib
import math
import re
import subprocess
import time
import zipfile
from pathlib import Path

import torch
from mcnn.minecraft_network import (
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)
from mcnn_letters.checkpointing import atomic_json_save, atomic_torch_save
from mcnn_letters.data import _idx
from mcnn_letters.packed import PackedConfig, PackedNetwork
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
# size, kernel, stride, filters, feature bits, head, padding
CANDIDATES = {
    "28-binary-2": (28, 8, 5, 2, 1, "binary", 0),
    "28-binary-4": (28, 8, 5, 4, 1, "binary", 0),
    "28-ternary-1bit": (28, 8, 5, 2, 1, "ternary", 0),
    "28-ternary-2bit": (28, 8, 5, 2, 2, "ternary", 0),
    "28-ternary-4bit": (28, 8, 5, 2, 4, "ternary", 0),
    "28-ternary-2bit-tight": (28, 7, 7, 2, 2, "ternary", 0),
    "16-binary-4": (16, 8, 4, 4, 1, "binary", 0),
    "16-ternary-2bit": (16, 8, 4, 4, 2, "ternary", 0),
    "28-binary-2bit": (28, 8, 5, 2, 2, "binary", 0),
    "28-binary-6-small": (28, 6, 6, 6, 1, "binary", 1),
    "28-ternary-3-tight": (28, 7, 7, 3, 2, "ternary", 0),
    "28-binary-4-tiled": (28, 8, 7, 4, 1, "binary", 1),
    "28-ternary-4-tiled": (28, 8, 7, 4, 2, "ternary", 1),
    "28-ternary-3-overlap": (28, 8, 5, 3, 2, "ternary", 0),
    "16-binary-4-overlap": (16, 7, 3, 4, 1, "binary", 0),
    "28-binary-3-overlap": (28, 8, 5, 3, 1, "binary", 0),
    "28-ternary-4-overlap": (28, 8, 5, 4, 2, "ternary", 0),
    "28-ternary-6-small": (28, 6, 6, 6, 2, "ternary", 1),
    "28-binary-4-tiled-2bit": (28, 8, 7, 4, 2, "binary", 1),
    "16-binary-6-overlap": (16, 7, 3, 6, 1, "binary", 0),
    "28-binary-3-tiled-2bit": (28, 8, 7, 3, 2, "binary", 1),
    "28-binary-4-small": (28, 6, 6, 4, 1, "binary", 1),
    "28-ternary-4-overlap-1bit": (28, 8, 5, 4, 1, "ternary", 0),
    "28-ternary-4-overlap-4bit": (28, 8, 5, 4, 4, "ternary", 0),
}


def trajectories(archive, split):
    """Read original UNIPEN strokes without joining across pen-up events."""
    raw = subprocess.run(
        ["gzip", "-cd"],
        input=archive.read(f"pendigits-orig.{split}.Z"),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.decode()
    examples = []
    for segment in re.split(r"(?m)^\.SEGMENT DIGIT", raw)[1:]:
        label = int(re.search(r'"([0-9])"', segment).group(1))
        comment = re.search(r"(?m)^\.COMMENT\s+(\d+)\s+(\d+)\s+(\d+)", segment)
        assert comment and int(comment[1]) == label
        writer = int(comment[2])
        strokes = []
        for stroke in re.findall(r"(?ms)^\.PEN_DOWN\s*\n(.*?)^\.PEN_UP", segment):
            points = [
                [float(x), -float(y)]
                for x, y in re.findall(r"(?m)^\s*(\d+)\s+(\d+)\s*$", stroke)
            ]
            if points:
                strokes.append(torch.tensor(points))
        assert strokes
        examples.append((strokes, label, writer))
    return examples


def render(examples, size, variant):
    result = torch.zeros(len(examples), 1, size, size, dtype=torch.uint8)
    for i, (strokes, _, _) in enumerate(examples):
        points = torch.cat(strokes)
        low, high = points.amin(0), points.amax(0)
        extent = size * (0.69 if variant == "compact" else 0.80)
        scale = extent / max((high - low).max().item(), 1)
        offset = torch.tensor([1.0, -1.0]) if variant == "offset" else torch.zeros(2)
        for stroke in strokes:
            p = (stroke - (low + high) / 2) * scale + (size - 1) / 2 + offset
            ends = torch.cat((p[1:], p[-1:]))
            count = max(2, math.ceil((ends - p).abs().max().item()) * 3 + 1)
            xy = (
                p[:, None]
                + (ends - p)[:, None] * torch.linspace(0, 1, count)[None, :, None]
            )
            xy = xy.reshape(-1, 2).round().long().clamp(0, size - 1)
            result[i, 0, xy[:, 1], xy[:, 0]] = 1
    if variant == "thick":
        result = F.max_pool2d(result.float(), 3, 1, 1).byte()
    return result


def prepare():
    source = ROOT / "data"

    def read(stem):
        return (
            _idx((source / f"{stem}-images-idx3-ubyte.gz").read_bytes(), 3)[:, None],
            _idx((source / f"{stem}-labels-idx1-ubyte.gz").read_bytes(), 1).long(),
        )

    x, y = read("train")
    tx, ty = read("t10k")
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(2808))
    train, valid = order[6000:], order[:6000]
    with zipfile.ZipFile(source / "pendigits.zip") as archive:
        pen = trajectories(archive, "tra")
        test = trajectories(archive, "tes")
    assert len(pen) == 7494 and len(test) == 3498
    writers = sorted({e[2] for e in pen})
    held = {writers[i] for i in (1, 7, 13, 19, 25)}
    pen_train = [e for e in pen if e[2] not in held]
    pen_val = [e for e in pen if e[2] in held]
    for size in (16, 28):

        def resize(images, size=size):
            if size == 28:
                return images
            return torch.cat(
                [
                    F.interpolate(t.float(), (size, size), mode="area").round().byte()
                    for t in images.split(4096)
                ]
            )

        def pen_split(examples, variants, size=size):
            return (
                [render(examples, size, v) for v in variants],
                torch.tensor([e[1] for e in examples]),
            )

        variants = ("thin", "thick", "compact", "offset")
        training = {
            "mnist_train": (resize(x[train]), y[train]),
            "mnist_val": (resize(x[valid]).gt(105).byte(), y[valid]),
            "pen_train": pen_split(pen_train, variants),
            "pen_val": pen_split(pen_val, ("thin",)),
            "pen_val_thick": pen_split(pen_val, ("thick",)),
        }
        testing = {
            "mnist_test": (resize(tx).gt(105).byte(), ty),
            "pen_test": pen_split(test, ("thin",)),
            "pen_test_thick": pen_split(test, ("thick",)),
        }
        atomic_torch_save(training, ROOT / f"train-{size}.pt")
        atomic_torch_save(testing, ROOT / f"test-{size}.pt")
        print(size, {k: len(v[1]) for k, v in training.items()}, flush=True)
    atomic_json_save(
        {
            "pen_validation_writers": sorted(held),
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source.iterdir()
                if p.is_file()
            },
        },
        ROOT / "data-provenance.json",
    )


class Candidate(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        size, kernel, stride, filters, bits, engine, pad = CANDIDATES[name]
        self.engine = engine
        self.packed = PackedNetwork(
            PackedConfig(
                name=name,
                image=(size, size),
                conv=((kernel, kernel, stride, filters, bits, pad),),
                hidden=(),
                classes=10,
                weight_bits=4,
                rail_mode="auto",
                learned_weight_scale=True,
                learned_score_thresholds=True,
                score_bits=4,
                score_step=0.65,
                score_max=15,
                decision_rt=20,
            )
        )
        self.features = self.packed.config.layout()[-1]["inputs"]
        self.head = None
        if engine == "ternary":
            width = 4 * math.ceil(self.features / 4)
            self.head = MinecraftNetwork(
                MinecraftNetworkConfig(
                    width,
                    (
                        MinecraftLayerConfig(
                            width, width + 1, 15, active_output_size=10
                        ),
                    ),
                    input_max=2**bits - 1,
                    initial_weight_std=0.50,
                    surrogate_temperature=0.85,
                )
            )
            layer = self.head.layers[0]
            with torch.no_grad():
                step = 1.0 if bits < 4 else 2.0
                layer.bias.fill_(-7 * step)
                layer.threshold.copy_(
                    torch.arange(1, 15).expand_as(layer.threshold) * step
                )
        self.compiled = None

    def forward(self, images, amount):
        x, scale = self.packed.stages[0](
            images, images.new_tensor(1.0), self.packed.config, amount
        )
        if self.head is None:
            scores, _ = self.packed.stages[1](x, scale, self.packed.config, amount)
        else:
            self.head.layers[0].quantization_progress = amount
            inputs = F.pad(
                x.flatten(1), (0, self.head.config.input_size - self.features)
            )
            scores = self.head(inputs, mode="ste")[:, :10]
        return (scores - 7.0) * self.packed.config.score_step

    @torch.no_grad()
    def exact(self, images):
        x = self.compiled.stages[0](images, accelerated=True)
        if self.head is None:
            return self.compiled.stages[1](x, accelerated=True)
        inputs = F.pad(
            x.float().flatten(1), (0, self.head.config.input_size - self.features)
        )
        return self.head(inputs, mode="exact")[:, :10].long()

    @torch.no_grad()
    def constrain(self):
        self.packed.constrain_()
        if self.head is not None:
            for layer in self.head.layers:
                layer.clamp_parameters_()
                layer.weight.clamp_(-1, 1)


def measure(model, split):
    x, y = split
    if isinstance(x, list):
        x = x[0]
    correct = ties = 0
    for images, labels in zip(x.split(512), y.split(512), strict=True):
        codes = model.exact(images.float())
        correct += int((codes.argmax(1) == labels).sum())
        ties += int(((codes == codes.amax(1, keepdim=True)).sum(1) > 1).sum())
    return {
        "accuracy": correct / len(y),
        "correct": correct,
        "samples": len(y),
        "ties": ties,
    }


def run(name, steps, out, seed, warm=None, val_every=400, lr=0.002, mnist_only=False):
    torch.manual_seed(seed)
    model = Candidate(name)
    d = torch.load(ROOT / f"train-{CANDIDATES[name][0]}.pt", weights_only=True)
    mx, my = d["mnist_train"]
    px, py = d["pen_train"]
    model.packed.calibrate(mx[:512].gt(105).float())
    if warm:
        model.load_state_dict(torch.load(warm, weights_only=True)["state"])
    params = list(model.packed.stages[0].parameters()) + (
        list(model.packed.stages[1].parameters())
        if model.head is None
        else list(model.head.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = torch.Generator().manual_seed(seed + 9)
    best = (-1.0, -1.0)
    history = []
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for step in range(steps + 1):
        if step:
            mi = torch.randint(len(my), (96,), generator=rng)
            pi = torch.randint(len(py), (64,), generator=rng)
            threshold = int(torch.randint(65, 155, (), generator=rng))
            variant = int(torch.randint(len(px), (), generator=rng))
            x = torch.cat((mx[mi].gt(threshold), px[variant][pi].bool())).float()
            y = torch.cat((my[mi], py[pi]))
            if mnist_only:
                mi = torch.cat((mi, torch.randint(len(my), (64,), generator=rng)))
                x, y = mx[mi].gt(threshold).float(), my[mi]
            dy, dx = torch.randint(-2, 3, (2,), generator=rng).tolist()
            x = F.pad(x, (2, 2, 2, 2))[
                :, :, 2 - dy : 2 - dy + x.shape[-2], 2 - dx : 2 - dx + x.shape[-1]
            ]
            progress = step / steps
            amount = 1.0 if warm else min(1.0, max(0.0, (progress - 0.03) / 0.30))
            optimizer.param_groups[0]["lr"] = lr * (
                0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * progress))
            )
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, amount), y, label_smoothing=0.01)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            model.constrain()
        if step % val_every == 0 or step == steps:
            model.compiled = model.packed.compile()
            with torch.no_grad():
                scores = {
                    k: measure(model, d[k])
                    for k in ("mnist_val", "pen_val", "pen_val_thick")
                }
            model.compiled = None
            combined = (
                0.50 * scores["mnist_val"]["accuracy"]
                + 0.35 * scores["pen_val"]["accuracy"]
                + 0.15 * scores["pen_val_thick"]["accuracy"]
            )
            entry = {"step": step, "scores": scores, "objective": combined}
            history.append(entry)
            if (combined, scores["pen_val"]["accuracy"]) > best:
                best = (combined, scores["pen_val"]["accuracy"])
                atomic_torch_save(
                    {"name": name, "state": model.state_dict(), "validation": entry},
                    out / "best.pt",
                )
            atomic_json_save(
                {
                    "name": name,
                    "seed": seed,
                    "steps": steps,
                    "lr": lr,
                    "warm": str(warm) if warm else None,
                    "mnist_only": mnist_only,
                    "elapsed_seconds": time.monotonic() - start,
                    "history": history,
                },
                out / "training.json",
            )
            print(
                name,
                step,
                *(f"{v['accuracy']:.2%}" for v in scores.values()),
                f"objective={combined:.2%}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["prepare", *CANDIDATES])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=2808)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--val-every", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--mnist-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.name == "prepare":
        prepare()
    else:
        run(
            args.name,
            args.steps,
            args.out,
            args.seed,
            args.warm,
            args.val_every,
            args.lr,
            args.mnist_only,
        )
