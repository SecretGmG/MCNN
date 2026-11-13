"""Integer weighted-sum/monotonic networks, with exact bookshelf binary expansion.

All deployment affine inputs are binary bit rails, with complements when needed. Signed logical
weights expand into one nonzero polarity per bit; even physical rows are positive,
odd rows negative with a safe positive bias. Multilevel hidden codes require
explicit bit encoders. The binary-only classifier instead uses one threshold per
hidden neuron; final class scores may count multiple thresholds.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..checkpointing import atomic_torch_save
from .pool import CompiledPool, QuantizedPool


@dataclass(frozen=True)
class PackedConfig:
    name: str
    image: tuple[int, int] = (28, 28)
    input_threshold: float = 0.25
    conv: tuple[
        tuple[int, int, int, int, int], ...
    ] = ()  # kernel h/w, stride, channels, bits
    conv_replicas: tuple[int, ...] = ()  # zero means one engine per window
    pool_after: tuple[tuple[int, str, int, int, int], ...] = ()
    hidden: tuple[tuple[int, int], ...] = ((128, 4),)
    classes: int = 26
    weight_bits: int = 8
    rail_mode: str = "dual"
    learned_weight_scale: bool = False
    learned_activation_thresholds: bool = False
    learned_score_thresholds: bool = False
    score_bits: int = 12
    score_step: float = 0.0625
    score_max: int | None = None
    rail_handoff_rt: int = 8
    decision_rt: int = 60
    input_resize: str = "adaptive"

    def __post_init__(self):
        if (
            not self.name
            or min(*self.image, self.classes) < 1
            or self.weight_bits not in (2, 3, 4, 6, 8)
            or self.rail_mode not in ("dual", "auto")
        ):
            raise ValueError("invalid packed dimensions or weight precision")
        if self.input_resize not in ("adaptive", "pixel_area"):
            raise ValueError("unknown input resize method")
        if not 0 <= self.input_threshold < 1:
            raise ValueError("input threshold must be in [0,1)")
        if not 1 <= self.score_bits <= 12 or self.score_step <= 0:
            raise ValueError("invalid score representation")
        if self.score_max is not None and not 1 <= self.score_max < 2**self.score_bits:
            raise ValueError("score cap must fit its bit width")
        if any(bits not in (1, 2, 3, 4) or width < 1 for width, bits in self.hidden):
            raise ValueError("invalid hidden stage")
        if any(n < 0 for n in self.conv_replicas):
            raise ValueError("negative replica count")
        if (
            self.rail_handoff_rt < 0
            or self.decision_rt < 0
            or any(not 0 <= p[0] < len(self.conv) for p in self.pool_after)
        ):
            raise ValueError("invalid timing allowance or pooling index")
        if self.learned_activation_thresholds and self.conv:
            raise ValueError(
                "learned activation thresholds currently require dense stages"
            )
        self.layout()

    @property
    def score_zero(self):
        return (
            (self.score_max if self.score_max is not None else 2**self.score_bits - 1)
            + 1
        ) // 2

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for key in (
            "image",
            "conv",
            "hidden",
            "pool_after",
            "conv_replicas",
        ):
            if key in d:
                d[key] = tuple(
                    tuple(x) if isinstance(x, (list, tuple)) else x for x in d[key]
                )
        return cls(**d)

    def preprocess(self, images):
        return preprocess(images, self.image, self.input_threshold, self.input_resize)

    def layout(self):
        h, w = self.image
        channels = 1
        bits = 1
        stages = []
        for index, spec in enumerate(self.conv):
            kh, kw, stride, out, outbits = spec[:5]
            padding = spec[5] if len(spec) == 6 else 0
            if min(kh, kw, stride, out) < 1 or outbits not in (1, 2, 3, 4):
                raise ValueError("invalid convolution")
            oh, ow = (
                (h + 2 * padding - kh) // stride + 1,
                (w + 2 * padding - kw) // stride + 1,
            )
            if min(oh, ow) < 1:
                raise ValueError("empty convolution")
            stages.append(
                {
                    "inputs": channels * kh * kw,
                    "kind": "affine",
                    "padding": padding,
                    "replicas": self.conv_replicas[index]
                    if index < len(self.conv_replicas)
                    else 1,
                    "outputs": out,
                    "input_bits": bits,
                    "output_bits": outbits,
                    "kernel": (kh, kw),
                    "stride": stride,
                    "map": (oh, ow),
                    "windows": oh * ow,
                    "final": False,
                }
            )
            channels, h, w, bits = out, oh, ow, outbits
            for after, kind, kernel, pool_stride, pool_bits in self.pool_after:
                if after != index:
                    continue
                if kind not in ("max", "mean") or pool_bits not in (2, 3, 4):
                    raise ValueError("invalid pooling kind or precision")
                ph, pw = (h, w) if kernel == 0 else (kernel, kernel)
                if min(ph, pw, pool_stride) < 1 or min(h - ph, w - pw) < 0:
                    raise ValueError("invalid pool dimensions")
                if kind == "max" and (bits * ph * pw > 30 or pool_bits != bits):
                    raise ValueError(
                        "max pool tuple encoding exceeds i32 or changes precision"
                    )
                oh, ow = (h - ph) // pool_stride + 1, (w - pw) // pool_stride + 1
                stages.append(
                    {
                        "kind": "pool",
                        "pool": kind,
                        "inputs": ph * pw,
                        "outputs": channels,
                        "input_bits": bits,
                        "output_bits": pool_bits,
                        "kernel": (ph, pw),
                        "stride": pool_stride,
                        "map": (oh, ow),
                        "windows": oh * ow,
                        "replicas": 0,
                        "final": False,
                    }
                )
                h, w, bits = oh, ow, pool_bits
        inputs = channels * h * w
        for out, outbits in self.hidden:
            stages.append(
                {
                    "inputs": inputs,
                    "outputs": out,
                    "input_bits": bits,
                    "output_bits": outbits,
                    "output_max": 2**outbits - 1,
                    "kernel": None,
                    "stride": 1,
                    "map": None,
                    "windows": 1,
                    "final": False,
                }
            )
            inputs, bits = out, outbits
        stages.append(
            {
                "inputs": inputs,
                "outputs": self.classes,
                "input_bits": bits,
                "output_bits": self.score_bits,
                "output_max": self.score_max
                if self.score_max is not None
                else 2**self.score_bits - 1,
                "kernel": None,
                "stride": 1,
                "map": None,
                "windows": 1,
                "final": True,
            }
        )
        for stage in stages:
            stage["dual_rails"] = not (
                self.rail_mode == "auto"
                and stage.get("kind") != "pool"
                and (2 ** (self.weight_bits - 1) - 1) * 2 ** (stage["input_bits"] - 1)
                <= 15
            )
            if stage.get("kind") == "pool":
                stage["dual_rails"] = False
                stage["positive_padding"] = stage["pool"] == "max"
        return stages

    def timing(self):
        stages = []
        for d in self.layout():
            fanin = (2 if d["dual_rails"] else 1) * d["input_bits"] * d["inputs"]
            replicas = d.get("replicas", 1) or d["windows"]
            scan = (
                2 * math.ceil(d["windows"] / replicas)
                if d["kernel"] and d.get("kind") != "pool"
                else 0
            )
            lanes = (
                math.ceil(self.score_bits / 4) if d["final"] else 2 * d["output_bits"]
            )
            stages.append(
                {
                    **d,
                    "physical_binary_inputs": fanin,
                    "engine_copies": replicas
                    * (d["outputs"] if d.get("kind") == "pool" else 1),
                    "parallel_output_rows": d["outputs"]
                    * lanes
                    * (2 if d.get("positive_padding") else 1),
                    "lead_rt": fanin + 8,
                    "scan_rt": scan,
                    "rail_handoff_rt": self.rail_handoff_rt,
                    "total_rt": fanin + 8 + scan + self.rail_handoff_rt,
                }
            )
        total = sum(s["total_rt"] for s in stages) + self.decision_rt
        return {
            "stages": stages,
            "decision_rt": self.decision_rt,
            "total_rt": total,
            "cold_seconds": total / 10,
            "under_300_seconds": total < 3000,
            "status": "conditional planning estimate, not measured hardware",
            "assumptions": [
                "all physical binary input rails counted; complements omitted only when every signed bit coefficient fits both row bounds [-15,15]",
                "binary engine n+8 RT; windows 2 RT each per recorded engine replica, channels parallel",
                "pooling has a dedicated binary engine per local channel/window; all bit inputs charged",
                "arbitrary output activations emit individual bits/complements or score nibbles within the 8 RT tail",
                "extra 8 RT per stage for rail creation/handoff; 60 RT three-nibble class selection",
                "no size constraint; binary expansion duplicates many weight rows",
                "physical input image is preloaded at the recorded resolution; resizing is offline preprocessing",
            ],
        }


def _pixel_overlap(source, target, device):
    # Use integer endpoints in units of 1/target of a source pixel.
    destination_start = torch.arange(target, device=device)[:, None] * source
    source_start = torch.arange(source, device=device)[None, :] * target
    return (
        (
            torch.minimum(destination_start + source, source_start + target)
            - torch.maximum(destination_start, source_start)
        )
        .clamp_min(0)
        .float()
    )


def preprocess(images, shape, threshold=0.25, resize="adaptive"):
    if tuple(images.shape[-2:]) == tuple(shape):
        return images.float()
    if resize == "adaptive":
        coverage = F.interpolate(images.float(), size=shape, mode="area")
    elif resize == "pixel_area":
        height, width = images.shape[-2:]
        rows = _pixel_overlap(height, shape[0], images.device)
        columns = _pixel_overlap(width, shape[1], images.device)
        coverage = (rows @ images.float() @ columns.T) / (height * width)
    else:
        raise ValueError("unknown input resize method")
    return (coverage > threshold).float()


def _patches(values, layout):
    if not layout["kernel"]:
        return values.flatten(1), None
    b = len(values)
    if layout.get("padding", 0):
        p = layout["padding"]
        values = F.pad(values, (p, p, p, p))
    kh, kw = layout["kernel"]
    patches = values.unfold(2, kh, layout["stride"]).unfold(3, kw, layout["stride"])
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
        b, -1, values.shape[1] * kh * kw
    )
    return patches.reshape(-1, patches.shape[-1]), b


def _restore(values, b, layout):
    if b is None:
        return values
    h, w = layout["map"]
    return (
        values.reshape(b, h * w, layout["outputs"])
        .transpose(1, 2)
        .reshape(b, layout["outputs"], h, w)
    )


def integer_codes(z, thresholds):
    return torch.searchsorted(thresholds.contiguous(), z.T.contiguous(), right=False).T


class QuantizedAffine(nn.Module):
    def __init__(
        self,
        layout,
        weight_bits,
        learned_weight_scale=False,
        learned_activation_thresholds=False,
        learned_score_thresholds=False,
        score_zero=0,
    ):
        super().__init__()
        self.layout = layout
        self.weight_bits = weight_bits
        self.weight = nn.Parameter(torch.empty(layout["outputs"], layout["inputs"]))
        self.bias = nn.Parameter(torch.zeros(layout["outputs"]))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.log_weight_scale = (
            nn.Parameter(torch.zeros(layout["outputs"]))
            if learned_weight_scale
            else None
        )
        self.activation_zero = score_zero if layout["final"] else 0
        self.activation_offsets = (
            nn.Parameter(
                torch.zeros(
                    layout["outputs"],
                    layout.get("output_max", 2 ** layout["output_bits"] - 1),
                )
            )
            if (learned_activation_thresholds and not layout["final"])
            or (learned_score_thresholds and layout["final"])
            else None
        )
        self.reset_weight_scale()
        self.log_alpha = (
            nn.Parameter(torch.tensor(1.5)) if not layout["final"] else None
        )

    def output_scale(self, config):
        return (
            self.weight.new_tensor(config.score_step)
            if self.layout["final"]
            else F.softplus(self.log_alpha)
            / self.layout.get("output_max", 2 ** self.layout["output_bits"] - 1)
        )

    @torch.no_grad()
    def reset_weight_scale(self):
        if self.log_weight_scale is not None:
            maximum = 2 ** (self.weight_bits - 1) - 1
            scale = (2 * self.weight.abs().mean(1) / math.sqrt(maximum)).clamp_min(1e-6)
            self.log_weight_scale.copy_(torch.log(torch.expm1(scale)))

    def quantized_weight(self):
        maximum = 2 ** (self.weight_bits - 1) - 1
        scale = (
            self.weight.detach().abs().amax(1).clamp_min(1e-6) / maximum
            if self.log_weight_scale is None
            else F.softplus(self.log_weight_scale).clamp_min(1e-6)
        )
        integers = (
            (self.weight.detach() / scale[:, None])
            .round()
            .clamp(-maximum, maximum)
            .to(torch.int16)
        )
        return integers, scale

    def normalized_activation_thresholds(self):
        if self.activation_offsets is None:
            raise ValueError("stage has uniform activation thresholds")
        levels = (
            torch.arange(self.activation_offsets.shape[1], device=self.weight.device)
            + 0.5
            - self.activation_zero
        )
        return (levels[None, :] + self.activation_offsets).sort(dim=1).values

    def threshold_table(self, input_scale, config):
        integers, scale = self.quantized_weight()
        bits = self.layout["output_bits"]
        levels = self.layout.get("output_max", 2**bits - 1) + 1
        offset = config.score_zero if self.layout["final"] else 0
        boundaries = (
            torch.arange(levels - 1, device=self.weight.device, dtype=torch.float64)
            + 0.5
            - offset
        ) * self.output_scale(config).detach().double()
        boundaries = boundaries[None, :]
        if self.activation_offsets is not None:
            boundaries = (
                self.normalized_activation_thresholds().detach().double()
                * self.output_scale(config).detach().double()
            )
        threshold = (
            torch.ceil(
                (boundaries - self.bias.detach().double()[:, None])
                / (input_scale.detach().double() * scale.double())[:, None]
            )
            - 1
        )
        maximum_input = 2 ** self.layout["input_bits"] - 1
        low = integers.long().clamp(max=0).sum(1) * maximum_input
        high = integers.long().clamp(min=0).sum(1) * maximum_input
        threshold = threshold.clamp(min=low[:, None] - 1, max=high[:, None]).long()
        return integers, scale, threshold

    def forward(self, values, input_scale, config, amount=1.0, mode="ste"):
        integers, scale, thresholds = self.threshold_table(input_scale, config)
        if mode == "exact":
            x, b = _patches(values, self.layout)
            return _restore(
                integer_codes(F.linear(x.long(), integers.long()), thresholds).float(),
                b,
                self.layout,
            ), self.output_scale(config)
        if self.log_weight_scale is None:
            weight = (
                self.weight
                + amount * (integers.float() * scale[:, None] - self.weight).detach()
            )
        else:
            maximum = 2 ** (self.weight_bits - 1) - 1
            grad_scale = 1 / math.sqrt(self.layout["inputs"] * maximum)
            ls = scale.detach() + grad_scale * (scale - scale.detach())
            normalized = (self.weight / ls[:, None]).clamp(-maximum, maximum)
            q = normalized + (normalized.round() - normalized).detach()
            weight = (1 - amount) * self.weight + amount * q * ls[:, None]
        real = spatial_linear(values * input_scale, weight, self.bias, self.layout)
        output_scale = self.output_scale(config)
        offset = config.score_zero if self.layout["final"] else 0
        soft = (real / output_scale + offset).clamp(
            0, self.layout.get("output_max", 2 ** self.layout["output_bits"] - 1)
        )
        if self.layout["final"] and config.score_bits <= 4:
            # Tiny score ranges saturate during warm-starting. Keep the exact
            # clipped forward value, but allow incorrect saturated scores to recover.
            raw_codes = real / output_scale + offset
            soft = raw_codes + (soft - raw_codes).detach()
        if self.activation_offsets is not None:
            activation_thresholds = self.normalized_activation_thresholds()
            soft = torch.sigmoid(
                ((real / output_scale).unsqueeze(-1) - activation_thresholds) / 0.5
            ).sum(-1)
        if amount >= 1:
            hard = accelerated_codes(
                values.detach(), integers, thresholds, self.layout
            ).float()
            q = hard + (soft - soft.detach())
        else:
            rounded = torch.floor(soft.detach() + 0.5).clamp(
                0, self.layout.get("output_max", 2 ** self.layout["output_bits"] - 1)
            )
            if self.activation_offsets is not None:
                rounded = (
                    ((real / output_scale).unsqueeze(-1) > activation_thresholds)
                    .sum(-1)
                    .to(soft.dtype)
                )
            q = soft + amount * (rounded - soft).detach()
        return q, output_scale


def spatial_linear(values, weight, bias, layout):
    if not layout["kernel"]:
        return F.linear(values.flatten(1), weight, bias)
    kh, kw = layout["kernel"]
    kernel = weight.reshape(layout["outputs"], -1, kh, kw)
    return F.conv2d(
        values, kernel, bias, stride=layout["stride"], padding=layout.get("padding", 0)
    )


def accelerated_codes(values, weight, thresholds, layout):
    """CPU fp32 is exact for these integer products and all partial sums.

    The absolute-sum guard bounds every possible reduction ordering below 2**24.
    Canonical deployment inference remains an independent int64 implementation.
    """
    if values.device.type != "cpu" or not torch.equal(values, values.round()):
        raise ValueError("exact acceleration requires integer-valued CPU inputs")
    bound = weight.double().abs().sum(1) * values.detach().abs().max().double()
    if not bool((bound < 2**24).all()):
        raise ValueError("integer sum exceeds exact fp32 range")
    z = spatial_linear(values.float(), weight.float(), None, layout).long()
    if layout["kernel"]:
        batch = z.shape[0]
        flat = z.permute(0, 2, 3, 1).reshape(-1, layout["outputs"])
        return _restore(integer_codes(flat, thresholds), batch, layout)
    return integer_codes(z, thresholds)


class PackedNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stages = nn.ModuleList(
            [
                QuantizedPool(d)
                if d.get("kind") == "pool"
                else QuantizedAffine(
                    d,
                    config.weight_bits,
                    config.learned_weight_scale,
                    config.learned_activation_thresholds,
                    config.learned_score_thresholds,
                    config.score_zero,
                )
                for d in config.layout()
            ]
        )

    def codes(self, images, mode="exact", amount=1.0):
        if tuple(images.shape[1:]) != (1, *self.config.image):
            raise ValueError("physical input shape mismatch")
        if not ((images == 0) | (images == 1)).all():
            raise ValueError("binary inputs required")
        x = images.float()
        scale = x.new_tensor(1.0)
        for stage in self.stages:
            x, scale = stage(x, scale, self.config, amount, mode)
        return x

    def forward(self, images, mode="exact", amount=1.0):
        codes = self.codes(images, mode, amount)
        return (codes - self.config.score_zero) * self.config.score_step

    @torch.no_grad()
    def calibrate(self, images):
        x = images.float()
        scale = x.new_tensor(1.0)
        for stage in self.stages:
            if isinstance(stage, QuantizedPool):
                stage.calibrate(x, scale)
                x, scale = stage(x, scale, self.config, 0, "ste")
                continue
            stage.reset_weight_scale()
            values, b = _patches(x, stage.layout)
            real = F.linear(values * scale, stage.weight, stage.bias)
            if stage.log_alpha is not None:
                alpha = torch.quantile(F.relu(real).flatten(), 0.995).clamp(0.25, 8)
                stage.log_alpha.copy_(torch.log(torch.expm1(alpha)))
                scale = stage.output_scale(self.config)
                x = _restore(
                    (real / scale).clamp(
                        0,
                        stage.layout.get(
                            "output_max", 2 ** stage.layout["output_bits"] - 1
                        ),
                    ),
                    b,
                    stage.layout,
                )

    @torch.no_grad()
    def constrain_(self):
        for stage in self.stages:
            if isinstance(stage, QuantizedAffine):
                if stage.activation_offsets is not None:
                    stage.activation_offsets.clamp_(-8, 8)
                stage.weight.clamp_(-8, 8)
                stage.bias.clamp_(-64, 64)
                if stage.log_weight_scale is not None:
                    stage.log_weight_scale.clamp_(-12, 2)
            if stage.log_alpha is not None:
                stage.log_alpha.clamp_(-5, 8)

    @torch.no_grad()
    def compile(self):
        result = CompiledNetwork(self.config)
        scale = self.stages[0].weight.new_tensor(1.0)
        for source, target in zip(self.stages, result.stages, strict=True):
            if isinstance(source, QuantizedPool):
                target.thresholds.copy_(source.threshold_table(scale))
                scale = source.output_scale(scale)
            else:
                integers, _, thresholds = source.threshold_table(scale, self.config)
                target.weight.copy_(integers)
                target.thresholds.copy_(thresholds)
                scale = source.output_scale(self.config)
        return result


class CompiledAffine(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        self.register_buffer(
            "weight",
            torch.zeros(layout["outputs"], layout["inputs"], dtype=torch.int16),
        )
        self.register_buffer(
            "thresholds",
            torch.zeros(
                layout["outputs"],
                layout.get("output_max", 2 ** layout["output_bits"] - 1),
                dtype=torch.int64,
            ),
        )

    def forward(self, values, accelerated=False):
        if accelerated:
            return accelerated_codes(values, self.weight, self.thresholds, self.layout)
        x, b = _patches(values, self.layout)
        z = F.linear(x.long(), self.weight.long())
        return _restore(integer_codes(z, self.thresholds), b, self.layout)

    def binary_engine(
        self, *, score_bits=False, score_complements=True, lanes_override=None
    ):
        """Materialize binary input rails and legal alternating bookshelf rows."""
        d = self.layout
        bits = d["input_bits"]
        coefficients = (
            self.weight.long()[:, :, None] * (2 ** torch.arange(bits))[None, None, :]
        ).flatten(1)
        positive = coefficients.clamp(min=0)
        negative = (-coefficients).clamp(min=0)
        total = coefficients.abs().sum(1)
        negative_sum = negative.sum(1)
        lanes = (
            math.ceil(d["output_bits"] / 4)
            if d["final"] and not score_bits
            else 2 * d["output_bits"]
        )
        if score_bits and not score_complements:
            lanes = d["output_bits"]
        if lanes_override is not None:
            if type(lanes_override) is not int or lanes_override < 1:
                raise ValueError("invalid output lane count")
            lanes = lanes_override
        rows = d["outputs"] * lanes
        if d.get("positive_padding"):
            if not bool((coefficients >= 0).all()):
                raise ValueError("positive-only plan requires nonnegative coefficients")
            weights = torch.zeros(2 * rows, coefficients.shape[1], dtype=torch.int64)
            weights[::2] = coefficients.repeat_interleave(lanes, 0)
            return (
                weights,
                torch.zeros(2 * rows, dtype=torch.int64),
                negative_sum,
                lanes,
            )
        if not d.get("dual_rails", True):
            if coefficients.abs().max() > 15:
                raise ValueError("single-rail signed coefficient exceeds +/-15")
            return (
                coefficients.repeat_interleave(lanes, 0),
                negative_sum.repeat_interleave(lanes),
                negative_sum,
                lanes,
            )
        weights = torch.zeros(rows, 2 * coefficients.shape[1], dtype=torch.int64)
        biases = torch.zeros(rows, dtype=torch.int64)
        for row in range(rows):
            f = row // lanes
            if row % 2 == 0:
                weights[row, 0::2] = positive[f]
                weights[row, 1::2] = negative[f]
            else:
                weights[row, 0::2] = -negative[f]
                weights[row, 1::2] = -positive[f]
                biases[row] = total[f]
        return weights, biases, negative_sum, lanes

    def physicality(self):
        bits = self.layout["input_bits"]
        w = self.weight.long()
        active = (w != 0).sum(1) * bits
        magnitude = w.abs().sum(1) * (2**bits - 1)
        largest = w.abs().max().item() * 2 ** (bits - 1)
        return {
            "valid": bool(
                (magnitude + 15 * active <= 2**31 - 1).all()
                and largest + 15 <= 2**31 - 1
                and (
                    self.layout.get("dual_rails", True)
                    or largest <= 15
                    or (self.layout.get("positive_padding") and bool((w >= 0).all()))
                )
                and (self.thresholds[:, 1:] >= self.thresholds[:, :-1]).all()
            ),
            "maximum_raw_sum": int(magnitude.max()),
            "maximum_starting_signal": int((magnitude + 15 * active).max()),
            "maximum_bookshelf_constant": int(largest + 15),
        }

    def engine_forward(self, values, *, score_bits=False, score_complements=True):
        """Slow audit through the expanded physical binary weight rows."""
        x, b = _patches(values, self.layout)
        bits = self.layout["input_bits"]
        bitvalues = ((x.long()[:, :, None] >> torch.arange(bits)) & 1).flatten(1)
        dual = (
            torch.stack((bitvalues, 1 - bitvalues), -1).flatten(1)
            if self.layout.get("dual_rails", True)
            else bitvalues
        )
        weights, biases, negative, lanes = self.binary_engine(
            score_bits=score_bits, score_complements=score_complements
        )
        raw = F.linear(dual, weights, biases)
        if self.layout.get("positive_padding"):
            raw = raw[:, ::2]
        outputs = []
        for f in range(self.layout["outputs"]):
            z = raw[:, f * lanes] - negative[f]
            assert torch.equal(
                raw[:, f * lanes : f * lanes + lanes],
                (z + negative[f])[:, None].expand(-1, lanes),
            )
            code = integer_codes(z[:, None], self.thresholds[f : f + 1]).flatten()
            if self.layout["final"] and not score_bits:
                digits = [(code >> (4 * i)) & 15 for i in range(lanes)]
                restored = sum(v << (4 * i) for i, v in enumerate(digits))
            else:
                outputbits = [
                    (code >> i) & 1 for i in range(self.layout["output_bits"])
                ]
                restored = sum(v << i for i, v in enumerate(outputbits))
            outputs.append(restored)
        return _restore(torch.stack(outputs, 1), b, self.layout)


class CompiledNetwork(nn.Module):
    format = "mcnn.letters.binary_bitplanes.v1"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stages = nn.ModuleList(
            [
                CompiledPool(d) if d.get("kind") == "pool" else CompiledAffine(d)
                for d in config.layout()
            ]
        )

    def forward(self, images, mode="exact"):
        if (
            tuple(images.shape[1:]) != (1, *self.config.image)
            or not ((images == 0) | (images == 1)).all()
        ):
            raise ValueError("expected binary physical input image")
        values = images.long()
        for stage in self.stages:
            values = (
                stage(values, accelerated=True)
                if mode == "accelerated" and isinstance(stage, CompiledAffine)
                else stage(values)
            )
        return values

    def logits(self, images):
        return (self(images).float() - self.config.score_zero) * self.config.score_step

    def timing(self):
        return self.config.timing()

    def physicality(self):
        stages = [s.physicality() for s in self.stages]
        return {
            "valid": all(s["valid"] for s in stages),
            "stages": stages,
            "activation_hardware": "hidden bit/complement activations remain external; final <=15 threshold-tail export is available, with user-supplied count readout",
        }

    def save(self, path, metadata=None):
        atomic_torch_save(
            {
                "format": self.format,
                "config": self.config.to_dict(),
                "state_dict": self.state_dict(),
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d["format"] != cls.format:
            raise ValueError("unsupported bitplane artifact")
        model = cls(PackedConfig.from_dict(d["config"]))
        model.load_state_dict(d["state_dict"], strict=True)
        if not model.physicality()["valid"]:
            raise ValueError("unsafe bookshelf constants")
        return model.eval(), d["metadata"]
