"""Exact streamed Minecraft classifier for a 16x16 hexadecimal display."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .minecraft_network import (
    ForwardMode,
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)


DISPLAY_SIZE = 16
INPUT_SIZE = DISPLAY_SIZE * DISPLAY_SIZE
CLASS_COUNT = 16


@dataclass(frozen=True)
class HexClassifierConfig:
    """The fixed physical architecture selected for the hexadecimal demo."""

    hidden_sizes: tuple[int, int] = (128, 32)
    shift_depths: tuple[int, int, int] = (3, 2, 3)
    activation_steps: tuple[int, int, int] = (3, 3, 7)
    initial_weight_std: float = 0.8
    surrogate_temperature: float = 2.0

    def __post_init__(self) -> None:
        if self.hidden_sizes != (128, 32):
            raise ValueError("hex classifier hidden sizes must be (128, 32)")
        if self.shift_depths != (3, 2, 3):
            raise ValueError("hex classifier diagonal widths must be (32, 24, 32)")
        if self.activation_steps != (3, 3, 7):
            raise ValueError("hex classifier activation caps must be (3, 3, 7)")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> HexClassifierConfig:
        data = dict(values)
        for key in ("hidden_sizes", "shift_depths", "activation_steps"):
            data[key] = tuple(data[key])  # type: ignore[arg-type]
        return cls(**data)  # type: ignore[arg-type]


def encode_display(images: Tensor) -> Tensor:
    """Map four horizontal four-row bands to the temporal slots."""
    if images.ndim != 3 or images.shape[1:] != (DISPLAY_SIZE, DISPLAY_SIZE):
        raise ValueError("expected [batch, 16, 16] binary images")
    batch = len(images)
    bands = images.reshape(batch, 4, 4, 16).reshape(batch, 4, 64)
    return bands.transpose(1, 2).reshape(batch, INPUT_SIZE)


class HexClassifier(nn.Module):
    """Classify a complete 16x16 display as 0-F in one physical pass."""

    model_type = "minecraft_hex16_classifier"

    def __init__(self, config: HexClassifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or HexClassifierConfig()
        sizes = (*self.config.hidden_sizes, CLASS_COUNT)
        self.network = MinecraftNetwork(
            MinecraftNetworkConfig(
                input_size=INPUT_SIZE,
                layers=tuple(
                    MinecraftLayerConfig(
                        output_size=size,
                        shift_depth=shift_depth,
                        activation_steps=activation_steps,
                    )
                    for size, shift_depth, activation_steps in zip(
                        sizes,
                        self.config.shift_depths,
                        self.config.activation_steps,
                        strict=True,
                    )
                ),
                initial_weight_std=self.config.initial_weight_std,
                surrogate_temperature=self.config.surrogate_temperature,
            )
        )

    def forward(self, images: Tensor, mode: ForwardMode = "ste") -> Tensor:
        return self.network(encode_display(images), mode=mode)

    @torch.no_grad()
    def project_(self) -> HexClassifier:
        self.network.project_()
        return self

    def physicality(self) -> dict[str, object]:
        result = self.network.physicality()
        result.update(
            {
                "task": "hex16",
                "input_shape": [DISPLAY_SIZE, DISPLAY_SIZE],
                "classes": CLASS_COUNT,
                "single_pass": True,
            }
        )
        return result

    def timing(self) -> dict[str, object]:
        return self.network.timing(batch_size=1)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_type": self.model_type,
                "config": self.config.to_dict(),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> HexClassifier:
        artifact = torch.load(path, map_location=map_location, weights_only=True)
        if artifact.get("model_type") != cls.model_type:
            raise ValueError(f"unsupported model type: {artifact.get('model_type')!r}")
        model = cls(HexClassifierConfig.from_dict(artifact["config"]))
        model.load_state_dict(artifact["state_dict"])
        return model
