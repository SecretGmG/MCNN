"""Single-pass game policies implemented by the streamed Minecraft network."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .minecraft_network import (
    CELL_SIZE,
    ForwardMode,
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
)


BOARD_INPUTS = 2 * 7 * 7
PADDED_INPUTS = 104


def _padded_size(size: int) -> int:
    return ((size + CELL_SIZE - 1) // CELL_SIZE) * CELL_SIZE


@dataclass(frozen=True)
class MinecraftPolicyConfig:
    """Physical architecture for one-pass move selection."""

    game: str
    action_count: int
    hidden_sizes: tuple[int, ...] = (128, 128)
    shift_depths: tuple[int, ...] = (12, 15, 15)
    initial_weight_std: float = 0.8
    surrogate_temperature: float = 2.0

    def __post_init__(self) -> None:
        if not self.game:
            raise ValueError("game must not be empty")
        if self.action_count <= 0:
            raise ValueError("action_count must be positive")
        if len(self.shift_depths) != len(self.hidden_sizes) + 1:
            raise ValueError("shift_depths must contain one value per layer")
        if any(size <= 0 or size % CELL_SIZE for size in self.hidden_sizes):
            raise ValueError("hidden sizes must be positive multiples of eight")

    @property
    def output_size(self) -> int:
        return _padded_size(self.action_count)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> MinecraftPolicyConfig:
        data = dict(values)
        data["hidden_sizes"] = tuple(data["hidden_sizes"])  # type: ignore[arg-type]
        data["shift_depths"] = tuple(data["shift_depths"])  # type: ignore[arg-type]
        return cls(**data)  # type: ignore[arg-type]


class MinecraftPolicyModel(nn.Module):
    """Return every move score in one exact Minecraft-network evaluation."""

    model_type = "minecraft_single_pass_policy"

    def __init__(self, config: MinecraftPolicyConfig) -> None:
        super().__init__()
        self.config = config
        sizes = (*config.hidden_sizes, config.output_size)
        network_config = MinecraftNetworkConfig(
            input_size=PADDED_INPUTS,
            layers=tuple(
                MinecraftLayerConfig(output_size=size, shift_depth=shift)
                for size, shift in zip(sizes, config.shift_depths, strict=True)
            ),
            initial_weight_std=config.initial_weight_std,
            surrogate_temperature=config.surrogate_temperature,
        )
        self.network = MinecraftNetwork(network_config)

    def physical_outputs(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        if inputs.ndim != 4 or inputs.shape[1:] != (2, 7, 7):
            raise ValueError("expected [batch, 2, 7, 7] board inputs")
        flat = inputs.flatten(start_dim=1)
        padded = torch.nn.functional.pad(flat, (0, PADDED_INPUTS - BOARD_INPUTS))
        return self.network(padded, mode=mode)

    def forward(self, inputs: Tensor, mode: ForwardMode = "ste") -> Tensor:
        return self.physical_outputs(inputs, mode=mode)[:, : self.config.action_count]

    @torch.no_grad()
    def project_(self) -> MinecraftPolicyModel:
        self.network.project_()
        return self

    def physicality(self) -> dict[str, object]:
        result = self.network.physicality()
        result.update(
            {
                "game": self.config.game,
                "logical_outputs": self.config.action_count,
                "physical_outputs": self.config.output_size,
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
    ) -> MinecraftPolicyModel:
        artifact = torch.load(path, map_location=map_location, weights_only=True)
        if artifact.get("model_type") != cls.model_type:
            raise ValueError(f"unsupported model type: {artifact.get('model_type')!r}")
        model = cls(MinecraftPolicyConfig.from_dict(artifact["config"]))
        model.load_state_dict(artifact["state_dict"])
        return model


@torch.no_grad()
def select_legal_move(
    model: MinecraftPolicyModel, encoded: Tensor, legal: Tensor
) -> tuple[int, Tensor]:
    """Run one policy pass and mask moves handled mechanically by the game."""
    if encoded.shape != (2, 7, 7):
        raise ValueError("encoded board must have shape [2, 7, 7]")
    if legal.shape != (model.config.action_count,):
        raise ValueError("legal mask does not match the policy output")
    scores = model(encoded[None].to(dtype=torch.float32), mode="exact")[0]
    if not bool(legal.any()):
        raise ValueError("position has no legal moves")
    move = int(scores.masked_fill(~legal, -torch.inf).argmax())
    return move, scores
