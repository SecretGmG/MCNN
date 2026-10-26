"""Minecraft-constrained neural network package."""

from .export import MAX_SIGNAL_STRENGTH, build_schematic, compute_signal_strengths, save_schematic
from .model import DiscreteLayerState, MCNNModel, model_from_artifact_state
from .go_model import MinecraftGoConfig, MinecraftGoModel
from .hex_model import HexClassifier, HexClassifierConfig, encode_display
from .minecraft_network import (
    ACTIVATION_STEPS,
    CELL_SIZE,
    REDSTONE_TICK_SECONDS,
    SHIFTER_CELL_REDSTONE_TICKS,
    SHIFTER_FIRST_SLOT_REDSTONE_TICKS,
    STREAM_INTERVAL_REDSTONE_TICKS,
    MinecraftLayerConfig,
    MinecraftNetwork,
    MinecraftNetworkConfig,
    cyclic_cell_mask,
    cyclic_diagonal_mask,
    cyclic_diagonal_order,
)
from .policy_model import (
    MinecraftPolicyConfig,
    MinecraftPolicyModel,
    select_legal_move,
)
from .go_inference import load_successor_model, select_successor_move
from .go_rules import GoPosition
from .pipeline import (
    PipelineConfig,
    accuracy,
    cap_bias_signals,
    evaluate_model,
    evolutionary_refine,
    loss_value,
    physicality_metrics,
    quantize_model,
    remove_hidden_unit,
    selection_score,
    train_classic,
    validate_export_signals,
)

__all__ = [
    "DiscreteLayerState",
    "GoPosition",
    "MCNNModel",
    "MinecraftGoConfig",
    "MinecraftGoModel",
    "HexClassifier",
    "HexClassifierConfig",
    "MinecraftLayerConfig",
    "MinecraftNetwork",
    "MinecraftNetworkConfig",
    "MinecraftPolicyConfig",
    "MinecraftPolicyModel",
    "PipelineConfig",
    "MAX_SIGNAL_STRENGTH",
    "ACTIVATION_STEPS",
    "CELL_SIZE",
    "REDSTONE_TICK_SECONDS",
    "SHIFTER_CELL_REDSTONE_TICKS",
    "SHIFTER_FIRST_SLOT_REDSTONE_TICKS",
    "STREAM_INTERVAL_REDSTONE_TICKS",
    "accuracy",
    "build_schematic",
    "cap_bias_signals",
    "compute_signal_strengths",
    "cyclic_cell_mask",
    "cyclic_diagonal_mask",
    "cyclic_diagonal_order",
    "evaluate_model",
    "encode_display",
    "evolutionary_refine",
    "loss_value",
    "load_successor_model",
    "physicality_metrics",
    "model_from_artifact_state",
    "quantize_model",
    "remove_hidden_unit",
    "selection_score",
    "select_successor_move",
    "select_legal_move",
    "save_schematic",
    "train_classic",
    "validate_export_signals",
]
