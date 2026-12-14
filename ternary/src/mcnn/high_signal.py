"""Compatibility names for the canonical shared barrel encoder."""

from mcnn_hardware.high_signal import (
    BARREL_SLOTS,
    MAX_SIGNAL_STRENGTH,
    barrel_block,
    barrel_item,
    item_count_for_signal,
    item_stacks,
)
from mcnn_hardware.high_signal import STACK_LIMIT as GLITCHED_STACK_LIMIT


def glitched_item_stacks(signal: int) -> list[tuple[int, int]]:
    """Preserve the existing (slot, count) API for ternary export callers."""
    return list(enumerate(item_stacks(signal)))


__all__ = [
    "BARREL_SLOTS",
    "GLITCHED_STACK_LIMIT",
    "MAX_SIGNAL_STRENGTH",
    "barrel_block",
    "barrel_item",
    "glitched_item_stacks",
    "item_count_for_signal",
]
