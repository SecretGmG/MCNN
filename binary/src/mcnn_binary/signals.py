"""Compatibility names for the canonical shared barrel encoder."""

from mcnn_hardware.high_signal import (
    BARREL_SLOTS,
    STACK_LIMIT,
    barrel_block,
    item_count_for_signal,
    item_stacks,
)
from mcnn_hardware.high_signal import (
    MAX_SIGNAL_STRENGTH as MAX_SIGNAL,
)

__all__ = [
    "BARREL_SLOTS",
    "STACK_LIMIT",
    "MAX_SIGNAL",
    "item_count_for_signal",
    "item_stacks",
    "barrel_block",
]
