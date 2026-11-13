"""Selectable constant blocks; the surrounding binary circuit is unchanged."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from mcnn_hardware.bookshelf import MAX_BOOKSHELF_SIGNAL, bookshelf_block
from mcnn_hardware.high_signal import MAX_SIGNAL_STRENGTH, barrel_block

ConstantSource = Literal["barrel", "bookshelf"]


@dataclass(frozen=True)
class ConstantEncoding:
    max_signal: int
    block: Callable[[int], str]


def constant_encoding(source: ConstantSource) -> ConstantEncoding:
    if source == "barrel":
        return ConstantEncoding(MAX_SIGNAL_STRENGTH, barrel_block)
    if source == "bookshelf":
        return ConstantEncoding(MAX_BOOKSHELF_SIGNAL, bookshelf_block)
    raise ValueError("constant_source must be barrel or bookshelf")
