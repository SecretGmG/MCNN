"""Compatibility imports for v2 folded layers."""

from .hardware import GRAY as GRAY
from .hardware import GREEN as GREEN
from .hardware import LIGHT_BLUE as BLUE
from .hardware import Position as Position
from .v2.folded import (
    MAX as MAX,
    FoldedLayer as FoldedLayer,
    build_folded_layer as build_folded_layer,
    input_launch_phases as input_launch_phases,
)
