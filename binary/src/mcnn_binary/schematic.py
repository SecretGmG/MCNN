"""Compatibility imports for the v1 schematic exporter."""

from .v1.schematic import (
    CONNECT as CONNECT,
    INPUT as INPUT,
    INVERT as INVERT,
    OUTPUT as OUTPUT,
    ROUTE as ROUTE,
    SLAB as SLAB,
    TORCH as TORCH,
    WEIGHT as WEIGHT,
    WIRE as WIRE,
    CircuitBuilder as CircuitBuilder,
    Position as Position,
    build_schematic as build_schematic,
    comparator as comparator,
    export_network as export_network,
    repeater as repeater,
    save_schematic as save_schematic,
    wall_torch as wall_torch,
)
