"""Exact calibration for the binary circuit's 27-slot, 64-item barrels."""

from __future__ import annotations

BARREL_SLOTS = 27
STACK_LIMIT = 64
MAX_SIGNAL = 1 + 14 * STACK_LIMIT


def item_count_for_signal(signal: int) -> int:
    if type(signal) is not int or not 0 <= signal <= MAX_SIGNAL:
        raise ValueError(f"barrel signal must be an integer in [0, {MAX_SIGNAL}]")
    # ceil(27 * (signal - 1) / 14), without floating point or search.
    return 0 if signal == 0 else max(1, (BARREL_SLOTS * (signal - 1) + 13) // 14)


def item_stacks(signal: int) -> tuple[int, ...]:
    total = item_count_for_signal(signal)
    full, remainder = divmod(total, STACK_LIMIT)
    return (STACK_LIMIT,) * full + ((remainder,) if remainder else ())


def barrel_block(signal: int) -> str:
    items = ",".join(
        f'{{Slot:{slot}b,id:"minecraft:water_bucket",count:{count}}}'
        for slot, count in enumerate(item_stacks(signal))
    )
    return (
        f'minecraft:barrel{{CustomName:{{text:"{signal}",italic:0b}},Items:[{items}]}}'
    )
