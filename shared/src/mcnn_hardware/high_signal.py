"""Canonical high-signal barrels used by both MCNN hardware families."""

from __future__ import annotations

BARREL_SLOTS = 27
STACK_LIMIT = 99
MAX_SIGNAL_STRENGTH = 1 + 14 * STACK_LIMIT


def item_count_for_signal(signal: int) -> int:
    """Return the smallest item count producing the requested strength exactly."""
    if type(signal) is not int or not 0 <= signal <= MAX_SIGNAL_STRENGTH:
        raise ValueError(f"signal must be an integer in [0, {MAX_SIGNAL_STRENGTH}]")
    # ceil(27 * (signal - 1) / 14), without floating point or exhaustive search.
    return 0 if signal == 0 else max(1, (BARREL_SLOTS * (signal - 1) + 13) // 14)


def item_stacks(signal: int) -> tuple[int, ...]:
    full, remainder = divmod(item_count_for_signal(signal), STACK_LIMIT)
    return (STACK_LIMIT,) * full + ((remainder,) if remainder else ())


def _text_component(signal: int) -> str:
    return f'{{text:"{signal}",italic:0b,bold:1b,color:"red"}}'


def barrel_block(signal: int) -> str:
    """Placed barrel calibrated with oversized stacks of unstackable bows."""
    items = ",".join(
        f'{{Slot:{slot}b,id:"minecraft:bow",count:{count}}}'
        for slot, count in enumerate(item_stacks(signal))
    )
    return f"minecraft:barrel{{CustomName:{_text_component(signal)},Items:[{items}]}}"


def barrel_item(signal: int, slot: int) -> str:
    """Calibrated barrel item for a chest slot, using Java 1.21.5 components."""
    if type(slot) is not int or not 0 <= slot < BARREL_SLOTS:
        raise ValueError(
            f"container slot must be an integer in [0, {BARREL_SLOTS - 1}]"
        )
    contents = ",".join(
        f'{{slot:{index},item:{{id:"minecraft:bow",count:{count}}}}}'
        for index, count in enumerate(item_stacks(signal))
    )
    return (
        f'{{Slot:{slot}b,id:"minecraft:barrel",count:1,components:{{'
        f'"minecraft:custom_name":{_text_component(signal)},'
        f'"minecraft:container":[{contents}]}}}}'
    )
