from __future__ import annotations

import math

BARREL_SLOTS = 27
GLITCHED_STACK_LIMIT = 99
MAX_SIGNAL_STRENGTH = 1 + 14 * GLITCHED_STACK_LIMIT


def item_count_for_signal(signal: int) -> int:
    """Return the smallest total item count producing ``signal``."""
    if signal < 0 or signal > MAX_SIGNAL_STRENGTH:
        raise ValueError(
            f"signal {signal} is outside [0, {MAX_SIGNAL_STRENGTH}]"
        )
    if signal == 0:
        return 0

    total = max(1, math.ceil(BARREL_SLOTS * (signal - 1) / 14))
    actual = math.floor(1 + 14 * total / BARREL_SLOTS)
    if actual != signal:
        raise ValueError(f"signal {signal} cannot be represented exactly")
    return total


def glitched_item_stacks(signal: int) -> list[tuple[int, int]]:
    """Return ``(slot, count)`` entries for a calibrated barrel."""
    remaining = item_count_for_signal(signal)
    stacks: list[tuple[int, int]] = []
    slot = 0

    while remaining:
        count = min(GLITCHED_STACK_LIMIT, remaining)
        stacks.append((slot, count))
        remaining -= count
        slot += 1

    return stacks


def _contents_snbt(signal: int) -> str:
    return ",".join(
        f'{{Slot:{slot}b,id:"minecraft:bow",count:{count}}}'
        for slot, count in glitched_item_stacks(signal)
    )


def _container_component_snbt(signal: int) -> str:
    return ",".join(
        f'{{slot:{slot},item:{{id:"minecraft:bow",count:{count}}}}}'
        for slot, count in glitched_item_stacks(signal)
    )


def _text_component_snbt(
    text: str,
    *,
    bold: bool = False,
    color: str | None = None,
) -> str:
    properties = [f'text:"{text}"', "italic:0b"]
    if bold:
        properties.append("bold:1b")
    if color is not None:
        properties.append(f'color:"{color}"')
    return "{" + ",".join(properties) + "}"


def barrel_block(signal: int) -> str:
    """Return a placed barrel calibrated to an exact comparator strength."""
    name = str(signal)
    return (
        "minecraft:barrel{"
        f"CustomName:{_text_component_snbt(name, bold=True, color='red')},"
        f"Items:[{_contents_snbt(signal)}]"
        "}"
    )


def barrel_item(signal: int, slot: int) -> str:
    """Return a calibrated barrel item suitable for a container inventory."""
    if slot < 0 or slot >= BARREL_SLOTS:
        raise ValueError(f"container slot {slot} is outside [0, {BARREL_SLOTS - 1}]")

    name = str(signal)
    return (
        f'{{Slot:{slot}b,id:"minecraft:barrel",count:1,components:{{'
        '"minecraft:custom_name":'
        f"{_text_component_snbt(name, bold=True, color='red')},"
        f'"minecraft:container":[{_container_component_snbt(signal)}]}}}}'
    )

