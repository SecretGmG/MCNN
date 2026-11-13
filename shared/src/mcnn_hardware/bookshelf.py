"""Programmable chiseled-bookshelf constants with positive signed-int outputs."""

from __future__ import annotations

MAX_BOOKSHELF_SIGNAL = (1 << 31) - 1


def _slot_for_signal(signal: int) -> int:
    if type(signal) is not int or not 0 <= signal <= MAX_BOOKSHELF_SIGNAL:
        raise ValueError(f"signal must be an integer in [0, {MAX_BOOKSHELF_SIGNAL}]")
    return signal - 1


def bookshelf_block(signal: int) -> str:
    return (
        "minecraft:chiseled_bookshelf[facing=north]{"
        f"last_interacted_slot:{_slot_for_signal(signal)},"
        # Generic block-entity components survive Ctrl+pick. Chiseled shelves
        # do not implement the legacy nameable-container CustomName field.
        'components:{"minecraft:custom_name":'
        f'{{text:"{signal}",italic:0b,bold:1b,color:"red"}}'
        "}}"
    )


def bookshelf_item(signal: int, slot: int) -> str:
    """A placeable item retaining its programmed value through block_entity_data."""
    if type(slot) is not int or not 0 <= slot < 27:
        raise ValueError("chest slot must be an integer in [0, 26]")
    interacted = _slot_for_signal(signal)
    return (
        f'{{Slot:{slot}b,id:"minecraft:chiseled_bookshelf",count:1,components:{{'
        f'"minecraft:custom_name":{{text:"{signal}",italic:0b,bold:1b,color:"red"}},'
        '"minecraft:block_entity_data":{id:"minecraft:chiseled_bookshelf",'
        f"last_interacted_slot:{interacted}"
        "}}}"
    )
