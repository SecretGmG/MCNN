# Shared Minecraft export utilities

`mcnn-hardware` is a small Python package used by both binary and ternary.
It owns the canonical high-signal barrel encoding: **27 slots**, oversized
stacks of **up to 99 unstackable bows**, and exact signal strengths **0–1387**.
It has no model or PyTorch dependency.

The original ternary encoder is the behavioral reference. Its placed barrels,
inventory barrel items, names, and library geometry are preserved. Binary now
uses that encoding too; its previous 64-item stack limit and maximum strength
897 were incorrect assumptions.

## API

```python
from mcnn_hardware import barrel_block, barrel_item, item_count_for_signal
from mcnn_hardware.library import save_barrel_library

block_snbt = barrel_block(1387)
item_snbt = barrel_item(1387, slot=0)
assert item_count_for_signal(1387) == 27 * 99
save_barrel_library("high_signal_barrels.schem")
```

The encoder uses exact integer arithmetic to find the smallest item inventory
for each requested strength. Block entities use `Items`; barrel items use the
Java 1.21.5 `minecraft:container` component. Both use the same inventory packing.
The full library contains each strength once, grouped into labelled double chests.

## Use and test

From this directory:

```bash
uv sync
uv run mcnn-barrel-library --output artifacts/high_signal_barrels.schem
uv run pytest -q
```

The same CLI is available after `uv sync` in either model project. Both declare
an editable local dependency on `../shared` using `[tool.uv.sources]`.
Their source test configurations also include `../shared/src` so existing
interpreter-based test commands continue to work.

Tests decode the actual block and item NBT for all 1,388 strengths, check exact
signals and minimal item counts, reject invalid values, and reload a generated
library to verify every calibrated barrel appears exactly once.

`mcnn.high_signal` and `mcnn_binary.signals` retain their existing public imports
as thin compatibility modules. Model-specific signal offsets, arithmetic,
physical layouts, routing, and ROM timing stay in their respective projects.

## Chiseled-bookshelf constant library

The ready-to-paste [`artifacts/bookshelf_signals.schem`](artifacts/bookshelf_signals.schem)
contains **2011 named, placeable items in 38 double chests**. It includes:

- Every strength from 0 through 1024, inclusive.
- Every in-range `2**k + c`, for `k=0..31` and `c=-16..16`.
- Fourteen equally spaced extra samples in each doubling interval above 1024.
  Their absolute spacing doubles with each interval.

The domain is **0 through 2,147,483,647** (positive signed 32-bit outputs plus
zero). Negative strengths and values above this maximum are omitted. This
includes the sixteen valid values just below `2**31`. The selection stays
below the requested 2024-value budget.

Each item is a `minecraft:chiseled_bookshelf` with a plain-text strength label
and `minecraft:block_entity_data={id:"minecraft:chiseled_bookshelf",
last_interacted_slot:strength-1}`. For zero, the stored slot is -1. Place the
item to program the bookshelf, then read it with a comparator. Inserting or
removing books overwrites the programmed slot. The generator's NBT and item
placement data are checked; comparator behavior still needs an in-game test.

Generate it from the repository root:

```bash
uv run --project shared mcnn-bookshelf-library --output shared/artifacts/bookshelf_signals.schem
```

The adjacent [`bookshelf_signals.csv`](artifacts/bookshelf_signals.csv) lists
every strength, stored slot value, chest coordinate, and inventory slot.
[`bookshelf_signals.json`](artifacts/bookshelf_signals.json) records the
selection policy and complete value list. Coordinates are relative to the
paste origin. The double chests occupy x=0..1, y=0..37, z=0, with range signs
at z=-1. Each sign puts its lower and upper strength on separate lines so
large values remain readable.

## Inspecting placed bookshelf constants

Directly exported shelves carry their strength as a red custom name in
`components."minecraft:custom_name"` on the block entity. Ctrl+middle-click
(Creative pick block with data) should retain that component on the picked item,
so its name shows the encoded strength. For a non-nameable block such as a
chiseled bookshelf, adding the legacy `CustomName` field alone is insufficient.
Library items already carry the same name as an item component, which Minecraft
preserves on the block when placed.

Existing unnamed shelves need to be replaced/re-pasted from the updated export,
or have their block-entity components patched. For a shelf of strength 1000
under your feet:

```mcfunction
/data merge block ~ ~-1 ~ {components:{"minecraft:custom_name":{text:"1000",italic:0b,bold:1b,color:"red"}}}
```

The name is a stored label, not computed dynamically. Editing
`last_interacted_slot` afterward requires updating the label as well.

## Thirty-bit high-signal-to-binary converter

[`artifacts/h2b_30bit.schem`](artifacts/h2b_30bit.schem) expands the supplied
h2b circuit into 30 labelled bit cells with named bookshelf constants.
It accepts 0–1,073,741,823 and emits that value on torches for bits 0–29.
The input bookshelf is the paste origin. Paste with air.

[Placement, input commands, and circuit explanation](artifacts/h2b_30bit.md)
include the 15-strength overhead per cell and why the full width is 30 bits.

```bash
uv run --project shared mcnn-h2b --output shared/artifacts/h2b_30bit.schem
```
