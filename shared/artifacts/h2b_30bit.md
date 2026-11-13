# Thirty-bit high-signal-to-binary converter

`h2b_30bit.schem` expands the supplied `h2b.schem` using the same comparator,
torch, target and insulation-block layout. The two constant barrels per bit
are replaced with named, programmable chiseled bookshelves. There are 30 bit
cells plus the original input-preparation cell.

## Input and outputs

Paste **with air**. The paste origin `(0,0,0)` is the input bookshelf. The
fixed maximum bookshelf is `(1,0,2)`; do not change it. The adjacent reserved
position `(2,0,1)` must remain air so the preparation comparator reads zero.
The complete bounding box is `(-120,-1,-2)` through `(2,1,2)`.

The input is **0 through 1,073,741,823**, inclusive. Set the input bookshelf's
`last_interacted_slot` to `value - 1`. It starts at zero. Standing directly on
that input shelf, for input 13:

```mcfunction
/data merge block ~ ~-1 ~ {last_interacted_slot:12,components:{"minecraft:custom_name":{text:"13",italic:0b,bold:1b,color:"red"}}}
```

Each labelled torch is one ordinary binary bit: **lit = 1**, **unlit = 0**.
Bit b is at `(4*b-119,0,0)`: bit 29 is at `(-3,0,0)` near the input,
and bit 0 is at `(-119,0,0)` at the far end. Values propagate from the most
significant end toward the least significant end; let the comparator chain
settle before reading it. Updating the numeric NBT alone does not update the
stored inspection name; the command above updates both.

Quick checks:

| Input | Lit output torches |
|---|---|
| 0 | None |
| 1 | Bit 0 |
| 13 | Bits 3, 2, 0 |
| 536,870,912 | Bit 29 |
| 1,073,741,823 | All bits 0–29 |

## How the source circuit works

The original four stages output bits **4–7**. Their gate constants are
`2^b + 15` (31, 47, 79, 143), and their decision thresholds are
`2^b + 15*(b-3)` (31, 62, 109, 188). It leaves the lower four bits as an
analog complemented remainder rather than extracting them.

In the full converter, the input-preparation cell computes
`R = (2^30 - 1 + 30*15) - input`. Processing bits from 29 down to 0:

1. Compare R against `2^b + 15*(b+1)`.
2. If it passes, subtract `2^b + 15`; otherwise subtract 15.
3. The torch inverts the decision, giving the corresponding bit of the
   original input rather than its complement.

The fixed maximum source is **1,073,742,273**, including the 450-strength
overhead. After the final cell the main-bus remainder is zero. All constants
fit positive signed i32. A full 31-bit domain would require its maximum plus
465, which exceeds that range, so 30 is the maximum complete width here.

The original final cell is preserved. Its unused east-facing comparator has
an intentionally empty rear input; keep the marked air position clear.
The template's saved comparator outputs/powered states are reset rather than
copied as stale simulation data. Signs label each bit and both input sources.

## Generate and verify

From the repository root:

```bash
uv run --project shared mcnn-h2b --bits 30 --value 0 --output shared/artifacts/h2b_30bit.schem
```

`h2b_30bit.csv` lists expected binary outputs for power-of-two boundaries,
extremes and deterministic random inputs. `h2b_30bit.json` contains all
constant values, output coordinates and example internal traces.

The original file is retained as a packaged template at
`src/mcnn_hardware/templates/h2b.schem`; its SHA-256 is in the manifest.
Tests compare the original geometry, decode every value for widths 1–8,
validate thousands of 30-bit values and reload every bookshelf in the saved
schematic. These are structural and arithmetic checks, not a redstone timing
simulation; in-game validation is still needed.
