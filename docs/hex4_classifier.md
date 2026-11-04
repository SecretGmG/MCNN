# 4x4 Hexadecimal Classifier

This is the first application-sized hardware fixture. A 4x4 binary screen is
classified as `0` through `F` by one dense, physically realizable MCNN layer.
It is deliberately exact rather than trained, making it useful both as a
demonstration and as an end-to-end hardware test.

## Interface

Inputs and outputs use the physical row-major layout:

```text
[0, 1, 2, 3]
[4, 5, 6, 7]
[8, 9, A, B]
[C, D, E, F]
```

Input pixels are signal strength `0` or `1`. Output position `i` is the score
for hexadecimal glyph `i`; the largest output is the prediction. The ROM
exporter performs the permutation between this layout and the hardware's
logical circulation order. The model and glyph definitions never expose the
physical permutation.

For template `t`, the corresponding neuron has weight `+1` where `t` is lit
and `-1` where it is dark. Its bias and 14 post-bias thresholds make the exact
output

```text
clamp(HammingMatches(input, t) - 1, 0, 15).
```

Because inputs are `0/1`, the accumulator is in the same units as this score:
the logical bias is `1 - dark_pixels` and the cumulative post-bias thresholds
are the directly inspectable integers `1` through `14`.

The implementation exhaustively checks all `65,536` binary input screens and
all `1,048,576` resulting class scores before exporting the ROM.

## Timing

The layer has 16 inputs plus the circulating bubble, so accumulation takes 17
weight cycles. It uses the complete 15-level activation and a final clear and
output handoff:

```text
17 weight cycles * 8 RT = 136 RT
15 activation steps * 8 RT = 120 RT
final clear and handoff      =   8 RT
total                        = 264 RT = 26.4 seconds
```

The two signs attached to the top ROM lane identify its purpose and show this
complete runtime.

## Generate

```bash
uv run python -m scripts.build_hex_classifier
```

Outputs are written to `artifacts/hex4_classifier/`:

- `model.pt`: exact network artifact
- `hex4_classifier_rom.schem`: paste-ready four-lane ROM with signs
- `canonical_glyphs.schem`: all 16 exact 4x4 inputs as black concrete on a
  white background with one-block separators
- `hex4_classifier_rom.json`: glyphs, mapping, timing, physicality, event
  stream, and canonical test vectors
