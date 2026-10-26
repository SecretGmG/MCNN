# 16x16 Hexadecimal Classifier

The classifier maps one binary `16x16` display directly to 16 class scores in
one exact physical pass:

```text
256 pixels
  -> 128 outputs, 32 diagonals, activation range 0..3
  ->  32 outputs, 24 diagonals, activation range 0..3
  ->  16 outputs, 32 diagonals, activation range 0..7
```

The first two layers are sparse physical strip convolutions that compress the
display before the final fully connected 32-input layer. The four temporal
slots carry four horizontal four-row image bands. This keeps complete
horizontal strokes in each early stream; the dense layer mixes all bands.

The exact timing is:

| Layer | Accumulation | Activation | Handoff | Total |
| --- | ---: | ---: | ---: | ---: |
| `256 -> 128` | 256 RT | 24 RT | 8 RT | 288 RT |
| `128 -> 32` | 192 RT | 24 RT | 8 RT | 224 RT |
| `32 -> 16` | 256 RT | 56 RT | 0 RT | 312 RT |
| **Total** | | | | **824 RT / 82.4 s** |

Training uses block-font and occasional seven-segment glyphs with scale,
translation, shear, stroke, dropout, and isolated-pixel variation. The retained
exact checkpoint reaches 85.77% on 4,800 independently generated augmented
examples and classifies all 16 clean canonical glyphs correctly. Its 4,408
active ternary connections have a maximum signal of 48, well below the physical
accumulator limit of 693.

```bash
uv run python -m scripts.hex.train
uv run python -m scripts.play
```

The checkpoint and complete metrics are under `artifacts/hex16/`. Select
`Hex 0-F` in the local app to draw directly on the display, load canonical
presets, and inspect all 16 raw output scores.
