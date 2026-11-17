# 12×12 hexadecimal recognizer

Digits 0–9 and uppercase A–F. The folded v2 CLI defaults to **128 binary hidden neurons** and 16
direct hex scores. The webapp and CLI default to the recommended 128-feature
checkpoint. Its current validation scores are 94.35% on scans and 63/71 on
held-out drawings.

- [Current model catalog](HEX_MODEL.md)
- [Dataset and user-record policy](HEX12_DATASET.md)
- [Shared network-builder contract](../neural/README.md)

## Folded v2 workflow

Run these commands from the repository root.

```sh
uv run --project letters mcnn-letters plan 144 128 16 --output /tmp/hex-layout.json
uv run --project letters mcnn-letters train --layout /tmp/hex-layout.json --output /tmp/hex-run
uv run --project letters mcnn-letters export --checkpoint /tmp/hex-run/network.json --output /tmp/hex.schem
```

A plan fixes the physical input order, handoff permutations and per-connection
limits before training. New plans and training runs default to integer weights
in `[-15, 15]`. Pass `--full-weight-range` to `plan` to request the folded
hardware's full asymmetric bounds. Training with `--layout` uses that plan's
range. For fine-tuning without a saved plan, pass `--full-weight-range` directly
to `train`. Existing full-range exports use the saved layout beside the
checkpoint.

The trainer uses integer weights with a straight-through
gradient, projects the outbound rail into its shared signal budget, and keeps
physical hidden outputs low on a blank input. It writes the plan, best typed
checkpoint, validation metrics, schematic and manifest. A later export checks
the saved plan alongside the checkpoint.

Use `train --grid-fraction 0.125` to fine-tune the recommended checkpoint
on the latest collection, or choose a checkpoint with `--warm-start`.
Run `export --with-input-screen` to regenerate the current screen schematic. Its 16 final comparators provide
direct 0–15 scores. See the [model catalog](HEX_MODEL.md) for wiring and reset.

`uv run --project letters mcnn-letters serve` starts the webapp. The collection
page trains a candidate from the current data without replacing its deployed
checkpoint. Existing packed checkpoints remain available for software
comparison. The frozen data and teachers are in `data/hex12/` and `teachers/`.

## Pasting and swapping weights

Folded binary schematics paste relative to your feet when you stand directly
under the first subtraction-chain source bookshelf in the first layer. The
bookshelf sits two blocks above the paste point, at head clearance, matching
`offset(1).schem`. The anchor is `(-1, -2, 0)` in circuit coordinates. Each
manifest lists its `paste_origin` and `paste_offset`.

```sh
uv run --project letters mcnn-letters export --model binary128_grid_r5 --with-input-screen --weights-only
```

On an existing circuit of the same layout, stand under that source bookshelf and use
`//paste -a` with the weights-only file. It contains the bookshelf values
for weights, biases, and activation thresholds. Match the original export's
screen option because the screen changes the first layer's input permutation.
Full screen exports end in `_screen.schem`. Patches end in
`_weights_only_for_screen_inputs.schem` or
`_weights_only_for_standard_inputs.schem`. The standard order is shared by
lever and guard-only builds.
If the server suppresses block updates during paste, refresh the shelf-reading
comparators before running the classifier.

Use **Open schematic folder** on the webapp's model panel to locate the full
and weights-only files for the selected model.
