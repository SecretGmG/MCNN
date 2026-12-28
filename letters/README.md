# 12x12_digits

Digits 0–9 and uppercase A–F. The snake CLI defaults to **128 binary hidden neurons** and 16
direct hex scores. The webapp and CLI default to the recommended 128-feature
stroke-and-rejection checkpoint in `models/12x12_digits/`. Its validation scores are
in the model report.

- [Current model catalog](HEX_MODEL.md)
- [Dataset and user-record policy](HEX12_DATASET.md)
- [Shared network-builder contract](../neural/README.md)

## Training and export

Export and inference work directly from a clean checkout. For confidence retraining, [create a local snapshot](HEX_MODEL.md#reproduction) from your saved drawings first.

Run these commands from the repository root.

```sh
uv run --project letters mcnn-letters plan 144 128 16 --output /tmp/hex-layout.json
uv run --project letters mcnn-letters train --layout /tmp/hex-layout.json --output /tmp/hex-run
uv run --project letters mcnn-letters export --checkpoint /tmp/hex-run/network.json --output /tmp/hex.schem
```

The v2 plan supplies training bounds. Snake export reorders the capped weights
for the selected screen and hidden connections. New plans and training runs default to integer weights
in `[-15, 15]`. Pass `--full-weight-range` to `plan` to request the folded
hardware's full asymmetric bounds. Training with `--layout` uses that plan's
range. For fine-tuning without a saved plan, pass `--full-weight-range` directly
to `train`. Full-range training keeps the original asymmetric wiring.
To re-export those checkpoints use the separate
`mcnn_neural.folded.export_folded()` API with the saved plan.

The trainer uses integer weights with a straight-through
gradient, projects the outbound rail into its shared signal budget, and keeps
physical hidden outputs low on a blank input. It writes the plan, best typed
checkpoint, validation metrics, schematic and manifest. A later export checks
the saved plan alongside the checkpoint.

Use `train --output /tmp/hex_candidate` to fine-tune the recommended checkpoint
on the latest collection. Confidence checkpoints retain their stored sampling recipe and layout.
`--learning-rate` overrides their output learning rate. `--validation-every` sets
the interval between checks. Batch, grid and shift controls apply to layout training only. Pass `--warm-start` to
choose another checkpoint. Run heavy jobs through the shared memory limiter,
for example `python3 neural/experiments/reversi/limited.py -- uv run --project
letters mcnn-letters train --output /tmp/hex_candidate`.

Run `export` to regenerate `exports/12x12_digits/12x12_digits.schem`. The
[snake](../binary/SNAKE.md) includes the south-facing screen and 4 Hz
guard by default. The clock switch and all 16 analog outputs are at the
screen end. The first input torch takes 25.5 seconds to reach F at 20 TPS.
An explicit .schem filename wins.
Add `--argmax` for a tower that outputs the recognized digit as one signal
strength. Add `--display` to show it as a hex digit with a confidence bar
next to the input screen. Upgrading from a previous layout requires a full paste.

`uv run --project letters mcnn-letters serve` starts the webapp. The collection
page trains a candidate from the current data without replacing its deployed
checkpoint. The stable deployment name is `12x12_digits`; the frozen previous model is
selectable for comparison. The frozen scan data and teachers
are in `data/hex12/` and `teachers/`.

## Pasting and swapping weights

Paste the full machine into clear space with updates disabled, and then a second time in the same place. WorldEdit can lose some comparators in the first paste. Keep its block entities and save the paste position. **Look north** at the south-facing screen. Place an inert solid block to draw and remove it to erase. The 12×12 screen starts at (−32, 13, −12) relative to your paste position. Columns run toward +X and rows descend. The switch is at (−13, −25, −6). Read 0 through F from bottom to top.

The clock-end reference is a crop. Its minimum was (−36, −26, −36). The complete machine now extends to (−32, −27, −159), preserving exactly the same paste point. The smaller weights file has a different minimum and the same anchor. Use ordinary `//paste` for a full machine, without rotating the rails or using `-o`.

To keep the previous east-facing geometry and first-tower origin, pass `--facing east` for both files. North and west are also available. Older builds with a different handoff or input layout need a full replacement.

```sh
uv run --project letters mcnn-letters export
uv run --project letters mcnn-letters export --weights-only
uv run --project letters mcnn-letters export --display
```

To change weights, stop the clock and wait for the pipeline to drain. Use
`//paste -a` at the original position with a patch matching the architecture,
handoff, input option and screen orientation. The file includes weights,
biases and activation thresholds. Compare the manifest `layout_id` values. They must match. The `network_sha256` changes when the model changes.
The default files are `12x12_digits.schem` and
`12x12_digits_weights_only.schem`. The patch also fits the builds with a tower or
a display, although their `layout_id` differs.
Explicit `--input-guard` exports a guard-only `_guarded.schem` variant;
`--bare` exports `_bare.schem`. Their weight patches end in
`_weights_only_for_standard_inputs.schem`. These optional debugging variants
are generated on request rather than kept as deployment artifacts.
If the server suppresses block updates during paste, refresh the shelf-reading
comparators before running the classifier.

Use **Open schematic folder** on the webapp's model panel to locate the full
and weights-only files for the selected model.
