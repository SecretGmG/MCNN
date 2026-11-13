# 12×12 hexadecimal recognizer

Digits 0–9 and uppercase A–F. The current default uses **64 strictly binary hidden neurons (0/1)** and 16 final class scores in **0..15**. It scores **91.05% on the teacher-agreed test** (87.86% full test). Its 26-second runtime is a conditional planning estimate, not a measured circuit runtime. Both layers export as one connected schematic, with no intermediate encoder.

- [Current model catalog](HEX_MODEL.md)
- [Dataset and user-record policy](HEX12_DATASET.md)
- [Shared network-builder contract](../neural/README.md)

## Commands

```sh
uv run --project letters mcnn-letters serve
uv run --project letters mcnn-letters export --model binary64
uv run --project letters mcnn-letters train --model binary64
```

The app runs at http://127.0.0.1:8766/; `/collect` records drawings/reviews and `/teacher` shows the frozen teacher audit. Rebuild uses the same current training workflow. `--publish` publishes only a validation improvement with at least 90% scanned validation, keeping one previous model snapshot. It does not recompute personal/test scores or reuse old scores for new weights.

`configs/train.json` is the single fine-tuning recipe. Model architecture JSON and exact trainable shadows are in `models/<name>/`. The fixed successful training pool and frozen evaluation data are in `data/hex12/`; teachers are in `teachers/`. Historical searches and raw download caches are intentionally not retained. These files support further training; they do not reproduce every retired search from scratch.

## Complete model export

`exports/<name>/network.json` is the canonical typed model. `export.json` lists schematic parts and required interfaces. Export contains **both affine layers and both activation tails**, not a special last-layer-only export. The current `binary64` model uses one binary threshold per hidden neuron; the exporter routes these binary outputs directly into the second layer in the same schematic. No intermediate conversion or external hidden-layer wiring is needed. The final 0..15 survival-count readout remains user supplied, as agreed.

The optional `reference64` model retains the old high-precision scores for software comparison and training. Its 4095-threshold final activation exceeds the current hardware tail exporter; export rejects it explicitly. The older two-bit-hidden models remain clearly labeled software references. They require an external bit encoder and are not the recommended hardware model.

Source code is divided into the quantization-aware training backend (`packed/`), data/teacher/collection utilities, current workflow and webapp. Hardware composition lives in the shared `mcnn_neural.builder`, not a second letter-specific architecture API.

To fine-tune general monotonic activations, add `--monotonic` to the training command. This learns separate ordered thresholds for every hidden feature and final class score. Enabling it from a uniform checkpoint initializes zero offsets and preserves all integer predictions before training; output ranges and comparator counts stay fixed. Omit `--publish` for a comparison that keeps the deployed model unchanged.
