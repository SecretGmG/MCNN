# 12×12 hexadecimal recognizer

[Fast schematic](exports/12x12_digits/12x12_digits.schem) · [Slow schematic](exports/12x12_digits/12x12_digits_slow.schem) · [Placement and patches](README.md#pasting-and-swapping-weights) · [Checkpoint](models/12x12_digits/network.json) · [Test counts](models/12x12_digits/test_results.json) · [Training record](models/12x12_digits/training_source.json)

The recommended model recognizes 0–9 and uppercase A–F on a binary grid. Its 144 inputs drive 128 binary hidden neurons and 16 analog outputs. There are **20,480 logical weights** in −15…15. Each build contains 21,216 programmed shelves including the arithmetic constants and activation gaps. Some shelf states require a schematic editor.

## What changed

The hidden layer is identical to the [previous checkpoint](experiments/hex12_margin/parent/network.json). The new head was trained with integer forward passes on scans, pen trajectories, grid drawings and negatives. A smooth L1 penalty limits how much the new logits can drift. The first threshold stays at −84. The next 14 gaps are three steps of 11, eight of 9 and three of 11. This gives more resolution where competing classes often tie and leaves the circuit size and latency unchanged.

All 16 outputs are signal strengths from 0 to 15. A blank grid produces all zeros. The app rejects any all-zero result and otherwise uses the first strongest class in hexadecimal order. It marks every tied leader. A strict win requires a unique correct maximum.

## Frozen tests

The same integer evaluator scored both checkpoints. The counts include valid inputs that were rejected. The last two rows record false accepts, where lower is better.

| Set | Previous | Current |
| --- | ---: | ---: |
| Scans | 9,059 / 10,368 (87.37%) | 9,061 / 10,368 (87.39%) |
| Scans, strict wins | 8,894 | 8,941 |
| Pen strokes | 13,910 / 16,417 (84.73%) | 14,055 / 16,417 (85.61%) |
| Pen strokes, strict wins | 13,382 | 13,688 |
| Synthetic grid styles | 271 / 284 (95.42%) | 268 / 284 (94.37%) |
| Personal check | 15 / 18 | 15 / 18 |
| Synthetic noise accepted | 78 / 1,024 | 69 / 1,024 |
| Other letters accepted | 444 / 1,440 | 436 / 1,440 |

The main gain is stroke recognition. Scan performance is nearly unchanged. Three fewer synthetic grid drawings were correct. Acceptance of other letters remains high at 30.28%. These are the project's existing test sets. The previous scan count was recomputed from the actual parent, correcting an older one-example discrepancy.

On [validation data](models/12x12_digits/metrics.json) the model reached 5,295/5,897 scans, 6,023/6,988 stroke rasters, 78/81 collected drawings and 68/71 frozen drawings. The previously reported 8 remains a unique win. That example was used in training and checked as a regression case. It contributes no independent test evidence.

## Reproduction

Run from the repository root. The first step uses the saved local drawing collection. An exact rerun depends on the collection version and data hashes in the training record. The second step evaluates the parent and candidate. Evaluation and schematic verification work without a local collection. They cover 29,533 public test inputs plus 18 personal examples when the original private snapshot is present. The last step reads all four shipped Sponge files and checks the integer comparator chains and patch coordinates.

```sh
uv run --project letters python letters/experiments/hex12_margin/refine.py /tmp/hex-refinement
uv run --project letters python letters/experiments/hex12_margin/evaluate.py /tmp/hex-refinement/network.json /tmp/hex-results.json
uv run --project letters python letters/experiments/hex12_margin/verify.py
```

The original drawing collection and `artifacts/hex12_strokes/frozen.pt` are local. To train with a different collection, first save training and validation drawings in Pixel Letters. Run `uv run --project letters python letters/experiments/stroke_confidence/baseline.py` once to create your local snapshot.

The refinement used seed 406, 4,200 steps and validation checks every 100 steps. Step 2,600 was selected, then the spacing was chosen on validation data. The retained recipe was chosen from several validation trials. The test sets were used for exact-raster exclusion and final reporting. Test predictions did not enter model selection. See the [data notes](HEX12_DATASET.md), [earlier grid correction](artifacts/hex12_strokes/grid_targeted/REPORT.md) and [stroke experiment](artifacts/hex12_strokes/REPORT.md).

The app's **Train a candidate** action runs a shorter fine-tune using the saved confidence recipe. It writes a separate candidate and reports the validation gate. The published model stays in place.

## Hardware

The south-facing screen, lever and readout share one end. The guard samples every 5 game ticks. At 20 TPS the first scheduled input torch to output F takes 25.3 s for Fast and 37.6 s for Slow, excluding screen travel and the wait for a sample. These are the existing timing plans. The new exports were checked for settled signals in vanilla Minecraft Java 1.21.8 with F, 1 and blank. See the [hardware test notes](../binary/SNAKE.md#checks-and-scope).
