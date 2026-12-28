# 12×12 hexadecimal recognizer

[Schematic](exports/12x12_digits/12x12_digits.schem) · [With display](exports/12x12_digits/12x12_digits_display.schem) · [Placement and patches](README.md#pasting-and-swapping-weights) · [Checkpoint](models/12x12_digits/network.json) · [Test counts](models/12x12_digits/test_results.json) · [Training record](models/12x12_digits/training_source.json)

The recommended model recognizes 0–9 and uppercase A–F on a binary grid. Its 144 inputs drive 128 binary hidden neurons and 16 analog outputs. There are **20,480 logical weights** in −15…15. Each build contains 21,216 programmed shelves including the arithmetic constants and activation gaps. Some shelf states require a schematic editor.

## What changed

The [previous checkpoint](experiments/hex12_hand/parent/network.json) read only three quarters of clean drawings on the grid, mostly missing small, cornered and blocky ones. Both layers were retrained with 863 extra [grid drawings](data/hex12/hand_drawings/README.md): 480 in every size and position and 383 pen drawings in the style of the saved training drawings. A larger convolutional teacher guides the training and drops scans it finds unreadable. Four boxy zeros of the collection now count as [D](data/hex12/relabeled.json). The thresholds, the circuit size and the latency are unchanged.

All 16 outputs are signal strengths from 0 to 15. A blank grid produces all zeros. The app rejects any all-zero result and otherwise uses the first strongest class in hexadecimal order. It marks every tied leader. A strict win requires a unique correct maximum.

## Frozen tests

The same integer evaluator scored both checkpoints. The counts include valid inputs that were rejected. The last two rows record false accepts, where lower is better.

| Set | Previous | Current |
| --- | ---: | ---: |
| Hand drawings | 99 / 128 (77.34%) | 117 / 128 (91.41%) |
| Scans | 9,061 / 10,368 (87.39%) | 8,850 / 10,368 (85.36%) |
| Scans, strict wins | 8,941 | 8,724 |
| Pen strokes | 14,055 / 16,417 (85.61%) | 14,224 / 16,417 (86.64%) |
| Pen strokes, strict wins | 13,688 | 13,922 |
| Synthetic grid styles | 268 / 284 (94.37%) | 269 / 284 (94.72%) |
| Personal check | 15 / 18 | 14 / 18 |
| Synthetic noise accepted | 69 / 1,024 | 165 / 1,024 |
| Other letters accepted | 436 / 1,440 | 364 / 1,440 |

Clean drawings on the grid gain the most. The price is two points on scans and more accepted scribbles. One personal drawing fewer is right, which is within chance. An earlier variant without the styled drawings was scored on these sets too and read 12 of the 18.

On [validation data](models/12x12_digits/metrics.json) the model reached 5,214/5,897 scans, 6,007/6,988 stroke rasters, 77/81 collected drawings and 70/71 frozen drawings. The previously reported 8 is still read correctly. That example was used in training and checked as a regression case. It contributes no independent test evidence.

## Reproduction

Run from the repository root. The first step uses the saved local drawing collection. An exact rerun depends on the collection version and data hashes in the training record. The second step evaluates the parent and candidate. Evaluation and schematic verification work without a local collection. They cover 29,661 public test inputs plus 18 personal examples when the original private snapshot is present. The last step reads the shipped Sponge files and checks the integer comparator chains and patch coordinates.

```sh
uv run --project letters python letters/experiments/hex12_hand/refine.py /tmp/hex-refinement --lr 0.04 --distill 0.7 --tau 3 --seed 409 --steps 40000
uv run --project letters python letters/experiments/hex12_margin/evaluate.py /tmp/hex-refinement/network.json /tmp/hex-results.json
uv run --project letters python letters/experiments/hex12_margin/verify.py
```

The original drawing collection and `artifacts/hex12_strokes/frozen.pt` are local. To train with a different collection, first save training and validation drawings in Pixel Letters. Run `uv run --project letters python letters/experiments/stroke_confidence/baseline.py` once to create your local snapshot.

The refinement used seed 409, 40,000 steps and validation checks every 200 steps. Step 27,000 was selected. The recipe was chosen from several validation trials. The hand drawings and the pen strokes in the author's style were made by a language model. The test sets were used for exact-raster exclusion and final reporting. See the [data notes](HEX12_DATASET.md), [earlier grid correction](artifacts/hex12_strokes/grid_targeted/REPORT.md) and [stroke experiment](artifacts/hex12_strokes/REPORT.md).

The app's **Train a candidate** action runs a shorter fine-tune using the saved confidence recipe. It writes a separate candidate and reports the validation gate. The published model stays in place.

## Hardware

The south-facing screen, lever and readout share one end. The guard samples every 5 game ticks. At 20 TPS the first scheduled input torch to output F takes 25.5 s, excluding screen travel and the wait for a sample. The display shows the digit 2.1 s later. The export was checked for settled signals in vanilla Minecraft Java 1.21.8 with F, 1 and blank. See the [hardware test notes](../binary/SNAKE.md#checks-and-scope).
