# Grid-native confusion refinement — 2026-11-26

The deployed `12x12_digits` now includes a conservative correction for the
reported **8 versus B** mistake. This is a modest targeted improvement; it does
not establish that the general B/8 problem is solved.

## Added data

`letters/data/hex12/grid_supplement.pt` contains **26,068 synthetic training
rasters**, 287 validation examples and 284 test examples. Explicit polylines
teach straight-spined B versus pinched 8, curved 0 versus straight-spined D,
open 3 versus closed loops, and distinct 4/9 and 1/7 constructions. All classes
remain 0–9 and uppercase A–F. Brushes match the UI's binary Bresenham renderer.
Training uses every uncropped translation of each generated raster.

Thick variants that erase an 8's waist, fill a loop, or otherwise make a B/8
label ambiguous are discarded. Exact conflicting rasters are removed; every
training pool is filtered against the frozen held-out rasters. Style groups
are assigned before rendering. These few procedural families are correlated;
their challenge scores are not evidence of real-world handwriting accuracy.

`letters/data/hex12/grid_regressions.json` retains the exact screenshot pixels
as a labelled **training** example, plus reflected 8s and assistant-drawn
straight-spined B contrasts. Their uncropped translations are training-only.
The original screenshot's checksum and derived pixels are recorded in
`data_manifest.json`. The source image itself is not required for future training.

## What worked and what failed

- Generic font replay reduced scan accuracy; its checkpoint was not deployed.
- Ordinary head fine-tuning improved synthetic examples but drifted existing scores.
- Anchoring affine scores fixed the example but increased scanned B→8 errors from 22 to 53; this candidate was rejected.
- The selected run freezes the hidden layer, preserves the original output thresholds, trains only the 8/B rows, anchors previous affine scores, and penalizes losing previously correct training decisions. Step **4,000** was selected using validation and the explicitly labelled training regression. No test metric selected it.

The hidden layer is byte-for-byte identical in its parameters. Every output
channel except 8 and B has exactly the same mathematical function as before;
multiclass decisions can still change when competing with these two channels.
163 output weights changed. Architecture remains **144 → 128 binary → 16 hex**,
integer weights remain ±15, and network runtime remains **423 RT / 42.3 seconds**.

| Check | Before | After |
| --- | ---: | ---: |
| Supplied training example: 8 / B scores | 6 / 8 | 9 / 8 |
| Scanned validation | 5,285/5,897 | 5,286/5,897 |
| Frozen user validation | 68/71 | 68/71 |
| Latest collected user validation | 77/81 | 77/81 |
| Latest user validation, unique top score | 76/81 | 75/81 |
| Personal check | 15/18 | 15/18 |
| Scanned validation, true 8 or B | 566/703 | 569/703 |
| Stroke validation, true 8 or B | 581/700 | 583/700 |
| Direct scanned 8↔B confusions | 32 | 30 |
| Synthetic grid validation | 272/287 | 272/287 |
| Synthetic grid test | 271/284 | 271/284 |
| Scanned test | 9,064/10,368 | 9,058/10,368 |
| Stroke test | 13,934/16,417 | 13,910/16,417 |
| Synthetic nonsense test accepted | 72/1,024 | 78/1,024 |

The supplied example was deliberately trained on; correcting it is a regression
check, not an independent test. Broader results are essentially unchanged.
The earlier exploratory candidate had already been evaluated on test data,
but its rejection and subsequent training changes were driven by validation
B/8 errors. Reports for both candidates are retained for transparency.

## Other issues exposed

Accepted predictions only are counted; rejected all-zero outputs are not
silently treated as class 0. The remaining confusion gallery is
`remaining_confusions.png`.

| Validation source | Pair | Remaining direct confusions |
| --- | --- | ---: |
| Scanned | 0 ↔ D | 54 |
| Scanned | 4 ↔ 9 | 20 |
| Scanned | 3 ↔ B | 15 |
| Stroke-rendered | 3 ↔ 9 | 75 |
| Stroke-rendered | 0 ↔ D | 70 |
| Stroke-rendered | 3 ↔ 8 | 50 |

Some original labels are visually ambiguous after rasterization. The new
supplement supplies clearer contrasts, but more independent native-grid human
examples are needed to measure generalization beyond these procedural shapes.
The webapp's Examples selector now offers **Synthetic grid challenge** alongside
scanned validation, allowing the user to inspect these constructions directly.

## Reuse

The shared confidence trainer automatically loads the supplement and regression
JSON. Published metadata records the conservative fine-tuning profile; the
normal Train action retains it, refreshes the collection, and still supervises
fresh labels when the previous model disagrees. It writes an unpublished
candidate. The experiment runner is `mcnn_letters.confidence_training`.

`build.py` freezes source data, `evaluate.py --candidate pair_preservation`
compares a selected candidate, and `publish.py` exports the stable full and
weights-only schematics. Reports refuse to overwrite a frozen comparison.
Full diagnostics and selected checkpoint hashes are in `comparison.json` and
`selection_protocol.json`. All heavy jobs ran sequentially with a **12 GB**
hard cap and no swap; the app retains its separate **2 GB** cap.
