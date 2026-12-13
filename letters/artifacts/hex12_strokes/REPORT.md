# Stroke and rejection experiment — 2026-11-26

The production architecture remains **144 → 128 binary → 16 monotonic hex**.
The selected candidate is refinement step 7,500, selected on validation only.
The frozen data, source archives, split manifest, model selection and test
protocol are retained beside this report. Production files use the stable
`12x12_digits` name; the frozen previous model is available for comparison.

## Sources and rendering

- [Original PenDigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits): use the original UNIPEN trajectories and pen lifts, not the eight-point CSV representation. Preserve the supplied writer-independent test split; reserve six training writers for validation.
- [UJI Pen Characters v2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2): digits and uppercase A–F; preserve the supplied test writers and reserve eight training writers for validation.

Both datasets are distributed by UCI under CC BY 4.0. The downloaded archive
URLs, hashes and attribution are recorded in `sources/provenance.json` and the
original dataset descriptions. Writer and source-glyph assignments are in
`writer_split.json`. Every variant stays with its writer. Exact held-out raster
matches are removed from training.

The renderer uses direct Bresenham grid strokes and the UI's square 1/2-pixel
brush. It preserves pen lifts and aspect ratio, with modest size/aspect/position
variation, and discards any variant that would crop. This improves the match to
grid drawing, but tablet strokes still differ from drawings made directly on a
grid. No inference normalization or shift voting is introduced.

| Rendered split | Positive | Non-target letters |
| --- | ---: | ---: |
| Training | 82,944 | 6,880 |
| Validation | 6,988 | 575 |
| Test | 16,417 | 1,440 |

The negative letters are H, K, M, N, T, V, W, X and Y. Obvious aliases such as
O/0, I/1, S/5, Z/2 and G/6 are deliberately excluded. Synthetic controls cover
blank, specks, scattered isolated pixels, solid rectangles, very dense noise
and checkerboards: 4,096 train, 1,024 validation, 1,024 test. They are fixed
before training and do not represent all possible nonsense.

## Frozen comparison

| Model | Scanned test accuracy | Stroke test accuracy | Synthetic junk accepted | Other letters accepted | User validation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 88.24% | 71.94% | 99.71% | 100.00% | 68/71 |
| Stroke replay | 86.96% | 84.66% | 83.20% | 100.00% | 67/71 |
| Stroke + rejection | 87.42% | 84.88% | 7.03% | 30.21% | 68/71 |

Accuracy counts a rejected valid image as wrong. Unique-top accuracy is also
recorded in `comparison.json`; ties use stable class ordering in the app.
Personal check: previous 15/18, stroke replay 15/18, selected 15/18.
The new model rejects 1.71% of scanned test images and 0.82% of stroke test renderings. Stroke test renderings are correlated variants of source glyphs.

A first stronger rejection run lost too many user drawings. Gentler fine-tuning
with teacher replay recovered 68/71 while retaining rejection. The stroke-only
candidate shows that better positive data alone does not solve rejection.
The initial comparison is retained as `initial_comparison.json`. A subsequent
audit found 16 exact training raster matches in stroke test, 26 in scanned test,
3 in stroke validation and 7 in scanned validation. The corrected run removes
all cross-source matches from new training pools: 37 scan rows, one grid row,
22 stroke rows and 2,623 repeated synthetic controls. The controls consequently
include unseen blank/speck/checkerboard rasters; blank rejection is guaranteed
by activation thresholds. `audit.py` verifies zero overlaps in new training.
The warm-start model may have historical exposure to some matching rasters;
removing rows does not erase that. Earlier test results were already observed,
but no test metric was used for corrected checkpoint or threshold selection.

Training uses exact integer affine values, binary hidden activations and
straight-through gradients. Independent softplus/BCE evidence supervision is
combined with positive-class ranking, negative examples and replay of the old
model's predictions. Final monotonic thresholds are chosen on validation;
blank affine values bound the first threshold from below. Thus the actual
exported network produces sixteen zeros on blank input, without an app shortcut.
The outputs are evidence bins, not calibrated percentage probabilities.

## Reproduction and future training

From the repository root, use the same single memory-limited launcher for all
heavy jobs. Do not run independent training jobs concurrently:

```sh
python3 neural/experiments/reversi/limited.py -- uv run --project letters mcnn-letters train --output /tmp/hex_candidate
```

The default confidence checkpoint selects the confidence recipe automatically,
uses the latest collection split, preserves rejection, writes a candidate and
leaves deployment unchanged. For the original controlled experiment, scripts in
`letters/experiments/stroke_confidence/` are ordered `baseline.py`, `download.py`,
`corpus.py`, `train.py`, `evaluate.py`. Baseline/corpus/test scripts refuse to
overwrite frozen results. `publish.py` checks the selected checkpoint hash and
uses the stable production paths.

The selected refinement used `--mode rejection --steps 10000 --distill .75
--hidden-lr .0015 --head-lr .015 --negative-weight 1.2`, warm-started from the
clean stroke-only checkpoint, with `--teacher-checkpoint` set to the frozen
original model. Seeds, hashes and complete validation history are in
`stroke_clean/` and `refined_clean/`. Failed trial checkpoints are not required for reuse.
All jobs ran sequentially with a 12 GB hard cap and swapping disabled. The
local app has a separate 2 GB cap; the combined budgets remain below 16 GB.
