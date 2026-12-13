# Current data and user records

`data/hex12/training.pt` preserves the successful binary 12×12 training pool: teacher-approved EMNIST threshold/shift variants and a screened human-data suffix. `provenance.json` records its hash and the scan-pool prefix. `validation.pt` separates scan and human validation; `preview.pt` contains only validation examples for the webapp. `test.pt` retains full test pixels, source IDs, frozen teacher predictions and agreement mask.

Teacher checkpoints and the source-held-out fold map are in `teachers/`. The teacher saw the actual binary rasters, not the original grayscale images. Agreement is a filter, not proof of human readability. The original corpus split is source-glyph separated, not claimed writer-disjoint. Teacher-agreed accuracy is conditional on that filter; the teacher is 100% correct there by construction.

Raw user drawings/reviews remain in **`artifacts/hex12-clean/collection/collection.sqlite3`**. The collection directory and active review queue were not removed during cleanup. Training, validation and personal-check roles are retained. Personal-check images are excluded from training/selection; their exact hashes and human validation hashes are protected when preparing new data.

[Pixel Letters](http://127.0.0.1:8766/collect) has drawing, blind review, and
model testing in one interface. Drawing and review are open-ended and can
be switched at any time. Each drawing prompt assigns its saved widths to
the same split. Both grids follow each stroke, and the width selector sets
which grids to save. Reviews prioritize disagreements with the source
labels and small top-two score gaps within each batch of training
candidates. You can choose the grid-trained model or teacher ensemble.
Previously reviewed bitmaps and held-out examples are excluded.

`dataset.prepare_current_data()` rebuilds from the frozen scan pool and
saved labels. Human reviews supply labels for their exact bitmaps.
Ambiguous and unreadable reviews quarantine their bitmaps. Grid training
drawings keep their originals and every non-cropping translation within two
pixels on each axis. Translation limits come from the ink bounds. Validation and personal-check bitmaps
are excluded from training, including from shifted copies.

Raw EMNIST downloads, unused A–Z/14×14 datasets, font/Alphadigits experiment files, huge candidate caches and failed-run checkpoints were removed. Current model weights, exact shadows, current data and data/teacher code remain. Historical sweep regeneration is intentionally retired; further fine-tuning is supported by the current recipe and retained inputs.

## Grid-drawing fine-tune

When training from a layout, `--grid-fraction` reserves part of each training batch for
saved drawings made directly on the 12×12 grid. These use their authored
labels and exhaustive two-pixel translations that preserve every ink pixel.
Validation includes all saved human validation drawings. Personal-check
drawings stay held out.

Focused sampling gives each source prompt one base weight, split between its
saved widths. Earlier model scores increase the sampling weight of difficult
drawings up to threefold. Half of drawing samples use small changes in size or
slant that preserve the number of stroke components and holes. Reviewed scans
are sampled uniformly. Use `--grid-recipe flat` to sample the translation pool
uniformly, or `--hard-example-reference` to rank difficulty with a specific
checkpoint.

```sh
uv run --project letters mcnn-letters plan 144 128 16 --output /tmp/hex12-layout.json
uv run --project letters mcnn-letters train --layout /tmp/hex12-layout.json --grid-fraction 0.125 --seed 6415 --steps 900 --validation-every 150 --learning-rate 0.006 --output /tmp/hex12_grid
```

The webapp’s recommended checkpoint and its reproducible recipe are linked
from the [model catalog](HEX_MODEL.md).

Use `--shift-fraction 0.60 --shift-limit 4` to sample extra translations
during training. Offsets are drawn from the legal range of each raster, so no
ink is removed. With this option the trainer reserves translations of saved
validation and personal-check drawings, and selects checkpoints using both
the untouched validation rasters and translations within two pixels. Each
glyph has equal weight in the shifted score regardless of how many legal
positions it has. The webapp’s **Train a candidate** action uses the confidence checkpoint’s stored replay recipe. Explicit translation settings are available when training from a layout.

[Authored training strokes](data/hex12/authored_grid_strokes.txt) records the
59 prototypes drawn for the position-robust experiments. The trainer trials
rendered these at different heights, widths, slants and stroke widths.
[Reviewed 3/8/B rasters](data/hex12/reviewed_3_8_B.txt) records 26 clear glyphs
from the frozen training pool, reviewed blind. These files are separate from
the user's saved drawings and labels.

The next round added [46 stroke prototypes](data/hex12/authored_grid_strokes_r7.txt)
and a [blind review of additional scan failures](data/hex12/reviewed_r7.txt).
For the targeted replay trials, direct drawing variants were retained only
when the original stroke components and the number of enclosed regions
survived rotation or rescaling. The frozen training pool and collection
roles are still the source of truth for train and validation membership.
