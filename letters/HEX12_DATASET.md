# Current data and user records

`data/hex12/training.pt` preserves the successful binary 12×12 training pool: teacher-approved EMNIST threshold/shift variants and a screened human-data suffix. `provenance.json` records its hash and the scan-pool prefix. `validation.pt` separates scan and human validation; `preview.pt` contains only validation examples for the webapp. `test.pt` retains full test pixels, source IDs, frozen teacher predictions and agreement mask.

Teacher checkpoints and the source-held-out fold map are in `teachers/`. The teacher saw the actual binary rasters, not the original grayscale images. Agreement is a filter, not proof of human readability. The original corpus split is source-glyph separated, not claimed writer-disjoint. Teacher-agreed accuracy is conditional on that filter; the teacher is 100% correct there by construction.

Raw user drawings/reviews remain in **`artifacts/hex12-clean/collection/collection.sqlite3`**. The collection directory and active review queue were not removed during cleanup. Training, validation and personal-check roles are retained. Personal-check images are excluded from training/selection; their exact hashes and human validation hashes are protected when preparing new data.

`dataset.prepare_current_data()` rebuilds the human suffix from saved answers. It screens actual raster variants, uses held-out teachers for reviewed source glyphs, excludes ambiguous/unreadable reviews and reserved bitmap hashes, and preserves the scan pool. Validation uses the fixed scan set and teacher-approved human validation. No inference-time shifting or fitting is enabled by default.

Raw EMNIST downloads, unused A–Z/14×14 datasets, font/Alphadigits experiment files, huge candidate caches and failed-run checkpoints were removed. Current model weights, exact shadows, current data and data/teacher code remain. Historical sweep regeneration is intentionally retired; further fine-tuning is supported by the current recipe and retained inputs.
