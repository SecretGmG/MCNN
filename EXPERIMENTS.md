# Retired experiments

- Queuennect 4 neural policies lost to search under the hardware runtime budget. Reusable game and search code remains.
- Larger raster convolutions, two-bit hidden features, and widened 12×12 classifiers gave a weaker accuracy, size, and latency tradeoff than the selected folded classifier. Smaller-display and hybrid checkpoints were retired when the 12×12 deployment was selected.
- Unscreened downsampling created ambiguous strokes. Font-heavy and aggressively capped training transferred poorly to drawings. The current recipe mixes screened scans and prompt-balanced hand drawings.
- The drawing sweep favored capped hard-example sampling and small, topology-preserving shape variants. Larger shifts, stronger score margins, and synthetic fonts failed to beat the selected checkpoint.

- Additional failure-focused and paired position sampling did not reliably improve held-out drawings. Their candidate artifacts were removed.

### 12×12 stroke data and rejection (2026-11-26)

Direct stroke rendering improved writer-separated stroke test recognition from
71.94% to 84.88%. Positive replay alone still accepted most junk; independent
evidence training with explicit negatives cut fixed synthetic junk acceptance
from 99.71% to 7.03%, retaining 68/71 user validation and 15/18 personal check.
Scanned test fell from 88.24% to 87.42%. Strong initial rejection training hurt
user drawings; gentler training with teacher replay recovered them. An exact
raster-overlap audit led to a corrected rerun; initial results are retained.
See [report](letters/artifacts/hex12_strokes/REPORT.md).

### Native-grid 8/B refinement (2026-11-26)

Added 26,068 shifted procedural grid rasters plus explicit 8/B regressions.
Uniform font replay hurt scans; unconstrained score correction biased B toward
8. Freezing hidden features, preserving thresholds and old correct pair
margins fixed the supplied training example with a small validation gain
(566→569/703 true 8/B cases), retaining 68/71 user validation. Broader test
accuracy is essentially unchanged. See [report](letters/artifacts/hex12_strokes/grid_targeted/REPORT.md).
