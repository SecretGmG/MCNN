# Retired experiments

- Queuennect 4 neural policies lost to search under the hardware runtime budget. Reusable game and search code remains.
- Larger raster convolutions, two-bit hidden features, and widened 12×12 classifiers gave a weaker accuracy, size, and latency tradeoff than the selected folded classifier. The compact 8×8 and 10×10 deployments cover distinct display sizes.
- Unscreened downsampling created ambiguous strokes. Font-heavy and aggressively capped training transferred poorly to drawings. The current recipe mixes screened scans and prompt-balanced hand drawings.
- The drawing sweep favored capped hard-example sampling and small, topology-preserving shape variants. Larger shifts, stronger score margins, and synthetic fonts failed to beat the selected checkpoint.
