# 28×28 binary digit convolution

The strongest compact candidate uses four shared 8×8 filters at stride five, with one threshold per filter, followed by a binary dense head with ten outputs in 0–15.

| Model | Features | MNIST test | Thin PenDigits test | Thick PenDigits test | Exported blocks | Estimated schedule |
|---|---:|---:|---:|---:|---:|---:|
| Four binary filters and binary head | 100 bits | 87.28% | 84.25% | 80.36% | 10,210 | 26.6 s |
| Two four-level filters and binary head | 50 values, 100 bits at the head | 81.81% | 80.02% | 79.82% | 9,382 | 26.6 s |
| Four four-level filters and ternary head | 100 strengths | 80.26% | 78.04% | 80.93% | 41,817 | 109.4 s |

Block counts cover the exported filter bank and binary head or ternary ROM. A full build also needs the display, window feeder, feature storage and handoff, and the final readout. The ternary version additionally needs the native engine. Schedules are planning estimates. The filter bank is reused at 25 positions. Capture values in filter-major order, then row-major window order within each filter. See each `export.json` for the mapping and interface details.

Screening used 23 configurations, each with 2,400 or 3,200 optimization steps. Each finalist had a fresh 36,000-step run and a 10,000-step refinement. Selection used exact integer inference with a validation objective of 50% MNIST, 35% thin pen strokes and 15% thick pen strokes. The best validation checkpoint for each model came from its 36,000-step run. Finalists were chosen before evaluating their test scores. The shorter runs compare different window counts and feature counts, so they are a screening sweep.

Training used 54,000 original MNIST rasters and trajectories from 25 PenDigits writers. Augmentation varied threshold, stroke thickness, size and placement. Five separate PenDigits writers were held out for validation, and the original 14-writer test split was used for the final score. Thin and thick results use two renderings of the same 3,498 test trajectories. Neither rendering represents people drawing directly in Minecraft.

The matched four-filter control trained on MNIST alone got 88.15% MNIST, 52.72% thin PenDigits and 50.14% thick PenDigits test accuracy. Its best checkpoint used the same validation objective. The existing 10×10 digit model scored 68.96%, 63.01% and 33.48% on those datasets after rasterization at its own display resolution. This reference has different training data and a different architecture.

The 100-bit head has 1,000 dense weight slots and the shared filter bank has 256 kernel slots. An illustrative dense 784 → 48 → 10 model needs 38,112 weight slots. The smaller weight count relies on streaming windows through one physical filter bank.

To reproduce, copy this directory to a writable working location and put the public MNIST IDX gzip files and UCI PenDigits zip in its `data/` directory. The filenames and hashes are in `data-provenance.json`. Use the repository Python environment with `PYTHONPATH=letters/src:neural/src:binary:binary/src:ternary/src:shared/src`. Run `experiment.py prepare`, then the candidate runs. Configuration names are in `experiment.py`, screening budgets in `comparison.json`, and longer run arguments in the training histories. The prepared rasters and downloaded archives are temporary.

Sources:
- [MNIST download mirror](https://github.com/cvdfoundation/mnist)
- [UCI PenDigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits)
