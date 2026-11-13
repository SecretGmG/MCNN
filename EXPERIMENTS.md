# Retired experiments

- Queuennect 4 neural bots: weaker than search baselines under the runtime budget; generated model runs and training data removed. Reusable rules/search/evaluation code remains.
- Font-heavy training: poor transfer to handwritten drawings; removed fonts and related runs.
- Unscreened low-resolution rasterization: ambiguous or broken strokes; replaced with exact-raster teacher screening.
- Deep step-activation convolutions: lossy compression and worse measured quality/runtime than dense binary features; retired the application-specific layouts/trainers.
- Dense binary → ternary heads: the tested head reached 89.72% validation at 87.6 s, below the binary alternative on both metrics; removed runs and the duplicate hybrid class.
- Learned nonuniform thresholds: earlier runs did not improve the selected tradeoff. A new matched check gets 11/13 human validation drawings versus 10/13, but scanned validation falls from 92.81% to 92.62%; default unchanged, one candidate retained.
- Aggressive final caps 0..1/0..2: too many ties and insufficient accuracy in the tested runs; removed checkpoints.
- 24/32-feature compact models: failed the 90% target; the 32-feature representative scored 89.80% test. Removed failed weights and data.
- Higher-precision hidden compression and alternative projection/pruning recipes: no better selected tradeoff; removed candidates and one-off scripts.
- Historical 28×28/14×14 searches and prediction ensembles: superseded by the current 12×12 single-model workflow; obsolete formats, caches and reports removed.

- Treating two-bit hidden features as directly connected binary neurons was an export mismatch: binary inputs require an encoder. Replaced the recommended classifier with a retrained 64-neuron single-bit hidden layer; the tested 48-neuron version missed 90% scanned validation.
