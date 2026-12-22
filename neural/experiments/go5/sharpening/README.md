# Progressive sharpening experiment

Two matched runs use the current **52 → 100 → 100 → 100 → 100 → 28**
architecture, with 52 exact board-copy channels in every hidden layer.
They share a seed, batches, targets, optimizer, and sharpening schedule.
Each run trained for 24,000 steps on the existing 112,000-position corpus.
The original Go5 policy remains the default.

| White policy | Wins vs tactical Black | Wins vs Black with reply search | Mean White area margin |
| --- | ---: | ---: | ---: |
| Previous Go5 policy | 84/192 | 85/192 | -4.48 |
| Sharpened, five-bit | 27/192 | 27/192 | -15.47 |
| Sharpened, restricted signs | 55/192 | 56/192 | -9.89 |

The games use 192 fresh openings per opponent, seed 106321. A game ends
after two passes and is scored by raw area. The controller applies
positional superko and no suicide, then chooses the highest legal output
with first-index tie breaking. The checkpoints were chosen on held-out
policy loss after both sharpening and quantization had finished.

## Interpretation

The restricted-sign experiment outperformed the five-bit experiment, while
the existing Go5 policy won more games than either sharpening run. The
five-bit export tied its top legal outputs on 95.1% of test positions.
The restricted-sign export tied on 39.4%. Progressive sharpening in this
configuration does not improve the deployed policy. This comparison changes
the weight-sign constraints along with the available precision, so it measures
their combined effect.

## Training and export

The first 20% of training uses bounded smooth communication. Hidden
layers, followed by the output activation, sharpen sequentially through
75% of training. Weight rounding ramps from 70% to 85%. The last 15%
uses hard binary hidden features and quantized weights throughout.

The five-bit run normalizes each output neuron's weights, bias, and
thresholds together before rounding. Its weights use the 31 integer levels
from −15 through 15. The restricted run constrains every learned weight
to the sign allowed by its physical bookshelf position. A scale is computed
per neuron from the shelf limit, outbound rail sum, and both source biases.
The limit is near the largest feasible scale, with integer rounding
headroom. This experiment's largest weight in each layer uses
29–30 magnitude bits. Fixed copy rows use small exact
constants. Inputs and hidden outputs are binary in both exported networks.

The training module and portable integer evaluator agree on all 3,400
validation and test positions. Both schematics passed the folded row
capacity checks and have matching dimensions. Accuracy changes reflect
the combined effects of sign constraints and weight precision.

[Full results](results.json) ·
[Five-bit schematic](five_bit/go5_sharpened_five_bit.schem) ·
[Restricted-sign schematic](restricted/go5_sharpened_restricted.schem)

## Reproduce

Run from the repository root, choosing five_bit or restricted.

```sh
go5=neural/experiments/go5
uv run --project neural python "$go5/train_sharpening.py" --data "$go5/data/go5_100000.npz" --extra "$go5/data/go5_student_12000.npz" --quantization five_bit --output /tmp/go5_five_bit
uv run --project neural python "$go5/train_sharpening.py" --data "$go5/data/go5_100000.npz" --extra "$go5/data/go5_student_12000.npz" --quantization restricted --output /tmp/go5_restricted
```

The first five-bit pilot used a fixed scale of 15, which underused the
available integer levels and caused 93.7% tied top outputs on test
positions. That pilot was discarded and replaced by row normalization.

## Direct output diagnostic

The reported tie rates use the learned final 0–15 activation. On the same
1,800 held-out positions, reading the restricted model's nonnegative integer
buffers directly removes all top-score ties, but teacher top-move agreement
falls from 56.3% to 43.6%. Against tactical Black, wins fall from 55/192 to
9/192; against reply-search Black, from 56/192 to 7/192.

Each exported output neuron has its own quantization scale and learned
threshold calibration. Dividing buffers by those scales also removes ties,
but agreement falls to 20.3%, with 17/192 and 18/192 wins respectively.
Bypassing the output activation changes the policy this checkpoint was
trained to implement. A future direct-score head should train on its raw
logits and export all move scores with one common scale and common offset.
The existing policy and default readout remain unchanged.

`evaluate.py --readout raw` compares final nonnegative buffers, skipping only
the last activation. `--readout normalized` additionally divides by stored
per-neuron quantization scales. Hidden activations are unchanged in both.
See [readout measurements](readouts.json).

## Retraining with direct scores

Both variants were retrained from scratch for 24,000 steps using the same
architecture, data, seed and optimizer recipe. The output layer now trains
on linear scores. A common positive export scale preserves their ordering;
a common offset keeps all possible binary-input buffers nonnegative. Only
hidden layers use step activations. The final threshold module is a zero
threshold for the standard builder's output tap; policy selection reads its
buffer directly, before that threshold. Metadata selects this readout
automatically in `Policy` and `evaluate.py`.

| Policy | Teacher top-move agreement | Tied top scores | Wins vs tactical | Wins vs reply search |
| --- | ---: | ---: | ---: | ---: |
| Five-bit, activated head | 19.1% | 95.1% | 27/192 | 27/192 |
| Five-bit, retrained direct head | 61.6% | 2.9% | 60/192 | 59/192 |
| Restricted, activated head | 56.3% | 39.4% | 55/192 | 56/192 |
| Restricted, retrained direct head | 62.3% | 0% | 71/192 | 68/192 |
| Existing reference | 53.9% | 44.6% | 84/192 | 85/192 |

Agreement and ties use the same 1,800 held-out positions. Games use the
same 192 openings per opponent and seed as above. Improved teacher agreement
does not yet translate into beating the reference, which remains the default.
This is one seed per variant. The integer outputs match inference on all
3,400 validation/test positions, and both exports pass source and rail limits.
These are software checks; no new live Minecraft test was performed.

Reproduce with the commands above, adding `--raw-output` and choosing a
separate output directory. Output-head scales are shared across neurons;
hidden-layer scales remain independent because only their binary results
cross a layer boundary. There is no learned final activation in these runs.

[Retraining results](raw_results.json) ·
[Five-bit direct-score schematic](raw_five_bit/go5_raw_five_bit.schem) ·
[Restricted direct-score schematic](raw_restricted/go5_raw_restricted.schem)
