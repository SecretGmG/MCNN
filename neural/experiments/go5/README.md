# Fixed-White 5×5 Go

For the newer both-color policy/value experiment comparing one-shot and
pipeline search, see [5×5 Go pipeline results](pipeline/README.md).

[Policy](policy.json) · [Folded schematic](go5_white.schem) ·
[Port manifest](go5_white.manifest.json) · [Experiment results](metrics.json)

The model plays White under positional superko, no suicide, and raw area
scoring. Two passes end the game, with stones counted as placed. The board
controller enforces the rules and selects the highest-scoring legal move,
using the first output to break ties. The export supplies move scores.

The input is 52 bits. Read A5 through E1 row by row, left to right, with
25 White stone bits followed by 25 Black stone bits. Bit 50 is high after
Black passes, and bit 51 is zero. The outputs use the same 25-point order,
then pass and two zero pads. Scores are integers from 0 to 15.

The architecture is **52 → 100 → 100 → 100 → 100 → 28**. Each hidden layer
uses 52 fixed copy rows to retain the input and 48 trainable binary features.
The schematic occupies **111 × 104 × 43 blocks** with
**324,854** placed blocks. The layout models a 79 RT
frame offset at each of the four handoffs.

## Playing strength

Each column uses the same 192 confirmation openings for every White policy.
The mean is raw White area margin across the two opponent sets. All games
completed.

| White policy | Wins vs tactical Black | Wins vs Black with reply search | White margin |
| --- | ---: | ---: | ---: |
| One binary layer, 20k | 58/192 | 57/192 | -9.76 |
| Two binary layers, 100k | 64/192 | 62/192 | -8.57 |
| Four layers with protected inputs, 112k | 62/192 | 58/192 | -8.80 |
| Hand-written tactical White | 79/192 | 78/192 | -0.71 |

Against 32-visit KataGo as Black on 64 of these openings, the exported model
won **7/64** with a mean margin of
**-15.75**. The hand-written
tactical policy is stronger in the two-opponent suite. The four-layer and
two-layer confirmation margins are close. The paired difference is
**-0.23 points** with a 95% bootstrap interval of
**-2.87 to +2.44**, based on resampling the openings.

### Depth and training

On the 20k development sweep, the plain 1, 2, 4, and 6 hidden-layer models
averaged -11.09, -7.19, -11.01, -12.87
points as White. Protected inputs brought the four-layer model to
-6.60. Exact identity growth matched every
pre-training output on the validation split. The identity-centered backward
surrogate helped the larger grown models play better in the first sweep,
with a remaining gap to the best protected model.

Terminal-margin fine-tuning made a two-layer checkpoint the development
leader. In the subsequent 160-opening selection check, it won 45 and 44
games, while the four-layer student-rollout policy won 64 against each
opponent. That result determined the export. The 192-opening set above
was evaluated afterward. Final-threshold stretching and local hidden
connection masks yielded weaker development candidates.

## Reproduce

Use the retained local data in `data/`. The main file contains 100,000
unique training positions from 8,722 games, 1,600 validation positions, and
1,800 test positions with game-disjoint splits. The supplementary file
contains 12,000 additional positions from student rollouts. A rotation- and
reflection-invariant audit confirmed that observable positions do not
overlap. The base teacher used 12, 32, and 64 visits for train, validation,
and test. The supplemental teacher used 18 visits.

Run from the repository root.

```sh
go5=neural/experiments/go5
data="$go5/data/go5_100000.npz"
uv run --project neural python "$go5/train.py" --data "$data" --limit 20000 \
  --mode carry --depth 2 --steps 7000 --every 500 --output /tmp/go5_carry2
uv run --project neural python "$go5/train.py" --data "$data" \
  --mode grow-carry --depth 4 --start /tmp/go5_carry2/network.json \
  --prior-mix .48 --aux .10 --steps 10000 --every 750 --output /tmp/go5_grown
uv run --project neural python "$go5/train.py" --data "$data" \
  --extra "$go5/data/go5_student_12000.npz" --extra-fraction .30 \
  --mode carry --depth 4 --warm-start /tmp/go5_grown/network.json \
  --surrogate softsign --prior-mix .35 --aux .10 --tactical-aux .10 \
  --steps 5500 --every 500 --lr .008 --output /tmp/go5_final
uv run --project neural mcnn-network-export "$go5/policy.json" \
  --output /tmp/go5_white.schem
uv run --project neural python "$go5/evaluate.py" "$go5/policy.json" \
  --baseline --openings 192 --seed 912417 --output /tmp/go5_confirmation.json
```

The auxiliary ownership, raw-margin, and atari heads are used during
training. The exporter contains the integer policy only. To collect new
data, run `collect.py --help` for the KataGo and student options. Use
`--reserve` when adding student games to an existing corpus.

## Progressive sharpening

See the [matched five-bit and restricted-sign experiments](sharpening/README.md) for training schedules, results, and the two schematic exports.
