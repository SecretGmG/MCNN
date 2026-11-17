# 7×7 Go with folded v2

All base models use 104 inputs, including the two stone planes and the six
existing game-context bits, and 100 binary neurons in each hidden layer.
The ordinary output has 49 point scores, one pass score, and two unused
channels for alignment. Training uses the default ±15 weight bounds and the
folded plan, with hidden bits idle low on an all-zero input. Legality and
positional superko come from the controller. Moves use first-index argmax
over legal points and pass.

Checkpoints were selected by validation cross-entropy on the original
game-level split of 14,000 KataGo-labeled positions. Each game matchup
uses 24 openings with both assignments of color, for 48 games. Scoring
uses the repository's territory counter after two passes, without a
separate dead-stone adjudication phase.

| Hidden layers or variant | Test policy loss | Uniform legal | Old ternary bot | Capture-and-atari bot |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2.498 | 35/48 | 26/48 | 2/48 |
| **2** | **2.500** | **33/48** | **27/48** | **5/48** |
| 4 | 2.513 | 27/48 | 26/48 | 4/48 |
| 6 | 2.530 | 28/48 | 24/48 | 2/48 |
| 4, initialized from the one-layer policy | 2.499 | 32/48 | 26/48 | 4/48 |
| 2, two hex digits per move | 2.499 | 27/48 | 25/48 | 2/48 |
| 2, added capture and rescue planes | 2.478 | 29/48 | 31/48 | 1/48 |

For the 2-layer model, summing scores across eight board symmetries gave
21/48, 25/48, and 0/48 against the same three opponents. Giving a tactical
score four times the weight of the network score in the move selector gave
48/48, 45/48, and 23/48. This is a software controller experiment. The
schematic exposes the network scores for an external selector.

A follow-up using 64 color-paired openings (seed 991) gave these win counts:

| Move selection | Uniform legal | Old ternary bot | Capture-and-atari bot |
| --- | ---: | ---: | ---: |
| Network scores | 77/128 | 70/128 | 8/128 |
| Network scores plus tactical score × 4 | 125/128 | 116/128 | 50/128 |

All follow-up games ended by two passes. Adding depth beyond two
layers did not improve the comparison against the tactical bot. Even the
hybrid trailed that bot across the larger set.

## Reproduce

Run from the repository root. Change the number of widths after
`--hidden` to reproduce other depths. Use `--nibbles` for the two-digit
output, or `--atari-inputs --epochs 50` for the capture and rescue planes.

```sh
uv run --project neural python neural/experiments/go7/train.py --hidden 100 100 --output /tmp/go7-two
uv run --project neural python neural/experiments/go7/games.py neural/experiments/go7/policy.json --output /tmp/go7-games.json
uv run --project neural mcnn-network-export neural/experiments/go7/policy.json --output /tmp/go7-two.schem
```

The [policy checkpoint](policy.json) is the two-hidden-layer single-pass
model. Its export occupies 115 × 104 × 33 blocks and contains 216,406 placed
blocks. The two handoffs each have a modeled phase offset of 79 RT.

In a local Minecraft Java 1.21.11 test with extended signal strengths,
the export matched all 52 expected scores for each of five legal game
positions and an all-zero reset vector. The outputs settled within
556 redstone ticks from the start of the input sequence, or 55.6 seconds
at 20 game ticks per second. Move selection and board updates are
external to this measurement.

## Larger training set

The expanded dataset uses KataGo 1.18.1 OpenCL with the
`kata1-b6c96-s175395328-d26788732` network at 12 visits per position.
Noisy teacher rollouts supply most games. Every fifth game switches
after six opening plies to the original two-layer policy playing
the capture-and-atari bot, with the student's color alternating.
The 100,000 training positions span 2,134 games and 89,208 distinct
input vectors. Of these positions, 27,798 come from 426 student
games against the tactical bot. Validation and test each contain
4,000 positions, from 123 and 118 separate games, respectively.

The raw label is KataGo's neural prior, masked to legal moves. The
search label is 80% normalized root-move visits and 20% prior, with
prior alone as a fallback when no legal move has visits. The top
moves differ on 9.3% of the full training set.

All six runs fixed the architecture at 104 → 100 → 100 → 52 and used
one training seed. The nested 14k, 50k, and 100k subsets trained for
120, 34, and 17 epochs at batch size 256, giving 6,600–6,664 optimizer
steps each. Both label types share the positions and held-out games.

| Training positions | Labels | Random legal /128 | Old ternary /128 | Tactical /128 | Tactical rematch /192 |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous checkpoint | Raw | 77 | 70 | 8 | 6 |
| 14,000 | Raw | 85 | 73 | 20 | 24 |
| 50,000 | Raw | 101 | 93 | 27 | 40 |
| 100,000 | Raw | 101 | 85 | 29 | 41 |
| 14,000 | Search | 95 | 82 | 31 | 37 |
| 50,000 | Search | 94 | 78 | 30 | 44 |
| 100,000 | Search | 98 | 79 | 22 | 34 |

The game sets use paired openings with seeds 991 and 4810. All games
ended by two passes. The 100k search model had the best held-out
search cross-entropy, 2.193, and won 56/320 against the tactical bot.
The 50k search model won 74/320 and the 100k raw model won 70/320.

On the seed-4810 openings, the 100k raw model won 112/192 head-to-head
against the previous checkpoint and the 50k search model won 110/192.
Giving the same external tactical score four times the weight of the
network score produced 130/192 wins against the tactical bot for the
100k raw model, 109/192 for the 50k search model, and 89/192 for the
previous checkpoint.

The [100k raw checkpoint](policy-100k.json) performed best with the
tested tactical selector. The [50k search checkpoint](policy-50k-search.json)
had the most standalone wins against the tactical opponent.
The [100k raw schematic](policy_100k.schem) passed folded export checks.
It uses the same 115 × 104 × 33 bounding box. Live Minecraft timing
above was measured with the previous weights. The tactical selector
and board controller are external.

### Reproduce the data-size sweep

The optional local dataset `data/go7-100000.npz` contains 108,000 rows
including validation and test. Its SHA-256 is
`ceef02d16dd830d66878af25cb39867bae1bb4774e86a43e36a3165b55921e3f`.
From the repository root, collect a new dataset with a local KataGo
executable and the model named above, or use the retained local data.

```sh
experiment=neural/experiments/go7
uv run --project neural python "$experiment/collect.py" \
  --katago /path/to/katago --model /path/to/model.txt.gz \
  --config "$experiment/katago.cfg" --student "$experiment/policy.json" \
  --output /tmp/go7-data --positions 100000 --parallel 64
```

Train with `--training-positions 14000 --epochs 120`,
`--training-positions 50000 --epochs 34`, or
`--training-positions 100000 --epochs 17`. Set `--target policy`
for raw labels or `--target search_policy` for search labels.

```sh
experiment=neural/experiments/go7
uv run --project neural python "$experiment/train.py" --hidden 100 100 \
  --data "$experiment/data/go7-100000.npz" --training-positions 100000 \
  --target policy --epochs 17 --output /tmp/go7-100k
uv run --project neural python "$experiment/games.py" /tmp/go7-100k/network.json \
  --openings 64 --opening-seed 991 --output /tmp/go7-100k/games.json
```
