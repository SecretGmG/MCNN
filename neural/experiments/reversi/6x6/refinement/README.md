# 6×6 refinement: smaller and faster, without a demonstrated strength gain

The selected **72 → 64 → 40** binary model achieved the same pooled observed
game score as the previous 128-feature search, with **half the weight shelves**
and **30% less estimated core search time**. It is still substantially weaker
than the software search opponents. These results do not establish equivalent
strength or a strength increase.

[Recommended checkpoint](models/equivariant64/network.json) ·
[Recommendation and parameters](recommendation.json) · [Compact results](summary.json) ·
[Paired test games](matches_test.json) · [Held-out decisions](evaluation_2.json) ·
[Integer/export checks](verification.json) · [Frozen test plan](test_plan.json) ·
[Initial-position diagnostic](initial_smoke.json)

## Final comparison

Settings and checkpoints were selected on validation before testing. Each
opponent uses the same 32 fresh eight-ply openings, with agent colors swapped:
64 games against depth four and 64 against depth six. A game score awards one
for a win and half for a draw. The two opponent sets and colors are correlated
through their shared openings; they are not 128 independent starting positions.

| Agent | Architecture | Weight shelves | Core time per decision | Score vs depth 4 | Score vs depth 6 | Pooled score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous one-shot | 72 → 128 → 40 | 14,336 | 35.25 s | 8.6% | 7.8% | 8.2% |
| New one-shot candidate | 72 → 64 → 40 | 7,168 | 24.05 s | 4.7% | 6.3% | 5.5% |
| Previous search | 72 → 128 → 40 | 14,336 | 221.5 s | 25.8% | 16.4% | **21.1%** |
| **Compact search** | **72 → 64 → 40** | **7,168** | **154.7 s** | **23.4%** | **18.8%** | **21.1%** |
| Fast linear search | 72 → 40 | 2,880 | 39.5 s | 12.5% | 7.0% | 9.8% |

The compact and previous searches each finished with **26 wins, two draws and
100 losses** across the two opponents. The compact search's mean disc margin
was −15.71, versus −16.84 previously. The paired score difference is zero;
`summary.json` reports an opening-group bootstrap interval. Equal observed
scores do not prove equivalence. The fast model is a clear strength tradeoff,
not a stronger replacement. The smaller direct policy failed to generalize
its validation advantage and is not recommended as a strength improvement.

The post-test initial-position diagnostic is also a limitation: the compact
model lost both colors against both opponents. The previous search drew one
game against depth four and lost its other three. These settings were already
frozen and were not changed after this diagnostic. This is an efficiency
research candidate, not a convincing full-game deployment yet.

Depth-four self-play scored 50%, as did depth-six self-play. Depth six scored
67.2% against depth four on these same paired starts, confirming that it was
a stronger opponent in this sample. Neither engine is an exact midgame oracle.

## Recommended architecture and search

The 72 inputs are own discs followed by opponent discs, in row-major order
and relative to the mover. The hidden layer has 64 strictly binary features.
There are 37 raw move outputs (36 squares plus pass), one raw position-value
output and two padding rows. Weights are integers in [−15,15].

The recommended model uses **eight orbits of eight hidden features** tied
under the board's rotations and reflections. The move head transforms with
the board; the position head is invariant. Tying is applied during training
and exported as ordinary dense weights. It requires no extra inference passes,
new input features or additional circuit modules. The hard integer export's
symmetry is covered by a regression test.

Search branches **(4,2,2)**, then advances each of its 16 frontier slots by
**two top-one rollout plies**, followed by a final value evaluation and minimax
backup. It occupies 16 of 97 natural loop slots at 5-GT initiation. Leaves use
the maximum calibrated legal move value (`qmax`), with mover/root perspective
conversion. This selected model still predicts **final occupied-disc margin**,
not win probability. Terminal leaves use exact occupied-disc counts.

`RawPolicyValue` reads affine buffers before the final binary marker;
`MaxQValue` removes the saved offset/gain and masks illegal actions. Do not use
`Network.evaluate()`'s marker outputs as game scores. No full game controller
or search schematic is supplied.

The 154.7-second budget is conditional **model-core timing at 20 TPS**, not a
measured Minecraft game-playing circuit. It excludes rules, move ranking,
state transport, feedback wiring and control overhead. The compact model's
single joint pass is 24.05 seconds. All agents use the same timing assumptions;
software inference caches receive no Minecraft timing discount.

The fast linear option uses branching (4,2), no greedy tail and max-Q leaves.
Its 39.5-second budget is about 5.6 times faster than the previous search,
but its observed pooled game score is less than half as high.

## Training and evaluation

The retained dataset contains **33,408 training**, **1,031 validation** and
**1,030 test** positions. The old training positions were relabeled, and 400
new games mixed the old student, a depth-four teacher and exploration.
The new teacher uses depth six with an eight-empty exact extension and a
bounded transposition table. Its scores were checked against the uncached
engine. No playing agent queries the teacher.

New validation/test source games are disjoint. All old observed position
orbits are excluded from the new held-outs, every training/held-out symmetry
orbit is disjoint, and old held-out positions remain excluded from training.
Search descendants or later game states can nevertheless coincide with training
positions. The 48 validation/test opening orbits were frozen before training
and excluded from all retained datasets and the old corpus.

Ten candidates covered linear, widths 48/64/96/128, fixed input-copy channels,
a compact two-hidden-layer design, exact D4 tying, and an outcome-target
ablation. All used 8,000 optimizer steps and progressive sharpening. Checkpoint
selection used a fixed validation subset; the search sweep used 64 validation
midgames and 64 exact endgames. Several latency-bounded alternatives were then
compared in 32 validation games each. Final direct/fast/quality roles were
frozen from those validation games, before the test set was evaluated.

The separate decision test uses 192 midgames judged by depth eight with an
eight-empty extension, and 96 solved endgames with 4–8 empty cells. Midgame
agreement is approximate teacher agreement. The compact search's estimated
midgame regret was 3.16 discs versus 2.64 previously; exact-endgame regret was
2.09 versus 1.69. It did not improve these decision metrics. The retained result
is an efficiency improvement at similar observed full-game score.

## Experiments that did not improve the result

- More width, a second hidden layer and changed copy/loss settings did not
  establish a better runtime/strength tradeoff on validation games.
- Broad shallow frontiers improved some decision scores but did not reliably
  improve complete games. A better teacher-regret score was an unreliable
  model-selection objective by itself.
- Win/draw/loss targets did not improve validation games. Solved targets used
  exact outcome signs; unresolved targets used a softened teacher margin.
  Search used matching terminal ±1/0 utility and bounded uncertain predictions
  to ±0.99. This was a teacher-distilled outcome ablation, not AlphaZero-style
  self-play training. Outcome-value training is motivated by the
  [AlphaZero formulation](https://arxiv.org/html/1712.01815v1).
- The smaller direct policy looked better on validation but was worse on the
  fresh test games. It remains a diagnostic checkpoint, not the recommendation.

No models or search settings were changed after final test outcomes were seen.

## Memory safety and verification

An initial attempt exhausted memory by retaining row views from repeatedly
decompressed NPZ arrays. `training_seed()` now loads each array once and copies
only selected rows. A regression test checks that each field is read once and
that retained rows own only their small allocations.

All resumed heavy jobs ran serially in one named systemd user unit with a
**12 GB aggregate hard cap**, **no swap**, low scheduling priority and a
150% CPU quota. Children share the cap; a second concurrent job is refused.
The user's absolute ceiling is 16 GB. The corrected data job peaked at 363.7
MiB, the main serial training job at 676.9 MiB, and the final test job at
335.9 MiB. The preliminary memory smoke peaked around 1.2 GiB. Do not bypass
`limited.py` or start additional independent heavy jobs alongside it.

All ten graphs passed hard-inference/export agreement and folded bounds audits,
including nonnegative raw head buffers for every binary head input. The final
full suite passed **297 tests**. Tests cover rules, inversion, calibrated max-Q,
outcome utility, exact exported symmetry, NPZ retention and cached fixtures.

## Reproduce

From the repository root, set the usual `PYTHONPATH` to
`binary/src:binary:shared/src:neural/src:ternary/src:letters/src` and use one
OpenMP/BLAS thread. Use `ternary/.venv/bin/python` for `python` below.
The launcher requires the systemd user manager and refuses an unbounded run.

```sh
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py collect
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py train
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py validate
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py outcome
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py freeze
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py test
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine.py report
```

These commands reproduce the retained protocol. A new experiment should use
new hold-outs rather than tuning against these frozen test results. Old 6×6,
8×8, Go and classifier artifacts were not replaced.
