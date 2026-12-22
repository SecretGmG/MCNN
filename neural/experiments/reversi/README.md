# Larger Reversi: 6×6 and 8×8 pilot

The newer [6×6 refinement](6x6/refinement/README.md) retains the observed
overall game score with half the weights and 30% less model-core search time.

**6×6 is the more promising next target.** The 128-feature binary model gains
strength from a small pipeline search, especially when leaves use its maximum
calibrated legal move value. Full 8×8 fits the model interface, but these pilot
models are weak and their search is slower. Neither board has a complete
Minecraft game controller or a demonstrated strong bot yet.

[Compact results](summary.json) · [Integer/export audit](verification.json) ·
[6×6 test](6x6/evaluation_2.json) · [8×8 test](8x8/evaluation_2.json) ·
[Search algorithm](../../SEARCH.md)

## Results

Three models were trained per board. All hidden communications are binary;
all weights fit [−15,15]. Inputs are own discs followed by opponent discs,
relative to the mover. Hidden layers retain an exact copy of those inputs;
the remaining channels are learned. Output widths include move scores, pass,
a separate value and padding. No color bit is needed.

| Board | Architecture | Weight shelves | One-shot model-core time |
| --- | --- | ---: | ---: |
| 6×6 | 72 → 40 | 2,880 | 11.8 s |
| 6×6 | 72 → 128 → 40 | 14,336 | 35.3 s |
| 6×6 | 72 → 128 → 128 → 40 | 30,720 | 58.8 s |
| 8×8 | 128 → 68 | 8,704 | 20.2 s |
| 8×8 | 128 → 192 → 68 | 37,632 | 54.9 s |
| 8×8 | 128 → 192 → 192 → 68 | 74,496 | 89.6 s |

Each held-out decision benchmark has 96 midgames and 96 exact endgames.
The midgame judge is a deeper version of the handcrafted teaching engine,
not an oracle. Endgame roots have 4–8 empty cells and their final occupied-disc
margins are solved exactly. Empty cells are not awarded to the winner.

For the shallow binary models, these validation-selected searches illustrate
the useful tradeoff:

| Agent | Midgame estimated regret, discs | Exact-endgame regret, discs | Exact-endgame optimal moves | Complete-game W/D/L vs depth-4 baseline | Core time per move |
| --- | ---: | ---: | ---: | --- | ---: |
| 6×6 one-shot | 2.97 | 2.61 | 57.3% | 0 / 0 / 16 | 35.3 s |
| 6×6 value-head search | 2.24 | 1.52 | 72.9% | 3 / 0 / 13 | 221.5 s |
| **6×6 max-Q search** | **2.00** | **1.20** | **78.1%** | **5 / 0 / 11** | **221.5 s** |
| 8×8 one-shot | 1.89 | 3.93 | 56.3% | 0 / 0 / 16 | 54.9 s |
| 8×8 value-head search | 1.81 | 1.75 | 69.8% | 1 / 0 / 15 | 480.4 s |
| 8×8 max-Q search | 2.14 | 2.58 | 66.7% | 0 / 0 / 16 | 480.4 s |

The 6×6 search branches (4,2,2), then follows two top-one rollout plies,
using 16 of 141 natural slots. The 8×8 shallow search branches (8,4,2) with
four rollout plies, using 64 of 220 slots. Larger frontiers are not inherently
better; the selection minimizes validation regret rather than maximizing
occupancy. One extra final evaluation supplies the value after the last move.

Deeper networks did not justify their cost in this pilot. The 6×6 deep
model's selected max-Q search scored 2 wins and 1 draw in 16 games at 511 s;
the 8×8 deep search won none of its games. All configurations, including
failures, remain in the validation and test reports. The linear 6×6 value
search reached 81.3% exact-endgame optimality at 133.5 s, but its complete-game
margin was much worse than the shallow binary max-Q model's. Endgame results
alone are not enough to choose a deployment model.

Complete games use eight four-ply random openings, swapping agent colors.
They are a small deployment smoke test, not 16 independent opening groups or
a game-disjoint generalization test. Some opening positions can be in training.
The handcrafted depth-one baseline scores 1/16 against depth four on 6×6;
matched depth-four self-play scores 50%, as expected for paired colors.
See `baselines` in the full reports for both board sizes. Do not interpret a
small win count as a precise rating or as strength against human players.

**Timing scope:** estimates use the existing folded v2 timing helper, 20 TPS,
and 5-GT initiation. They exclude exact rules, policy ranking, game controller,
board transport and feedback wiring. Raw policy/value buffers are read before
binary output repeaters. No new schematic was generated; these dimensions
have not been measured in Minecraft.

## Calibrated move values

Unlike the previous Go policies, these move outputs are explicitly supervised
as **mover-relative predicted final disc margins**, divided by board area.
Policy preference loss is combined with Q regression, position-value regression
and a small value/max-Q consistency loss. A common gain of four improves raw
integer resolution. Shared `MaxQValue` removes the saved offset and gain,
selects only legal actions and bounds values to [−1,1]. Arbitrary policy logits
must never be used with this adapter.

At a nonterminal leaf, search uses either the separate decoded value or the
maximum decoded legal Q. At terminal leaves it uses exact occupied-disc counts.
Both are converted to the root perspective before alternating min/max backup.
Flipped discs are already represented in the child board; no separate reward
is added. Direct move selection is identical under both readouts.

Approximate Q predictions are not guaranteed to satisfy the Bellman equation.
Max-Q helps the 6×6 pilot but does not reliably help 8×8. Policy truncation,
greedy tails, value error and distribution shift remain limitations.

## Data and teacher

The reusable native baseline uses bounded alpha-beta with mover-relative
mobility, corner/edge, frontier and phase-weighted disc features. It has no
learned evaluation weights or opening book. It is **not Edax** and midgame
labels are not exact. A stronger independent 8×8 benchmark such as
[Edax](https://github.com/abulmo/edax-reversi) would be needed before claiming
competitive full-board play.

Training labels use depth four plus exact continuation once eight or fewer
empties remain. The judge uses depth six plus a ten-empty extension. Depth
counts placements; a forced pass swaps players without consuming placement
depth. An extension can also solve a position above its threshold when the
ordinary search reaches that threshold. Each root action receives a full-window
search, so training targets are estimates rather than alpha-beta bounds.

| Board | Source games | Unique symmetry groups | Train / validation / test |
| --- | ---: | ---: | --- |
| 6×6 | 1,200 | 31,923 | 25,393 / 3,239 / 3,291 |
| 8×8 | 600 | 33,044 | 26,361 / 3,284 / 3,399 |

Trajectories mix teacher choices with exploration. Canonical current-player
D4 positions are deduplicated and split by a fixed hash, so no symmetry orbit
crosses splits. **Games and search descendants can cross splits**, just as in
the 4×4 experiment; this measures position generalization. Training uses
random symmetries, phase balancing and progressive sharpening for 4,000
steps, batch 256, seed 20261121. Checkpoint selection uses at most 1,024 fixed
validation positions. Search selection uses 32 validation midgames and 32 validation endgames per
board. Checkpoints and search choices were frozen
before test evaluation; these test results must not become tuning data.

## Verification and next step

Generic bitboard rules match independent array games on 4×4, 6×6 and 8×8.
Native endgame labels match independent brute-force searches, including
passes. Tests cover legal-action masking, max-Q offset/gain calibration,
terminal values and checkpoint-size inference. All six models round-trip
through folded builder bounds, match hard integer inference within 6e-15 and
have nonnegative raw head buffers for every binary head input. Dataset audits
confirm zero symmetry-orbit overlap and `value_target == max(Q_target)`.
The full relevant repository suite passed **284 tests**.

The next focused experiment should stay on **6×6**, use the shallow max-Q
checkpoint as a baseline, and improve opening/midgame supervision and
student-generated positions. More depth alone did not solve the problem.
The data here are modest pilots, not a limit on achievable playing strength.
Keep 8×8 as a scaling test until a stronger teacher and independent benchmark
are available.

## Reproduce

From the repository root, set
`PYTHONPATH=binary/src:binary:shared/src:neural/src:ternary/src:letters/src`,
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and use
`ternary/.venv/bin/python` in place of `python` below. The native teacher
requires a C++17 `g++`; its source is packaged with `mcnn-neural` and a
source-hashed shared library is compiled into the temporary directory.

```sh
python neural/experiments/reversi/data.py --size 6 --games 1200 --depth 4 --exact-empty 8 --output neural/experiments/reversi/6x6/data.npz
python neural/experiments/reversi/data.py --size 8 --games 600 --depth 4 --exact-empty 8 --output neural/experiments/reversi/8x8/data.npz
python neural/experiments/reversi/run_training.py --size 6
python neural/experiments/reversi/run_training.py --size 8
# Repeat for --size 8, keeping validation selection before test evaluation.
python neural/experiments/reversi/evaluate.py --size 6 --split 1 --positions 32 --endgames 32
python neural/experiments/reversi/evaluate.py --size 6 --split 2 --positions 96 --endgames 96 --games 8
python neural/experiments/reversi/baselines.py --size 6 --split 2
python neural/experiments/reversi/audit.py
python neural/experiments/reversi/report.py
# Inspect the current 6×6 max-Q experiment and conditional timing.
python -m mcnn_neural.search.cli --checkpoint neural/experiments/reversi/6x6/models/binary/network.json --leaf-value qmax --branching 4 2 2 --rollout-depth 2
```

The older [4×4 experiment](../reversi4/README.md) and Go artifacts remain
unchanged. Recollecting data or changing models is a new experiment; regenerate
choices/judge caches as appropriate and freeze new tests.

## Memory limits for further experiments

Run data generation, training and benchmarks through `limited.py`, for example:

```sh
python neural/experiments/reversi/limited.py -- python neural/experiments/reversi/refine_train.py
```

The launcher uses a single named systemd user unit with an aggregate **12 GB**
hard memory cap, swap disabled, low scheduling priority and a 150% CPU quota.
Children share that cap; a second concurrent unit with the same name is refused.
The user has set an absolute **16 GB** ceiling for this work. Do not bypass the
launcher or start additional independent heavy jobs alongside it. If the user
manager is unavailable, fail rather than run without a memory limit.

A previous refinement attempt exhausted memory by repeatedly evaluating
`npz["x"][i]`: every retained row kept a separately decompressed full array
alive. `training_seed()` now reads each compressed array once and retains only
small copied rows; a regression test checks those allocations.
