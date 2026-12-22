# 4x4 Reversi: learned policy/value and pipeline search

**Recommended pipeline-capacity trial:** [binary64](models/binary64/network.json)
with branching **(8,3,3)** and four top-one rollout plies (~188 s/core budget),
using 72 of 73 natural slots. Its shorter (4,2,2), rollout-2 variant (~119 s)
did better in the separate opening smoke test but uses only 16 slots. Both
win the tested White game against the exact solver from the true initial
position. The small [linear checkpoint](models/linear/network.json) with
branching (4,2,2), rollout 4 is a faster experimental option (640 weight
shelves), but it has an opening failure in that initial-position test.

[Summary](summary.json) · [Full test comparison](test_search.json) ·
[Validation comparison](validation_search.json) · [Frozen choices](selection.json) ·
[Integer/builder verification](verification.json) · [Search algorithm](../../SEARCH.md)

## Held-out results

An exact solver supplies optimal final occupied-disc margins. The decision
benchmark contains **198 held-out canonical positions**, each with multiple
legal moves and at least four empty cells, tested in **all eight orientations**
(1,584 decisions). Forced moves and almost-finished boards are excluded.
Rotated views are correlated, not 1,584 independent position groups.

The search configuration in each row was selected using validation disc
regret before looking at test results. Percentages mean choosing a move with
the exact best achievable final disc margin, not merely a legal move or a
move that preserves a win.

| Model | Dense widths | Weight shelves | One-shot optimal | One-shot time | Search configuration | Search optimal | Search time |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Linear | 32 → 20 | 640 | 64.5% | ~5.7 s | (4,2,2), rollout 4 | **97.5%** | **~56 s** |
| Binary 32 | 32 → 32 → 20 | 1,664 | 65.3% | ~12.4 s | (4,3,2,2), rollout 2 | 95.5% | ~120 s |
| Binary 64 | 32 → 64 → 20 | 3,328 | 65.8% | ~18.0 s | (8,3,3), rollout 4 | **98.7%** | **~188 s** |
| Binary 96 | 32 → 96 → 20 | 4,992 | 66.7% | ~23.6 s | (4,3,2,2), rollout 2 | 97.6% | ~199 s |
| Deep binary 96 | 32 → 96 → 96 → 20 | 14,208 | 67.6% | ~41.5 s | (4,4,4,2), rollout 4 | 99.1% | ~459 s |

These are **conditional per-move model-core timing estimates**, not measured
Minecraft search circuits. They exclude the game controller, exact rules,
move ranking, board-state transport and feedback wiring. See timing below.

Uniform random legal moves achieve 43.5% expected optimality on these roots;
a handwritten corner/mobility heuristic achieves 65.6%. The direct learned
policies are therefore not a major improvement over the handwritten baseline.
The useful result is the strength gained by searching with a compact model.

For each validation-selected agent, another **128 complete games** use 64
held-out openings, swapping agent color and playing against the exact solver.
The linear search converts **60/61** theoretically winning starts; binary64
also converts 60/61. Their total score is **49.6%**, against a theoretical
ceiling of 50% on these paired starts. The binary96 and deep search choices
convert 61/61 and attain that ceiling on this game sample. This is not a proof
of perfect play. The summaries also include both-color games from the true initial position.
Binary32, binary64 and deep96's selected searches win as White and lose as
Black, matching its solved win/loss outcome. The selected linear and binary96
searches lose as White too. In fact, the linear one-shot policy wins its tested
White game while its search loses: greedy tails can make an opening decision
worse. The sampled midgame results must not be mistaken for a solved bot.

A separate deployment smoke test covers **46 canonical initial/2–4-ply
openings**, mixing training, validation and test positions. It is not another
held-out benchmark. Binary64 converts 37/46 winning starts one-shot, 44/46
with (4,2,2), rollout 2, and 41/46 with (8,3,3), rollout 4. This favors the
shorter variant for an initial bot trial and shows why midgame margin
accuracy alone is insufficient. No checkpoints or search settings were
changed after these observations.

More width/depth did not materially improve the direct policy in these runs.
The larger models can search more slots but cost more latency per round.
Longer greedy tails were not uniformly better: the linear rollout-8 variant
scores 97.9% at ~79 s, compared with 97.5% at ~56 s for rollout 4; some other
models decline with longer tails. All predeclared feasible settings remain
in the full report, including settings that did not improve the tradeoff.

## Models and data

All models have **32 binary inputs**: own stones in row-major order, followed
by opponent stones. There is no color bit; the board is relative to the mover.
The raw head has 17 policy scores (16 squares, then pass), one mover-relative
value, and two unused physical padding rows. Hidden activations are strictly
binary at inference. Weights are integers within **[-15,15]**. The raw scores
are not clamped to 0-15, avoiding unnecessary ties.

Binary64/96 and deep96 reserve 32 hidden channels for exact input copies;
the remaining hidden channels are learned. Binary32 learns all 32 hidden
channels. The linear baseline has no hidden activation.

`RawPolicyValue` reads the final affine buffers, divides by the saved common
integer scale, and removes the saved value offset for the value channel.
The portable JSON retains a final binary marker activation: use this raw
adapter, **not `Network.evaluate()`**, for policy/value inference. It enforces
binary inputs. The common output offset makes raw buffers nonnegative for
all possible binary head inputs; it does not change policy ordering.

The teaching oracle explores **12,351 symmetry-reduced reachable states** from
the ordinary initial board. There are 11,494 nonterminal labeled positions:
9,177 training, 1,148 validation and 1,169 test groups. A hash of the canonical
position fixes the split; its rotations/reflections never cross splits.
Training randomly applies all eight symmetries and balances game phases.
Both sides use the same relative-board network. The exact rules include
forced passes and terminate when neither player can place a disc; unoccupied
cells are not added to either side's score.

Training uses the shared progressive-sharpening implementation, exact action
margins for policy/Q supervision, and exact mover-relative value regression.
The retained runs use 6,000 optimizer steps with cosine learning-rate decay.
Checkpoint selection evaluates exported hard integer graphs, including all
orientations of validation positions. Pilot runs were superseded; only the
current checkpoints and recipes remain.

The split measures **position generalization**, not disjoint game subtrees:
search descendants and later states in evaluation games can belong to the
training split. The oracle is only a teacher/judge; playing agents do not
query it. Software inference caching speeds the benchmark, but no reported
in-game timing receives a cache/transposition-table discount.

## Timing assumptions

`folded_model_latency_gt()` derives a logical v2 schedule from actual planned
handoff offsets, the input lengths and the last active head row. It reproduces
the existing measured 8→8→8 debug reference (42.5 RT first binary output,
49.5 RT last output); the new dimensions have **not** been measured in
Minecraft. Policy/value scores are read before final binary repeaters.

The generic estimator then includes the separate fill waves, greedy rounds,
final value wave and optional overhead. Cadence is **5 GT = 0.25 s** at 20 TPS.
The sweep excludes frontiers larger than the model's natural logical loop
capacity; it does not invent free external storage. Occupancy is recorded,
including padding/unused slots. Serialized child emission and feedback remain
service-model assumptions pending an actual circuit design.

The linear search uses 16 active slots in a 23-slot natural loop. Binary64's
quality choice uses 72 in 73. A fuller queue is not always a better tree:
fixed branching can duplicate scarce legal moves, and a deeper, narrower
initial tree can beat a wider one. Values/legality are never allowed to cross
sample boundaries in the software reference. No search schematic is supplied.

All five saved graphs pass an audit against the hard training network on
1,148 validation inputs, with maximum numerical differences below 2e-15.
Their parameters also round-trip through the folded builder's constraints.
The oracle is checked against independent array rules, symmetry transforms,
and uncached brute-force endgames.

## Run

From the repository root, with the usual environment/dependencies:

```sh
# Run the fast experimental learned search; it has a known opening weakness.
uv run --project neural mcnn-search --checkpoint neural/experiments/reversi4/models/linear/network.json --branching 4 2 2 --rollout-depth 4

# Near-full pipeline and higher held-out margin accuracy.
uv run --project neural mcnn-search --checkpoint neural/experiments/reversi4/models/binary64/network.json --branching 8 3 3 --rollout-depth 4

# Shorter, underfilled search; add --estimate-only for just its timing.
uv run --project neural mcnn-search --checkpoint neural/experiments/reversi4/models/binary64/network.json --branching 4 2 2 --rollout-depth 2

# Explicitly budget any future controller/return/reduction latency in GT.
uv run --project neural mcnn-search --checkpoint neural/experiments/reversi4/models/linear/network.json --branching 4 2 2 --rollout-depth 4 --feedback-gt 20 --reduction-gt 10 --estimate-only
```

To reproduce training, run `train.py` for the five hidden layouts: no hidden
layers, (32), (64), (96), and (96,96). Add `--carry` for the last three.
The data is regenerated deterministically if absent; the exact oracle needs
no downloaded dataset or external engine.

```sh
uv run --project neural python neural/experiments/reversi4/train.py --hidden --steps 6000 --every 500 --output neural/experiments/reversi4/models/linear
uv run --project neural python neural/experiments/reversi4/train.py --hidden 64 --carry --steps 6000 --every 500 --output neural/experiments/reversi4/models/binary64

uv run --project neural python neural/experiments/reversi4/evaluate.py --split 1 --positions 10000 --output neural/experiments/reversi4/validation_search.json
uv run --project neural python neural/experiments/reversi4/select.py
uv run --project neural python neural/experiments/reversi4/evaluate.py --split 2 --positions 10000 --all-symmetries --games 64 --selection neural/experiments/reversi4/selection.json --output neural/experiments/reversi4/test_search.json
uv run --project neural python neural/experiments/reversi4/audit.py
uv run --project neural python neural/experiments/reversi4/report.py
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` for lightweight CPU runs.
Further comparisons should retain these test results as frozen observations
and use validation for any new training/search choices.
