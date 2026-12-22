# Fixed-frontier pipeline search

The first implementation has two search phases: **fill a bounded frontier**
with a fixed-branching tree, then **advance its leaves with top-one policy
rollouts at the available pipeline throughput**. A final value pass and
min/max reduction select the root move. This is selective minimax with policy
rollouts as its leaf evaluator; it is not minimax over the rollout tails.

The implementation is in `src/mcnn_neural/search/`. It is a software reference
and an explicit timing budget. It does not generate hardware, train a model,
or claim a cycle-accurate physical feedback circuit.

## Constraints and hyperparameters

- `branching=(b0, b1, ..., bd_minus_1)` selects the highest-ranked legal moves
  at successive fill depths. `b0` is the root branching factor.
- `rollout_depth=R` is the number of additional top-one moves after filling.
  Zero is valid. A fresh value evaluation follows the last move.
- `queue_capacity=C` bounds the frontier. Its fixed number of slots is
  `F = product(branching)`, which must be at most C. Capacity defaults to F.
- Each slot contains a complete game state. No ancestor-board tree, saved
  move sequence, per-slot child queue or transposition table is retained.
  The original root remains available as the fixed input.
- Scores and fixed scheduling counters may exist outside the state queue.
  The reference keeps root policy scores to recover the final selected move
  without saving a move list or running another root inference.
- Game transitions and legality are exact. The evaluator supplies a
  deterministic policy and a scalar value from the player-to-move's
  perspective. Larger policy scores are better for that player.
- Turns alternate after every move, including passes. Pass is an explicit
  legal action. Terminal states are absorbing; their exact game result
  overrides learned values. Terminal and heuristic values use the same scale.
- Ties use the smaller action index for policy ranking and the first root
  rank for backed-up scores. Hidden randomness and training-mode dropout
  must be disabled in an evaluator.
- Ordinary learned activations are not guaranteed board storage. A future
  pipeline implementation must explicitly preserve/transport the required
  game state. That storage is not assumed to be free.

A short branch repeats its last ranked legal child until it fills its assigned
slots. A terminal branch repeats its terminal state. Duplicating equal children
does not change a min/max result and keeps ancestry implicit in slot positions.
It does waste capacity: a full queue does not imply F distinct boards. Fixed
branching should be tuned on positions actually encountered during play.

For Go, full positional superko requires history in addition to the visible
board. The existing software Go rules retain such history. A future adapter
must include that cost or explicitly choose another ruleset; a small current-
board encoding alone cannot enforce full superko. The runnable reference
currently uses Reversi, whose rules need no game-history queue.

## Phase 1: fill the queue

Start with the root. At depth j:

1. Evaluate each nonterminal parent once.
2. Rank its legal moves and emit its top `bj` children, padding if necessary.
3. Consume and discard that parent as its children replace it in the frontier.

Children of each parent stay contiguous. The final slot order is lexicographic
in policy ranks, with the deepest choice varying fastest. For branching (2, 2):

```text
slot 0: root rank 0, reply rank 0
slot 1: root rank 0, reply rank 1
slot 2: root rank 1, reply rank 0
slot 3: root rank 1, reply rank 1
```

These ranks describe the schedule; the search does not save a path of actual
moves. Shared prefixes are evaluated once during fill. Python batches
predictions for a level and uses transient rule-generation data; this is not
a claim that the batch interface itself is a hardware memory implementation.

## Phase 2: search with the populated frontier

For R rounds, evaluate each nonterminal frontier board, choose its highest-
ranked legal move, and replace that slot with the resulting board. Slots never
change ownership. Terminal slots circulate unchanged. No parent restoration or
undo is needed because the first version follows only one continuation.

After those rounds, evaluate the current boards. A policy/value prediction
made before a move is not the value prediction of the board after that move,
so the final value pass is mandatory in this interface, even when R is zero.
Convert each score into the root player's perspective.

Reduce adjacent slot groups from the deepest fill level upward. Use min for
an opponent node and max for a root-player node. Keep one score per root rank,
then choose its maximum. Reconstruct that rank's actual root action from the
original board and its cached policy scores. Rollout depths do not change the
min/max operators in the original fill tree.

The current code batches these score reductions after evaluation. Its
contiguous groups also permit streaming reduction later; no ancestor moves or
boards are needed for backup.

## Runtime model

`PipelineTiming` uses **integer game ticks (GT)**. At 20 TPS:

- 1 GT = 0.05 seconds; 1 redstone tick (RT) = 2 GT.
- `latency_gt=L`: first input to its complete policy/value prediction.
- `initiation_interval_gt=I`: minimum interval between independent inputs;
  default 5 GT, or 4 inputs/second.
- `feedback_delay_gt=H`: selection, exact move application and return overhead.
- `reduction_delay_gt=A`: final score-reduction/readout overhead.

Supply L and H for the complete intended processing chain. In particular,
policy-output alignment, legal-move ranking and state updates are not silently
free hardware. Defaults H=0 and A=0 omit those costs; they are not measurements.
Changing the network changes L. Python execution time is unrelated to this
estimate.

For fill level j, let P be its parent slots and Q=P*bj its child slots. The
reference budget queries a parent policy once, then serializes each parent's
child group at interval I. Parent requests may be spaced bj*I apart to sustain
that output schedule. Each level is a separate wave:

```text
fill_wave_j = L + (Q - 1)*I + H
T_fill      = sum(fill_wave_j)
```

This deliberately includes warm-up and does not assume an already occupied
model during fill. It is a level-synchronous service budget with serialized
fanout, not a proof that the corresponding wiring fits a particular layout.

For the circulating phase:

```text
loop_slots       = max(C, ceil((L + H) / I))
loop_period      = loop_slots * I
T_rollout        = R * loop_period
T_final_value    = L + (F - 1)*I
T_total          = T_fill + T_rollout + T_final_value + A
steady_utilization = F / loop_slots
positions_per_second = 20*F / loop_period
```

Thus full steady throughput requires F=loop_slots. A smaller frontier leaves
bubbles. A dependent move in a slot takes a complete loop, not just I ticks.
A larger declared capacity may require a longer loop. These are logical
storage/service parameters; no additional physical delay-line design is
provided here. The final value wave accounts for draining the pipeline.

The nonterminal model-request budget is:

```text
sum(parent_slots_per_fill_level) + (R + 1)*F
```

Actual software requests skip terminal states, but timing keeps their reserved
slots. Estimates are conditional on the configured model latency and rules
costs, and use the full nonterminal schedule. Search statistics report the
actual evaluated-position counts separately.

For an illustrative 40-second model (L=800 GT), I=5 GT, branching (4,4,10),
R=4 and C=160, with H=A=0:

| Component | Time |
| --- | ---: |
| Fill 4, then 16, then 160 slots | 164.25 s |
| Four rollout rounds | 160 s |
| Final value wave | 79.75 s |
| Total | **404 s = 4,040 RT** |

The planned count is 821 model requests. The circulating phase sustains four
requests per second. This is a hypothetical timing example, not a measured
Reversi network or a playing-strength result.

## Run or integrate

From the repository root:

```sh
# Exact 4x4 Reversi rules, with an explicitly untrained heuristic policy/value.
uv run --project neural mcnn-search --size 4 --branching 4 2 --rollout-depth 2 --latency-rt 400

# Timing only; does not construct a game or run a model.
uv run --project neural mcnn-search --estimate-only --branching 4 4 10 --rollout-depth 4 --queue-capacity 160 --latency-rt 400

# Include half-RT cadence and additional processing costs in exact GT units.
uv run --project neural mcnn-search --estimate-only --branching 4 4 --rollout-depth 2 --latency-gt 800 --interval-gt 5 --feedback-gt 10 --reduction-gt 20
```

`python -m mcnn_neural.search.cli` is equivalent to `mcnn-search`.
The JSON report includes all timing components, occupancy, planned requests,
and (unless estimate-only) the actual demo search result and request counts.

```python
from mcnn_neural.search import PipelineTiming, SearchConfig, estimate_runtime, search
from mcnn_neural.search.reversi import Reversi, ReversiHeuristic

config = SearchConfig(branching=(4, 2), rollout_depth=2, queue_capacity=8)
game = Reversi(6)
result = search(game, ReversiHeuristic(game), game.initial(), config)
runtime = estimate_runtime(config, PipelineTiming.from_redstone_ticks(400))
```

Replace `ReversiHeuristic` with an evaluator implementing
`evaluate(states) -> sequence[Evaluation(policy, value)]`. The heuristic is a
runnable integration example, not a neural checkpoint or a strong bot. The
rules adapter supports 4x4 and 6x6 (and other even sizes); features are two
binary planes relative to the player to move. No files or model artifacts are
written by the search CLI.

## Later: branching below each frontier slot

A future extension can replace the top-one tail with a small depth-first
search. Regenerate policy-ranked child moves when revisiting a parent instead
of storing a move list. That still needs the frontier seed/appropriate ancestor
state, a branch cursor and partial min/max scores: a single overwritten board
cannot reconstruct an irreversible earlier position. Measure that storage and
control overhead explicitly. The current implementation has no per-leaf
queue or DFS stack and makes no strength claim that greater rollout depth
must help.

## Trained 4x4 Reversi comparison

[Retained models and measurements](experiments/reversi4/README.md) compare five
integer binary policy/value checkpoints in one-shot and fixed-frontier modes.
`RawPolicyValue` provides exact integer affine/step inference with a decoded
raw value head, strict 0/1 input checks and optional software-only caching.
`mcnn-search --checkpoint PATH` runs a learned checkpoint and derives a
conditional model-core timing estimate unless an explicit latency overrides it.
The timing helper is calibrated to the existing 8→8→8 debug schedule; it is
not a measured complete game-playing circuit.

## Trained 5×5 Go comparison

[Go models and measurements](experiments/go5/pipeline/README.md) extend the
same experiment to mover-relative binary inputs, exact software rules and
a raw value head. Search gives mixed results and no consistent advantage
against KataGo. Exact positional superko retains per-slot position history;
its hardware storage and the controller remain outside the timing estimate.

## Larger Reversi pilots

[6×6 and 8×8 experiments](experiments/reversi/README.md) compare linear, shallow
and deeper integer binary models with both a separate value head and calibrated
max-legal-Q leaves. Use `--leaf-value qmax` only for checkpoints explicitly
trained with Q calibration metadata. Exact small-endgame results are reported
separately from approximate midgame teacher agreement.

The [6×6 refinement](experiments/reversi/6x6/refinement/README.md) retains the
observed pooled game score with a 64-feature symmetry-tied model, half the
weights and 30% less core search time. New research stages run through the
aggregate memory-limited launcher; the user ceiling is 16 GB.
