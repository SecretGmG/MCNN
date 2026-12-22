# 5×5 Go: one-shot versus pipeline search

Five integer binary policy/value models were trained and compared using the
same two-phase search as the [4×4 Reversi experiment](../../reversi4/README.md).
**Search did not consistently improve playing strength. None of these models
is a strong Go bot.** The one-shot 128-feature model is a reasonable checkpoint
for further work, rather than a recommended Minecraft deployment.

[Compact results](summary.json) · [Frozen selection](selection.json) ·
[Held-out move analysis](test_search.json) · [Verification](verification.json) ·
[128-feature checkpoint](models/binary128/network.json)

## Results

Search configurations were selected on 64 validation positions before testing
on 96 fresh positions, balanced by side to move. Complete games use paired
colors from the same openings: 32 games per agent against a fixed tactical
baseline, and 16 against 32-visit KataGo. Scores count draws as half a win.

| Architecture | One-shot / search seconds | Search branching + greedy depth | Tactical score, one-shot → search | KataGo score, one-shot → search |
| --- | ---: | --- | ---: | ---: |
| 52 → 28 | 8.6 / 72.1 | 4,4,2 + 2 | 48.4% → 31.3% | 25.0% → 18.8% |
| 52 → 64 → 28 | 20.9 / 145.8 | 4,4,2 + 2 | 40.6% → 62.5% | 37.5% → 25.0% |
| 52 → 96 → 28 | 26.5 / 200.7 | 8,4,2 + 2 | 37.5% → 62.5% | 37.5% → 25.0% |
| 52 → 128 → 28 | 32.1 / 277.6 | 4,4,2 + 4 | 51.6% → 50.0% | 31.3% → 31.3% |
| 52 → 128 → 128 → 28 | 55.6 / 282.7 | 4,2 + 2 | 54.7% → 46.9% | 34.4% → 18.8% |

These are **conditional model-core latency estimates**, at 20 TPS with an
initiation interval of 5 GT (4 Hz). They exclude legal-move generation, ranking,
board/history transport, feedback and the controller. No complete Go circuit
has been exported or measured in Minecraft.

Near-full frontiers of 32, 80, 96, 128 and 216 slots were also checked. Their
respective runtimes are 72.1, 218.8, 270.2, 330.6 and 573.6 seconds; they did
not establish a stronger general result. Natural loop capacities are 35, 84,
107, 129 and 223 slots. Larger capacity alone does not imply better search.

Held-out teacher-estimated point loss for the 128-feature model worsened from
1.68 to 2.91 with the selected search. Its paired estimated gain was −1.23
points, with a source-game bootstrap interval of [−2.68, −0.04]. The 64- and
96-feature models improved against the tactical baseline but not KataGo.
Samples of complete games are small and must not be read as precise ratings.
The handwritten tactical baseline scored 5/16 against the same KataGo openings.

A separate empty-board smoke test played both colors against KataGo. All
one-shot models lost both games; only the 96-feature search won one of its two
games. Thus the opening-conditioned scores above overstate how convincing a
fresh-board demo would feel. See [all initial games](initial_games.json).

Value RMSE is roughly 7.7 points for all nonlinear models on a 25-point board.
A plausible explanation for the weak search is that maximizing noisy leaf
estimates magnifies their errors. This experiment does not prove that binary
networks or pipeline search cannot work for Go. The next useful investment is
better value training and student-generated search positions, not more depth
or a larger circulating frontier alone.

## Model and game semantics

Inputs are own stones (25), opponent stones (25), previous-pass bit and one
zero pad. Encoding is relative to the mover; there is no color bit and komi is
zero. Hidden activations are binary and weights are integers in [−15,15].
The 96/128-feature and deep models reserve 52 identity rows per hidden layer
to preserve the original input. The 64-feature model learns all its features.
The output has 26 move scores (25 points plus pass), a raw value head and a
padding row. `RawPolicyValue` reads the affine outputs directly: the portable
JSON's final marker activation is not the policy/value readout. Value gain is
4 and decoded values are bounded to [−1,1], corresponding to [−25,25] points.

The exact software rules use no suicide, positional superko, two-pass ending
and raw occupied-area scoring. There is no automatic dead-stone removal.
KataGo is an approximate teacher, not an exact oracle. Analysis sends full
move histories and uses mover-relative score predictions, following the
[official analysis protocol](https://github.com/lightvector/KataGo/blob/master/docs/Analysis_Engine.md).
Every chosen move and the teacher reference move are reanalyzed after that
move at the same budget (64 visits for validation; 128 for test). Negative
estimated losses are retained, since teacher estimates are imperfect.

Search fills a fixed frontier with predetermined branching factors, then
follows only the policy's top legal move per slot for a fixed depth, evaluates
leaves and propagates minimax scores. It stores no speculative move lists.
**Exact positional superko still requires position history per slot in this
software implementation.** That storage has not been eliminated or budgeted
for hardware. This is an algorithm experiment, not a realization of the
original minimal-storage hardware goal.

## Data, training and checks

Training uses 115,998 rows: filtered inherited 100k-position data, 12k student
positions, and 4k new both-color teacher positions from 149 games. New support
receives 25% of training sample mass. Training uses phase balancing, eight
board symmetries and progressive sharpening for 12,000 steps, batch 512,
seed 20261121. Checkpoints use the old White validation set plus 64 fresh
Black validation roots. The latter labels are preserved separately in
`training_validation_*`; they are not test data.

Search validation/test roots are game-disjoint and their observable input
symmetry orbits are excluded from training. Test inputs also exclude
checkpoint-validation orbits. The audit confirms zero relevant overlap,
integer/export agreement to floating-point roundoff, representable weights
and nonnegative raw head signals. The relevant full repository suite passed
270 tests. Rules are cross-checked against the independent array Go engine.

## Reproduce

Run from the repository root, using `ternary/.venv/bin/python` and
`PYTHONPATH=binary/src:binary:shared/src:neural/src:ternary/src:letters/src`.
Use one BLAS/OpenMP thread per process. The retained teacher wrapper accepts
explicit binary/model paths; its local defaults point to the archived KataGo
1.18.1 Eigen CPU installation. Model SHA256:
`3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4`.

The retained data permits repeating training without collecting positions:

```sh
python neural/experiments/go5/pipeline/train.py --hidden 128 --carry --steps 12000 --output neural/experiments/go5/pipeline/models/binary128
python neural/experiments/go5/pipeline/calibrate.py
python neural/experiments/go5/pipeline/evaluate.py --split validation --select
python neural/experiments/go5/pipeline/evaluate.py --split test
python neural/experiments/go5/pipeline/games.py --opponent heuristic --openings 16 --output neural/experiments/go5/pipeline/test_games_heuristic.json
python neural/experiments/go5/pipeline/games.py --opponent katago --openings 8 --modes one_shot best_search --output neural/experiments/go5/pipeline/test_games_katago.json
python neural/experiments/go5/pipeline/smoke.py
python neural/experiments/go5/pipeline/audit.py
python neural/experiments/go5/pipeline/report.py
```

For the other models use `--hidden` with no values (linear), `--hidden 64`
(no carry), `--hidden 96 --carry`, or `--hidden 128 128 --carry` and the
matching output directory. Evaluation expects all five checkpoints.
`collect_roots.py`, `collect_support.py` and `balance_roots.py` retain the
collection procedure. Recollecting data or retraining creates a new experiment;
do not reuse cached choices or labels from an older one.
