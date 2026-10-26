# Connect Four

The retained Connect Four model is a direct seven-action policy:

```text
2 x 7 x 7 board bits, padded from 98 to 104
  -> 64 -> 64 -> 8 physical outputs
  -> first 7 outputs are column scores
```

Plane zero contains stones belonging to the player to move and plane one
contains opponent stones. Tensor row zero is padding for the six-row board.
One exact network pass emits all column scores; the controller only masks full
columns. There is no tactical override, search, candidate evaluation, or
second network call.

Every layer uses the streamed circuit in
[`minecraft_network.md`](minecraft_network.md): ternary weights, integer
activations in `[0, 15]`, eight-neuron cells, and wrapping one-directional
barrel shifting. Shift depths `12, 7, 7` make all three layers dense. The
projected model has 6,126 active ternary connections and a maximum signal of
420, below the physical accumulator limit of 693.

The policy is trained from the exact seven-column solver values in the retained
150,000-position corpus. Soft targets preserve alternatives with similar value,
and random horizontal reflection augments every epoch. Checkpoint selection
uses the disjoint 10,000-position test corpus.

The retained checkpoint is `artifacts/connect4/policy/model.pt`. On the
disjoint corpus it chooses an exactly optimal move 53.45% of the time, preserves
the solver outcome 78.79% of the time, and has mean solver regret 3.67. The
closely matching train metrics show no meaningful train/test gap in this run.

The hardware timing estimate is 2,232 redstone ticks, or 223.2 seconds, from a
preloaded board to all seven scores. The software app executes the same exact
integer model immediately.

## Commands

```bash
uv run python -m scripts.connect4.train_policy
uv run python -m scripts.play
```

The training summary and history are retained beside the checkpoint as
`training.json` and `history.json`.
