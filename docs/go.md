# 7x7 Go

The retained Go model is a direct policy. One exact Minecraft-network pass
maps the current board to all 49 placements plus pass:

```text
2 x 7 x 7 board bits, padded from 98 to 104
  -> 64 -> 64 -> 56 physical outputs
  -> first 50 outputs are 49 points plus pass
```

Plane zero contains stones belonging to the player to move and plane one
contains opponent stones. The network does not evaluate candidate successor
boards. Its output is computed once per turn, after which the game controller
mechanically masks occupied points, suicide, superko, and other illegal moves.
This is equivalent to the legality circuitry expected outside the network.

Every layer uses the streamed circuit in
[`minecraft_network.md`](minecraft_network.md): ternary weights, integer
activations in `[0, 15]`, eight-neuron cells, and wrapping one-directional
barrel shifting. Shift depths `12, 7, 7` connect the full 104, 64, and 64 input
widths. The projected model has 7,507 active ternary connections and a maximum
signal of 390, below the physical accumulator limit of 693.

Training reconstructs 1,241 parent positions from the existing grouped KataGo
successor corpus and converts each group into one masked 50-way soft policy
target. Complete games are held out for validation, and D4 transforms augment
the training split. Optimization anneals from relaxed weights and activations
to the exact circuit.

The retained checkpoint is `artifacts/go7x7/policy/model.pt`. On 190 held-out
positions it has 9.72 points mean move regret; 51.1% of selected moves are
within three points of the best labeled move. This is a compact playable
baseline, not a strong Go engine.

The hardware timing estimate is 2,232 redstone ticks, or 223.2 seconds, from a
preloaded board to all 50 outputs. There is no 50-candidate multiplier because
all moves are emitted by the same pass.

## Commands

```bash
uv run python -m scripts.go.train_policy
uv run python -m scripts.play
```

The training summary and history are retained beside the checkpoint as
`training.json` and `history.json`.
