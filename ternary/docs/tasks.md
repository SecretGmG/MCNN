# Trained Tasks

Both tasks execute one physical network pass. Browser inference reads the exact
projected ternary weights and integer thresholds also compiled into the ROM;
there is no floating-point browser model.

## 12x12 Digits

- Input: 144 binary pixels in row-major order.
- Hidden layer: 144 neurons, dense 145-cycle strip, outputs 0 through 3.
- Output layer: 144 physical neurons, dense 145-cycle strip, outputs 0 through
  15; the first 10 are class scores.
- Runtime: 2,480 redstone ticks, or 248.0 seconds.
- Exact MNIST accuracy: 89.9% train, 91.0% validation, 89.7% test.
- Exact MNIST test cross-entropy: 0.333.

Training uses binary 12x12 area-resampled MNIST, light shifts of at most two
pixels, and a smooth transition from clipped continuous weights to the exact
ternary/threshold forward pass. The nearly equal train and test scores indicate
capacity and quantization limits rather than memorization.

Artifacts are in `artifacts/digits_12x12/`.

## 7x7 Go

- Rules: Japanese territory scoring, 7.5 komi, no suicide, positional superko,
  and two passes to finish.
- Input: 104 binary values: 49 current-player stones, 49 opponent stones,
  previous-pass and side-to-move bits, plus four prisoner-lead thresholds.
- Hidden layers: two dense 105-cycle layers, 104 neurons each, outputs 0
  through 7.
- Output: two 4-bit scores per move for 49 board points plus pass. The
  controller compares `16 * high + low` after filtering illegal moves.
- Runtime: 2,776 redstone ticks, or 277.6 seconds per move.
- Held-out test policy cross-entropy: 2.692. Uniform legal play is 3.182.
- Mean probability assigned by KataGo to the selected move relative to its
  favorite: 36.8% on held-out games.

The curated dataset contains 14,000 positions from 291 noisy KataGo-guided
games. Noise deliberately includes positions outside optimal play. Splits are
made by complete game, and random D4 transformations are applied during
training. Top-1 agreement is recorded but is not the optimization target.

The Go model is a compact, legal, single-pass demonstration, not a strong Go
engine. Its held-out objective substantially beats uniform legal choice, but
the remaining imitation gap is visible in play.

Artifacts are in `artifacts/go_7x7/`; dataset provenance is in
`data/go_7x7.json`.
