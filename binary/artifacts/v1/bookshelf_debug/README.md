# Full-i32 bookshelf circuit acceptance test

Paste `network.schem` preserving block entities and orientation. The origin is
`(0,0,0)`; all coordinates below are relative to it. This is the complete circuit,
not a ROM requiring the ternary hardware.

| Interface | Coordinates |
|---|---|
| Input control blocks: x, y, distractor | `(0,-3,2)`, `(2,-3,2)`, `(4,-3,2)` |
| Output signs 0, 1, 2, 3: wire taps | `(25,1,-1)`, `(26,2,-1)`, `(27,3,-1)`, `(28,4,-1)` |

Power each input control block for 1; leave it unpowered for 0. After settling,
read the four final signal strengths in sign order:

| x | y | distractor | Output 0 | Output 1 | Output 2 | Output 3 |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 or 1 | 0 | 7 | 1 | 0 |
| 0 | 1 | 0 or 1 | 8 | 7 | 1 | 0 |
| 1 | 0 | 0 or 1 | 4 | 7 | 1 | 0 |
| 1 | 1 | 0 or 1 | 0 | 7 | 1 | 0 |

The 3 → 10 → 4 network exercises:

- All first-layer weights active. The eight large-weight gate rows have
  compensated starting constants 32 or 45; the two constant-true rows use 49 and 46.
- Even and odd row polarity, weights of +/-2,147,483,632, and stored strengths
  exactly 2,147,483,647 (`last_interacted_slot=2147483646`).
- Weights of +/-16,777,217, which float32 cannot represent exactly.
- Active zero-strength sources (`last_interacted_slot=-1`).
- Paired hidden gates at both magnitudes; the distractor changes some raw
  residuals by one but must not change the logic.
- Final compensated bias constants exactly 2,147,483,647.
- Large-value cancellations producing exactly 7, 1 and 0.

The ten logical hidden outputs are `[A,A,B,B,A,A,B,B,1,1]`, where
`A = x AND NOT y` and `B = NOT x AND y`. Hidden output taps are
`(5+i,1+i,-1)` for zero-based row i. Their physical signal strength is 0 or 15.

`truth-table.csv` contains all eight inputs. `traces.json` records every logical
preactivation and the inferred physical accumulator after each subtraction.
`network.manifest.json` gives all constant strengths and bias/output coordinates.
Tensor inference, standalone Python integer inference, and the monotone
subtraction evaluator agree exhaustively. Actual redstone behavior remains the
purpose of this in-game acceptance test. Do not insert or remove books from the
programmed shelves.

Regenerate from `binary/`:

```bash
uv run python -m scripts.build_bookshelf_debug
```
