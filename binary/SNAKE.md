# Parallel binary snake for Java 1.21.8

The default dense binary exporter lays out every weight matrix as a single vertical bookshelf wall. The first wall computes towards −X, the next towards +X and so on. Each turn moves the circuit along +Z. Choose one of two layouts. Fast is the default and starts the next wall from the bottom output. Slow saves two blocks of depth per turn with an observer and bulb handoff.

**Screen builds now face south.** A full paste is required to change orientation or handoff. The previous east-facing 73 RT Fast build can take a matching `--facing east` patch. The button fixture below keeps its original origin.

## Try the three-wall build

The supplied `snake8_fast.schem` repeats the eight-neuron folded debug fixture three times. Use an empty volume with block updates disabled for the paste. Preserve block entities, keep the schematic unrotated and keep all chunks ticking. With the lever off the clock holds all physical inputs at zero. The input bulbs start lit. The transport bulbs start dark.

1. Turn on the lever at local (14, −9, 6). The eight north-facing buttons toggle their bulbs. A dark data bulb encodes 1.
2. From the initial state press only input 0 at (1, −10, −2). The first wall should show **10001010**, the second **10101010** and the third **10101010**. Read each string from the lowest comparator up. The final comparators alternate X = −1 and −2 at Z = 28. Allow about eight seconds for the whole change to travel from the button.
3. Press it again to clear. Switching off the lever sends a zero sweep through the pipeline. Wait for it to drain before editing the machine.

The slow demo ends at Z = 24. The adjacent JSON manifest records the origin, switch, buttons, taps, terminal bulbs, readout and timing for each build. Add the WorldEdit paste position to any local coordinate. The minimum corner is recorded separately as `paste_offset`.

For the [12×12 classifier](../letters/README.md#pasting-and-swapping-weights), look north. The south-facing reference is a reflection across the X/Z diagonal. For the 144-input build the coordinate transform is (x, y, z) → (z − 19, y − 16, x − 156). The compiler transforms directional properties and reverses the pixel columns in the first matrix. The run lever is at (−13, −25, −6). The first editable pixel is at (−36, 13, −9). Read 0 through F from bottom to top. Leave both sides of the blackstone walls clear.


## Export from MCNN

Use the MCNN Python environment with the local neural, binary, shared and ternary packages available. From the repository root run the following commands.

```sh
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_fast.schem --screen
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_slow.schem --screen --slow
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_fast_weights.schem --screen --weights-only
```

For a classifier with a screen, use `mcnn-letters export`. The generic `mcnn-network-export` command uses bare inputs unless given `--input-guard` or `--with-input-screen`. All three commands select fast by default. Pass `--fast` explicitly or choose `--slow` for the compact build. Use the same flag for the matching weights file.

The direct snake Python entry point is `mcnn_neural.snake.export_snake(network, output, screen=False, variant="fast", weights_only=False)`. Use `variant="slow"` for the compact turn. It writes a schematic and manifest. The default input is a button bank. A screen requires image metadata in [rows, columns] order. Input and hidden widths must be positive multiples of four. The final layer accepts any positive width. Use integer binary affine stages, single-threshold hidden activations and either one or fifteen thresholds per final row. The regular ±15 weight range works with either physical polarity, subject to source and bias capacity. The compiler checks representability after column permutations and polarity changes.

Shelf-only patches contain the constants as well as the weights. Use `//paste -a` only at the original anchor, with the same geometry, screen option, orientation, handoff and output encoding. The earlier west-facing snake requires a complete replacement. Stop the clock and drain the machine first. Patch coordinates and offsets were checked. A live swap to different weights was not tested. A paste that suppresses updates can leave old comparator values cached. Use the complete schematic for a known initial state.

## Why the timing works

The two rail sums now travel in the same direction. Each processes half of the columns. Let E and O be the sums of the gated even and odd shelf costs and S and T the two programmed source values. The side operand S − E always has enough headroom. The merge computes

```
max(0, max(0, T − O) − (S − E)) = max(0, bias + dot(weights, bits))
```

The compiler folds the first threshold into the bias. A zero rear operand is safe because the side operand cannot go negative. Each hidden output starts low so observers transfer transitions to initially dark bulbs. For a hidden row that would start high, the exporter complements the binary test and adjusts the next matrix to preserve its scores. The screen uses the same principle to compensate for its inverse input.

The 5-game-tick sampler feeds a repeater before branching. Both clock buses run in the same direction. The rear bank trails by 4 redstone ticks (RT) to account for the cross-wall merge. For physical input i in a wall of width w the relative launch phase is `floor((w − 1 − i) / 2) + 4 × (i mod 2)` RT. The earliest phase is zero. Each new row above the bottom adds 1 RT.

The compiler mirrors the next wall and permutes its weights to follow the selected wiring. Each route combines a horizontal run and a vertical drop, then a bulb, reader and torch. Lane lengths compensate for the sender's row time and the next bank's launch phase. No second sampling clock is needed.

## Slow · compact observer turn

Slow sends the highest rows to the earliest input pair. Its weights absorb the adjacent-pair swap [1, 0, 3, 2, …]. Alternating observers and bulbs shorten the drop on the parity clear of powered supports. This avoids trapdoors and fits a 9-block pitch. For n hidden outputs the turn takes **3n/2 + 4 RT** to the first receiving standing torch. Add 1 RT to reach the wall input. One RT equals two game ticks (GT).

## Fast · rail turn

Fast uses an 11-block pitch. The bottom output drives the first timed input, physical lane 126 for a 128-way turn. An iron trapdoor beside a straight blackstone wall adds a third arm. The post change travels down the wall within the same game tick. Trapdoors click.

### Reading the wiring

- **Rows 0–39** use an observer fan. Row 0 climbs 32 blocks and returns down the inside. Its top observer ignores the adjacent pickup that would toggle a bulb. The short runs bend at two adjacent heights.
- **Rows 40–113** cross on rails. The booster columns repeat every ten blocks. The remaining delay sits at the end of each run, leaving a continuous band of 54 adjacent channels with the same 14 RT vertical delay.
- **Rows 114–127** need faster transport. A full span uses 15 dust, one conductive block, nine powered rails and an observer. Boosters line up every 26 blocks. Solid supports separate adjacent dust lines and glass under the first pair prevents them from powering the rails below. The two planes alternate so each column clears the earlier drops.
- **Every receiver pair** has the same 3 RT front and 4 RT rear circuit. Both use a dark bulb, comparators through solids and a torch. No individual repeater settings are needed.

| Output row | Physical input | Path to drop | Drop | Receiver | Arrival | Input phase |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 126 | 35 | 35 | 3 | 73 | 0 |
| 126 | 0 | 6 | 1 | 3 | 136 | 63 |
| 127 | 1 | 8 | 1 | 4 | 140 | 67 |

Times are in redstone ticks from the bottom sender comparator. Each lane satisfies `row + path + drop + receiver = 73 + phase`. The top row reaches the final slot exactly at its deadline. Changing the transport technology could still lower that deadline.

### Scaling

For a supported hidden width n ≥ 16, the turn takes **H(n) = n/2 + 5 + floor((n−2)/26) RT** to the first receiving standing torch. The small cases H(4), H(8) and H(12) take 8, 9 and 12 RT. The last row starts at n−1, uses 4 RT plus one per booster to cross, then 1 RT to drop and 4 RT for the receiver. Subtracting its phase n/2 + 3 gives H(n).

H(n) grows as **7n/13 + O(1)**. With the same row and phase schedule, even instantaneous wiring needs n/2 − O(1) because the final row is produced at n−1 and the last available input starts only n/2 + 3 RT after phase zero. The new leading coefficient is 7.7% above that timing bound. This does not prove a global optimum.

For layer widths n₀ → … → nₗ, add nᵢ/2 + 6 RT for each arithmetic wall with input width nᵢ, H(nⱼ) + 1 for each hidden width nⱼ, then the final row index and 16 RT for analog decoding if used. Each additional equal-width hidden wall and turn costs **27n/26 + O(1) RT**. An L-wall width-n stack uses Θ(Ln) latency and Θ(Ln²) blocks. The sampler accepts one properly phased frame every 5 game ticks, subject to server tick rate.

## Measurements

The 12×12 hexadecimal classifier has shape 144 → 128 → 16. Dimensions are X × Y × Z including screen and guard. Latency starts at the first scheduled input torch and ends at the last analog output F.

| Build | Wall pitch | Size | Non-air | Handoff delay | Latency to F |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 11 | 39 × 139 × 161 | 195,695 | 73 RT | 506 GT, 25.3 s |
| Slow | 9 | 37 × 139 × 162 | 193,776 | 196 RT | 752 GT, 37.6 s |

The 144 → 128 → 16 classifier takes 78 + 74 + 70 + 15 + 16 = **253 RT**, or 506 game ticks from the first scheduled input torch to F. In the previous east-facing timing test, the upper-left edit took 514 game ticks in both directions. Its input torch launches at phase 66 RT. The measured 374 GT from that torch to F plus 132 GT gives 506 GT. The build uses 195,695 blocks in the same 39 × 139 × 161 volume.

In the previous vanilla Java 1.21.8 tests, six patterns matched all 96 scores and 864 screen bulbs. The 128-channel transport test matched 11,652 transitions at both the bulbs and the receiving torches over 1,100 sampled ticks. Using dust on all the long runs took 52.36 ms per tick in the instrumented 1,190-tick sprint. Limiting dust to the last 14 rows reduced that to 32.74 ms. These single-core measurements include instrumentation and placement. They do not predict TPS on a public server.

Slow takes 78 + 197 + 70 + 15 + 16 = **376 RT**. The earlier upper-left edit took 760 GT in both directions. Pixel delay varies with position and clock phase. All seconds assume 20 TPS. The sustained frame period is 5 GT for phase-aligned data. Manual edits can produce intermediate frames.

### Checks and scope

The south-facing Fast and Slow exports were checked in vanilla Java 1.21.8 with F, 1 and blank. All 16 signal strengths matched the integer model and all 128 hidden outputs reached their intended receivers on each pattern. The 144 input bulbs also matched the drawings. The latency figures come from the unchanged timing plan and earlier measurements. These checks used settled signals in a separate test world. ORE placement and live patching were not tested in this revision.

Earlier hardware checks

- The full schematics were decoded into strict structure placements with block entities preserved in a separate vanilla Java 1.21.8 world. Test functions drove inputs and sampled signals. The machines run on ordinary redstone. No ORE test was performed.
- Both builds matched the integer evaluator on all 16 scores and 144 screen bulbs for a blank screen and five drawings. The 12 → 8 → 16 → 6 network passed 151 phase-aligned frames in each layout, covering all 16 analog strengths.
- Fast also passed 151 frames on each of the 4-, 8-, 12- and 28-wide three-wall networks. The 128-way timing test is described above.
- Run `python -m pytest neural/tests/test_snake.py` with the MCNN packages available. The tests check geometry through width 256 and decode the shelf parameters for all 256 inputs on an 8 → 4 → 12 → 3 network, with both input encodings and both layouts.

Keep the chunks loaded until all changes have propagated. Stop and drain the machine before replacing it. When reusing a running machine’s location, clear it first and allow pending ticks to finish before pasting. A missed observer pulse can leave a terminal bulb inverted. If placement updates disturbed the initial state, repaste the complete build with updates disabled.
