# Parallel binary snake for Java 1.21.8

The default dense binary exporter lays out every weight matrix as a single vertical bookshelf wall. The first wall computes towards −X, the next towards +X and so on. Each turn moves the circuit along +Z by 11 blocks and starts the next wall from the bottom output.

**Screen builds now face south.** A full paste is required to change orientation or handoff. The previous east-facing 73 RT build can take a matching `--facing east` patch. The button fixture below keeps its original origin.

## Try the three-wall build

The supplied `snake8_fast.schem` repeats the eight-neuron folded debug fixture three times. Use an empty volume with block updates disabled for the paste. Preserve block entities, keep the schematic unrotated and keep all chunks ticking. With the lever off the clock holds all physical inputs at zero. The input bulbs start lit. The transport bulbs start dark.

1. Turn on the lever at local (14, −9, 6). The eight north-facing buttons toggle their bulbs. A dark data bulb encodes 1.
2. From the initial state press only input 0 at (1, −10, −2). The first wall should show **10001010**, the second **10101010** and the third **10101010**. Read each string from the lowest comparator up. The final comparators alternate X = −1 and −2 at Z = 28. Allow about eight seconds for the whole change to travel from the button.
3. Press it again to clear. Switching off the lever sends a zero sweep through the pipeline. Wait for it to drain before editing the machine.

The adjacent JSON manifest records the origin, switch, buttons, taps, terminal bulbs, readout and timing. Add the WorldEdit paste position to any local coordinate. The minimum corner is recorded separately as `paste_offset`.

For the [12×12 classifier](../letters/README.md#pasting-and-swapping-weights), look north. The south-facing reference is a reflection across the X/Z diagonal. For the 144-input build the coordinate transform is (x, y, z) → (z − 19, y − 16, x − 156). The compiler transforms directional properties and reverses the pixel columns in the first matrix. The run lever is at (−13, −25, −6). The first editable pixel is at (−32, 13, −12). Read 0 through F from bottom to top. Leave both sides of the blackstone walls clear.


## Export from MCNN

Use the MCNN Python environment with the local neural, binary, shared and ternary packages available. From the repository root run the following commands.

```sh
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12.schem --screen
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_weights.schem --screen --weights-only
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_argmax.schem --screen --argmax
python -m mcnn_neural.snake letters/models/12x12_digits/network.json hex12_display.schem --screen --display
```

For a classifier with a screen, use `mcnn-letters export`. The generic `mcnn-network-export` command uses bare inputs unless given `--input-guard` or `--with-input-screen`.

The direct snake Python entry point is `mcnn_neural.snake.export_snake(network, output, screen=False, weights_only=False, argmax=False, display=False)`. It writes a schematic and manifest. The default input is a button bank. A screen requires image metadata in [rows, columns] order. Input and hidden widths must be positive multiples of four. The final layer accepts any positive width. Use integer binary affine stages, single-threshold hidden activations and either one or fifteen thresholds per final row. The regular ±15 weight range works with either physical polarity, subject to source and bias capacity. The compiler checks representability after column permutations and polarity changes.

Shelf-only patches contain the constants as well as the weights. Use `//paste -a` only at the original anchor, with the same geometry, screen option, orientation, handoff and output encoding. The earlier west-facing snake requires a complete replacement. Stop the clock and drain the machine first. Patch coordinates and offsets were checked. A live swap to different weights was not tested. A paste that suppresses updates can leave old comparator values cached. Use the complete schematic for a known initial state.

## Why the timing works

The two rail sums now travel in the same direction. Each processes half of the columns. Let E and O be the sums of the gated even and odd shelf costs and S and T the two programmed source values. The side operand S − E always has enough headroom. The merge computes

```
max(0, max(0, T − O) − (S − E)) = max(0, bias + dot(weights, bits))
```

The compiler folds the first threshold into the bias. A zero rear operand is safe because the side operand cannot go negative. Each hidden output starts low so observers transfer transitions to initially dark bulbs. For a hidden row that would start high, the exporter complements the binary test and adjusts the next matrix to preserve its scores. The screen uses the same principle to compensate for its inverse input.

The 5-game-tick sampler feeds a repeater before branching. Both clock buses run in the same direction. The rear bank trails by 4 redstone ticks (RT) to account for the cross-wall merge. For physical input i in a wall of width w the relative launch phase is `floor((w − 1 − i) / 2) + 4 × (i mod 2)` RT. The earliest phase is zero. Each new row above the bottom adds 1 RT.

The compiler mirrors the next wall and permutes its weights to follow the selected wiring. Each route combines a horizontal run and a vertical drop, then a bulb, reader and torch. Lane lengths compensate for the sender's row time and the next bank's launch phase. No second sampling clock is needed.

## Rail turn

The bottom output drives the first timed input, physical lane 126 for a 128-way turn. An iron trapdoor beside a straight blackstone wall adds a third arm. The post change travels down the wall within the same game tick. Trapdoors click.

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

For layer widths n₀ → … → nₗ, add nᵢ/2 + 6 RT for each arithmetic wall with input width nᵢ, H(nⱼ) + 1 for each hidden width nⱼ, then the final row index and 18 RT for analog decoding if used. Each additional equal-width hidden wall and turn costs **27n/26 + O(1) RT**. An L-wall width-n stack uses Θ(Ln) latency and Θ(Ln²) blocks. The sampler accepts one properly phased frame every 5 game ticks, subject to server tick rate.

## Argmax tower

`--argmax` works with 1 to 16 analog outputs. It adds a 6-wide winding tower in front of them and leaves the rest of the machine unchanged. `--display` includes it. The outputs settle one RT apart from the bottom up. The tower climbs at the same speed, so a frame reaches the top as one wave and the result changes in a single step.

- **Maximum.** Each row has one comparator that lifts the running maximum by a level. It writes into a solid block, whose dust on top is the next row's maximum. The row's score joins in that dust. The four sides of a small square repeat every four rows.
- **Update test.** A subtracting comparator computes score − (maximum − 1). The dust next to the maximum supplies the subtracted value. The result is positive exactly when this row holds the new maximum.
- **Index.** Every update writes strength 15 into a ladder that loses one level per row. The top strength is therefore 15 minus the distance to the last update. Shorter towers extend the ladder and the maximum to 16 rows, so row r always reads r.

The whole tower is purple concrete. Purple glass appears only where a solid block would cut a wire or join two signals. The eight lime blocks it touches belong to the output wall.

The manifest lists the `index` and `maximum` comparators. With 16 outputs both arrive 5 RT after the topmost output, in the same tick. With `--display` the maximum leaves the tower 2 RT earlier. Equal scores select the higher row. A maximum of zero means that no output fired, which separates an empty screen from class 0.

The tile was found with a SAT solver. For the delays tried it ruled out 6 × 6, 5 × 7 and fewer than 43 components per four rows. In Java 1.21.8 on Paper the 12×12 classifier matched all 16 scores, the argmax and the maximum on 11 test drawings, including a blank screen. Both outputs followed the scores on each of 2,290 sampled ticks at the 5 GT frame period. `binary/tests/test_argmax.py` simulates rippling frames for every tower height.

## Digit display

`--display` adds a hex digit and a confidence bar to the argmax tower. The panel is 15 × 16 blocks and stands on the other side of the first layer. The digit is 9 × 12 lamps with strokes two lamps thick, and the bar runs below it. The decoder sits behind the panel, above the last layer. The panel's left edge keeps one block of air to the first layer's wall, because the wall's blocks would power any dust there. The 12×12 machine becomes five blocks wider. The digit reads the right way round for every facing and number of layers. The bar always grows away from the first layer.

- **Decoder.** Two dust lines receive the index X. They lose one level per block, so position k of the first line is powered while X ≥ k. The second line runs one step ahead and is powered while X > k. The digit is where only the first one is on. Dust has no delay, so all positions decide in the same tick.
- **Columns.** A column of torches carries "digit is k" upwards from every position and inverts it at every step. Each of the seven segments has a collector wire beside the columns. A wall torch or a repeater joins the two wherever digit k uses the segment, so the truth table can be read off the machine.
- **Timing.** Repeaters at the collectors compensate the delay of the columns. All segments change in the same tick, 21 RT after the topmost output.
- **Transport.** The index and the maximum travel in lines of comparator, block, dust, block. The comparator powers its block strongly, so the dust starts at full strength, and the next comparator reads through the second block. This moves an exact signal strength four blocks per tick.
- **Confidence.** The maximum lights 0 to 15 lamps below the digit. The maximum runs back along the upper edge of the last layer and enters the panel below the first lamp, so no wire covers the bar. The bar changes 1.1 s before the digit.
- **Blank.** Digit 0 has its own column. It is on while X is zero, unless a torch reports a maximum of zero: then nothing was drawn and the display stays empty.

In Java 1.21.8 on Paper the digit, the bar and all 16 scores were right on 11 test drawings, including a blank screen. Random networks of other sizes were right as well, with every class and a blank result: 64 → 16 → 16 facing north, 64 → 32 → 10 facing east and 16 → 16 → 12 → 5 facing west. `binary/tests/test_display.py` checks that the digit changes in a single step while the outputs ripple.

### Supported sizes

Both options need the 15 thresholds of an analog output layer with 1 to 16 rows. They work with every layer size, input option, facing and number of layers.

Two properties of the 144 → 128 → 16 machine depend on its shape:

- **Depth.** The panel keeps a fixed distance to the tower. It is level with the input screen when the first layer has 16 inputs more than the last hidden one has neurons. Otherwise it stands further back or in front by the difference.
- **Side.** The outputs are at the screen end for an odd number of hidden layers. With an even number they are at the other end, and the display faces away from the screen.

## Measurements

The 12×12 hexadecimal classifier has shape 144 → 128 → 16. Dimensions are X × Y × Z including screen and guard. Latency starts at the first scheduled input torch and ends at the last analog output F.

| Wall pitch | Size | Non-air | Handoff delay | Latency to F |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 31 × 139 × 163 | 194,768 | 73 RT | 510 GT, 25.5 s |

The 144 → 128 → 16 classifier takes 78 + 74 + 70 + 15 + 18 = **255 RT**, or 510 game ticks from the first scheduled input torch to F. The final activation spends 2 RT on stepping into the width of its own wall, which saves four blocks of width. In the previous east-facing timing test, which had the 16 RT activation, the upper-left edit took 514 game ticks in both directions. Its input torch launches at phase 66 RT. The measured 374 GT from that torch to F plus 132 GT gives 506 GT.

In the previous vanilla Java 1.21.8 tests, six patterns matched all 96 scores and 864 screen bulbs. The 128-channel transport test matched 11,652 transitions at both the bulbs and the receiving torches over 1,100 sampled ticks. Using dust on all the long runs took 52.36 ms per tick in the instrumented 1,190-tick sprint. Limiting dust to the last 14 rows reduced that to 32.74 ms. These single-core measurements include instrumentation and placement. They do not predict TPS on a public server.

Pixel delay varies with position and clock phase. All seconds assume 20 TPS. The sustained frame period is 5 GT for phase-aligned data. Manual edits can produce intermediate frames.

### Checks and scope

The south-facing export was checked in vanilla Java 1.21.8 with F, 1 and blank. All 16 signal strengths matched the integer model and all 128 hidden outputs reached their intended receivers on each pattern. The 144 input bulbs also matched the drawings. The latency figures come from the unchanged timing plan and earlier measurements. These checks used settled signals in a separate test world. ORE placement and live patching were not tested in this revision.

Earlier hardware checks

- The full schematics were decoded into strict structure placements with block entities preserved in a separate vanilla Java 1.21.8 world. Test functions drove inputs and sampled signals. The machines run on ordinary redstone. No ORE test was performed.
- The build matched the integer evaluator on all 16 scores and 144 screen bulbs for a blank screen and five drawings. The 12 → 8 → 16 → 6 network passed 151 phase-aligned frames, covering all 16 analog strengths.
- It also passed 151 frames on each of the 4-, 8-, 12- and 28-wide three-wall networks. The 128-way timing test is described above.
- Run `python -m pytest neural/tests/test_snake.py` with the MCNN packages available. The tests check geometry through width 256 and decode the shelf parameters for all 256 inputs on an 8 → 4 → 12 → 3 network, with both input encodings.

WorldEdit can lose some comparators in the first paste. Paste a second time in the same place before starting the clock, which restores them. Keep the chunks loaded until all changes have propagated. Stop and drain the machine before replacing it. When reusing a running machine’s location, clear it first and allow pending ticks to finish before pasting. A missed observer pulse can leave a terminal bulb inverted. If placement updates disturbed the initial state, repaste the complete build with updates disabled.
