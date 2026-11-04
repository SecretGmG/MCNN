# Hardware Validation ROM

Generate the retained hardware artifacts with:

```bash
uv run python -m scripts.build_debug_roms
```

The command writes:

- `high_signal_barrels.schem`: every signal strength `0..1387`
- `validation_rom.schem`: the canonical sparse integration test
- `validation_rom.json`: exact weights, event stream, timing, and traces
- `three_slice_single_layer_debug.schem` and `.json`: dense one-layer shifter
  probe
- `three_slice_two_layer_debug.schem` and `.json`: dense three-slice handoff
  probe
- `three_slice_sparse_debug.schem` and `.json`: sparse layers with different
  activation ranges
- `three_slice_four_layer_debug.schem` and `.json`: four sparse layers ending
  in the lowest physical output slice
- `three_slice_final_handoff_debug.schem` and `.json`: walking-one isolation
  test for the final handoff
- `three_slice_padded_handoff_debug.schem` and `.json`: the same handoff test
  with an additional unreachable layer-three threshold
- `single_slice_binary_activation_debug.schem` and `.json`: intentionally
  unpadded binary activation for testing the control-path fix
- `single_slice_multilayer_binary_debug.schem` and `.json`: three consecutive
  unpadded binary layers over one physical slice
- `two_slice_extremes_debug.schem` and `.json`: dense/full-hex, one-cycle
  binary, and intermediate-width ternary layers over two slices

Stand on the uppermost output comparator and paste `validation_rom.schem` with
air. The schematic includes one top air layer and one trailing air column so a
previous ROM of a different size is cleared.

## Network

The fixture uses three four-neuron slices and three sparse weight layers:

```text
12 -> 12 -> 12 -> 12
```

| Layer | Input phase | Weight cycles | Dense cycles | Output range |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 8 | 13 | `0..2` |
| 2 | 1 | 6 | 13 | `0..2` |
| 3 | 1 | 7 | 13 | `0..3` |

Layer 1 receives externally loaded values at phase three. Later layers receive
values from the activation handoff and start at phase one.

Each physical slice has a different activation curve:

```text
layer 1  [0,1]   [0,2]   [0,3]
layer 2  [0,2]   [0,3]   [0,4]
layer 3  [0,1,3] [0,2,5] [0,3,7]
```

The complete ROM takes `248 RT`.

## Primary Test

```text
input    1,2,3,4,5,6,7,8,9,10,11,12
layer 1  0,1,2,0,1,2,0,1,2,0,1,2
layer 2  2,0,1,2,0,1,2,0,1,2,0,1
layer 3  0,1,2,3,0,1,2,3,0,1,2,3
```

The JSON manifest also contains traces for all-zero, descending, and all-15
inputs. Every stage records its signed sums, buffers after bias, and outputs.

## Three-Slice Single-Layer Probe

This dense `12 -> 12` ROM uses all 13 shifter cycles and the complete output
range `0..15`. It implements the permutation:

```text
logical output source: 11,10,9,8 | 7,6,5,4 | 3,2,1,0
```

Twelve cycles each contain exactly one positive weight; cycle 10 is unused.
The first-layer phase is three cycles. Every input is used once, and each
weight avoids the bubble position for its output neuron. Biases are zero and
all slices use boundaries `0..14`, so the selected input is copied exactly.
Useful tests include:

```text
input   1,2,3,4 | 5,6,7,8 | 9,10,11,12
output 12,11,10,9 | 8,7,6,5 | 4,3,2,1

input   F,F,F,F | F,F,F,F | F,F,F,F
output  F,F,F,F | F,F,F,F | F,F,F,F
```

The JSON manifest additionally contains upper-, middle-, and lower-slice
one-hot tests, the complete source schedule, packed lane bytes, and expected
buffer values. The ROM takes `232 RT`.

## Three-Slice Two-Layer Probe

This `12 -> 12 -> 12` ROM uses two distinct dense permutations. Layer one uses
the externally loaded phase three; layer two specifically tests the phase-one
activation handoff. Threshold zero is zero and the fourteen later thresholds
are `1..14`, so both layers copy their selected input exactly.

Enter and read values in physical top-to-bottom slice order:

```text
input         [1,2,3,4]    [5,6,7,8]   [9,10,11,12]
after layer 1 [12,11,10,9] [8,7,6,5]   [4,3,2,1]
final output  [5,7,1,3]    [2,4,9,11]  [10,12,6,8]
```

The final result distinguishes all twelve sources, while the intermediate
result checks the first-layer phase independently. The complete ROM takes
`464 RT`.

## Sparse Two-Layer Probe

This `12 -> 12 -> 12` network uses only four weight cycles in layer one and
five in layer two. Layer one has output range `0..3` and copies one reachable
source per neuron. Layer two has output range `0..5` and adds two reachable
sources per neuron. Threshold zero is zero in both layers; later thresholds
are `1,2` and `1,2,3,4`, respectively.

Enter and read values in physical order:

```text
input         [0,1,2,3] [3,2,1,0] [1,3,0,2]
after layer 1 [0,0,3,3] [0,3,3,3] [0,3,3,3]
final output  [5,3,3,5] [5,0,3,5] [5,3,3,5]
```

The ROM takes `152 RT`, compared with `464 RT` for the dense two-layer probe.

## Four-Layer Compression Probe

This is the next full handoff test:

```text
12 -> 12 -> 12 -> 12 -> 4 useful outputs
```

All four layers remain physically twelve neurons wide. They use `4,5,3,4`
weight cycles and output ranges `0..3`, `0..4`, `0..2`, and `0..4`. The last
layer forces the upper two physical slices to zero and places its four useful
outputs in the lowest slice. This validates three consecutive phase-one
handoffs, different sparse widths, changing activation lengths, and physical
output compression in one ROM.

Enter and read values in physical top-to-bottom slice order:

```text
input    [0,1,2,3] [3,2,1,0] [1,3,0,2]
layer 1  [0,1,2,3] [3,2,1,0] [1,2,3,0]
layer 2  [4,3,2,1] [0,1,2,3] [4,0,2,1]
layer 3  [2,1,0,2] [1,0,2,1] [0,2,1,2]
layer 4  [0,0,0,0] [0,0,0,0] [1,2,3,4]
```

The JSON manifest includes signed sums and post-bias buffer values for every
stage. The complete ROM takes `264 RT` including the final handoff.

## Final-Handoff Walking-One Probe

This ROM keeps the first three layers and their expected values identical to
the four-layer compression probe. Its final physical `12 -> 12` layer uses
four positive-only markers in the lowest slice:

```text
cycle    0    1    2    3
byte    08   04   02   01
P bits 1000 0100 0010 0001
```

The lowest-slice accumulator should progress as follows:

```text
cycle 0  [1,0,0,0]
cycle 1  [1,1,0,0]
cycle 2  [1,1,2,0]
cycle 3  [1,1,2,2]
```

Biases are zero, there are no negative weights, and the activation range is
`0..2`. The expected final physical output is therefore:

```text
[0,0,0,0] [0,0,0,0] [1,1,2,2]
```

The ROM takes `248 RT`. Its JSON manifest contains the exact encoded buffer
value expected after every final-layer cycle.

## Padded-Handoff Control

This control ROM is identical to the final-handoff walking-one probe except
for layer 3. Its activation boundaries change from:

```text
[0,1] -> [0,1,512]
```

The added subtraction is `511`. Layer-3 residuals are at most two, so the new
boundary is unreachable and every numerical output remains unchanged. It adds
exactly one 8-RT threshold event, extending layer-3 activation from `16 RT` to
`24 RT`. The final expected output remains:

```text
[0,0,0,0] [0,0,0,0] [1,1,2,2]
```

If this ROM works while the unpadded probe returns zero, the hardware control
path requires a minimum activation duration before `ACTIVATION_END`. The ROM
takes `256 RT` including the final handoff.

## Binary Activation Race Probe

This intentionally unsafe single-slice network is a dense binary identity:

```text
4 -> 4
weight bytes  00 00 00 00 0F
biases        0  0  0  0
output range  0..1
```

It has only threshold 0, the four biases. Consequently `ACTIVATION_END` starts
just `8 RT` after `ACTIVATION_START`, rather than the diagnosed safe minimum of
`24 RT`. This compact ROM is intended for implementing and testing a hardware
fix; it must remain unpadded in software.

Useful physical input/output pairs are:

```text
input  [0,F,0,F]  -> expected [0,1,0,1]
input  [F,0,F,0]  -> expected [1,0,1,0]
input  [0,0,0,0]  -> expected [0,0,0,0]
input  [F,F,F,F]  -> expected [1,1,1,1]
```

The complete ROM takes `56 RT`: `40 RT` of dense accumulation, `8 RT` of
binary activation, and the `8 RT` activation-end handoff.

## Multilayer Binary Probe

This one-slice network tests the hardware fix across two consecutive binary
handoffs:

```text
4 -> 4 -> 4 -> 4
```

Every layer uses five dense weight cycles, only threshold 0, and an unpadded
`8 RT` activation window. Layer 1 binarizes the input. Layer 2 computes
`[x1, not x2, x3, not x0]`. Layer 3 computes
`[y0 or y1, y1 and y2, nor(y2,y3), y3]`.

Useful physical traces are:

```text
input       [0,F,0,F]
layer 1     [0,1,0,1]
layer 2     [1,1,1,1]
layer 3     [1,1,0,1]

input       [F,0,F,0]
layer 1     [1,0,1,0]
layer 2     [0,0,0,0]
layer 3     [0,0,1,0]
```

The ROM takes `168 RT`, including the final handoff.

## Two-Slice Extremes Probe

This full-width `8 -> 8 -> 8 -> 8` network exercises three distinct layers:

| Layer | Weight cycles | Activation | Additional purpose |
| ---: | ---: | ---: | --- |
| 1 | 9, dense | `0..15` | all-positive/all-negative rows and biases `+120..-135` |
| 2 | 1 | `0..1` | shortest diagonal and binary handoff |
| 3 | 5 | `0..2` | intermediate diagonal and ternary handoff |

Use an all-`F` physical input. Read each intermediate result in physical
top-to-bottom slice order:

```text
input    [F,F,F,F] [F,F,F,F]
layer 1  [0,2,4,E] [1,3,5,F]
layer 2  [1,1,1,1] [0,0,0,0]
layer 3  [0,2,1,1] [1,0,2,2]
```

Layer 1 uses every dense connection. Its first four logical neurons sum eight
positive inputs and subtract large positive biases; its final four sum eight
negative inputs and subtract large negative biases. Layer 2 contains a single
weight cycle with alternating signs. Layer 3 has nonzero weights in every
cycle through cycle four, ensuring the exporter cannot trim its intermediate
five-cycle diagonal.

The JSON manifest includes logical and physical traces, signed sums, buffers
after bias, source schedules, and packed bytes for every layer. The ROM takes
`288 RT`, including the final handoff.
