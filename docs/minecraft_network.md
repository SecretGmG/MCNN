# Minecraft Neural Network

The Minecraft neural network is a streamed, time-multiplexed network with
ternary weights and integer activations. Layer input and output sizes are
padded to multiples of eight.

## Compute cell

One cell evaluates eight neurons. Two neurons are multiplexed spatially in the
upper and lower circuits, and four neuron states are multiplexed in time around
an eight-comparator loop. A new weight word enters every two redstone ticks, so
the loop carries four independent time slots.

Each hexadecimal weight word is decoded to four bits. The two most significant
bits control the upper circuit and the two least significant bits control the
lower circuit. Each bit pair encodes one ternary weight:

| Bits | Weight |
| --- | ---: |
| `00` | 0 |
| `10` | +1 |
| `01` | -1 |
| `11` | forbidden |

Delay lines make both bits of a weight arrive together and offset the upper
circuit by two redstone ticks relative to the lower circuit.

## Neuron operation

During accumulation, integer input activations are streamed through the
activation input while the weight ROM supplies the corresponding ternary
weights. The first loop therefore represents the signed preactivation

```text
s_j = sum_i w[j, i] * x_i,    w[j, i] in {-1, 0, +1}.
```

The physical loop stores this value using an offset, high-range comparator
signal, but software can treat it as a signed integer.

The hardware supports up to 15 activation cycles. A layer may stop after any
configured number `q` in `[1, 15]`. On cycle `r`, a programmed value `d[r]` is
subtracted from the residual. The second loop records how many resulting
residuals remain positive:

```text
residual[0] = s_j
residual[r] = residual[r - 1] - d[r]
y_j = count(residual[r] > 0 for r = 1..q)
```

Consequently, a layer's output activation is an integer in `[0, q]`. Its
subtraction values define a programmable monotone, quantized activation
function and are stored in ROM alongside the weights. The Python model stores
the equivalent cumulative thresholds `t[r] = sum(d[1:r])`, so its exact
activation is simply `count(s_j > t[r])`. Stopping early both reduces latency
and lowers the maximum magnitude presented to the next layer.

## Layers and connectivity

Outputs are stored in barrels. A downward barrel shifter, with wraparound,
streams them back as inputs to the next layer. Number the logical values from
top to bottom and then by their four temporal slots. Moving down one two-block
slice changes the logical destination by four. For an input width `n`, the
shifter visits matrix diagonals in this exact order:

```text
4, 8, 12, ..., n - 4,
1, 5,  9, ..., n - 3,
2, 6, 10, ..., n - 2,
3, 7, 11, ..., n - 1,
0
```

For diagonal `d`, input value `i` is connected to output neuron
`(i + d) mod n`. The first reachable weight is therefore four rows below the
matrix diagonal, in the next two-block slice. The unshifted diagonal `d = 0` is
the final destination, not the first.

The corrected wrap route reinserts the value one two-block neuron pair higher
than the original prototype did. Consequently, the lowest pair feeds the
topmost pair instead of skipping it. Three relay comparators lie between the
source loop's output and the receiving loop's input. The first comparator in
the receiving loop is part of that loop, not a fourth transport stage.

The colored concrete in the prototype is assembly notation, not a timing
element. In particular, the endpoint-only orange supports are retained in the
lowest and highest four-block modules and removed from interior copies. The
corrected endpoint route has the same three-RT transport delay as the ordinary
route. At the wrap it advances the temporal phase, producing the
`... n - 4, 1 ...`, `... n - 3, 2 ...` transitions above without a bubble in
the two-RT stream.

Stopping the shifter early retains a prefix of this cyclic-diagonal order. The
current Python configuration is aligned to eight-neuron modules: a
`shift_depth` of `k` retains

```text
w = 8 * (k + 1)
```

diagonals. A full dense layer is obtained when `w = n`. The wrap means there
are no exceptional boundary neurons, but a truncated layer must use the
physical order above rather than an ordinary centered or block-contiguous band.

A fixed tower of compute cells can execute networks of arbitrary depth by
repeating accumulation, 15-cycle activation, output storage, and barrel
shifting for each layer. The network architecture is therefore specified by
the padded layer sizes, the shift count of each layer, the ternary weight ROM,
and the activation-subtraction ROM.

## Exact timing

One redstone tick (RT) is two game ticks, or `0.1 s`. The timing below was
audited against the corrected `nn(3).schem` (SHA-256
`db9f188df32ea8790df19b2c92224323b92e7c26f70eb7129a7af7e91a4b5f26`).
It assumes the Java redstone delays represented by the schematic block states.

The barrel shifter has a three-RT longest data path. This includes the three
relay comparator stages on the corrected endpoint route. Its four temporal
slots remain two RT apart, so the slots of one cell reach the destination at:

```text
slot 0    slot 1    slot 2    slot 3
  3 RT      5 RT      7 RT      9 RT
```

The fourth slot is visible at absolute time `t = 9 RT` because the whole stream
has a fixed three-RT pipeline latency. The handoff itself nevertheless occupies
exactly eight RT (`0.8 s`), measured from the start of one four-slot cell to the
start of the next. The two height lanes run in parallel. The shifter's slot
initiation interval remains two RT (`0.2 s`).

## Controller state

The prototype has one button for initialization. Its immediate branch and a
branch delayed by two four-RT repeaters drive a subtract comparator, producing
an eight-RT-wide reset window. That window resets both the signed weight-sum
buffer and the activation-count buffer. The copper-bulb/observer section turns
the relevant transition into a short event used to initiate insertion into the
barrel shifter. The extra two-RT repeater belongs to this event/latch control;
it does not add to every streamed value's shifter latency.

The data controller is not complete in `nn(3).schem`. It still needs scheduled
sources for input activations, hexadecimal weight words, and activation
thresholds. The control that starts evaluation of the populated activation
buffer is also absent. The latency equations below describe the compute and
shifter schedule once those streams are supplied; they are not yet a measured
button-to-result latency for a complete controller.

For layer `l`, define:

```text
n[l] = padded input width
m[l] = padded output width
k[l] = configured shift depth
w[l] = 8 * (k[l] + 1) = retained physical diagonals
q[l] = configured activation cycles in [1, 15]
```

The tower contains `m[l] / 8` parallel eight-neuron modules, so output width
changes area and ROM width, not layer latency. Each retained diagonal contributes
eight ternary weights to one output module. A hex word carries two weights, so
one diagonal consumes four words. At two RT per word:

```text
accumulation[l] = 4 * w[l] words * 2 RT = 8 * w[l] RT
activation[l]   = 8 neurons * q[l] steps / 2 values-per-word * 2 RT
                = 8 * q[l] RT
handoff         = 8 RT between consecutive layers
```

For a `D`-layer network whose inputs are already loaded and whose final outputs
are read in place, first-result latency is:

```text
L_first = 8 * sum(w[l] + q[l]) + 8 * (D - 1) RT
T_first = 0.1 * L_first seconds
```

Add eight RT if inputs must first pass through the shifter, and another eight RT
if final outputs must be handed off instead of read in place. For a dense
layer, `w[l] = n[l]`. For a truncated layer, latency depends only on the number
of retained physical diagonals.

The long first-result latency must not be confused with stream throughput.
After the pipeline is filled, independent examples are separated by two RT.
For a batch of `P` boards evaluated with the same ROM schedule:

```text
L_last(P) = L_first + 2 * (P - 1) RT
throughput = 1 / 0.2 s = 5 evaluations per second
```

The Python model exposes the same calculation as
`MinecraftNetwork.timing(batch_size=...)`.
