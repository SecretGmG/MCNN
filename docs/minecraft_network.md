# Minecraft Neural Network

The physical network is a streamed multilayer perceptron with ternary weights
and integer activations. Input and output widths are padded to complete
four-neuron slices. The event RAM stacks one independent value lane per slice
around a shared controller.

## Model Summary

For `k` physical slices, the logical width is `n=4k` and the shifter carries
the `n` values plus one permanent bubble. Training uses temporal-major logical
order:

```text
logical neuron = temporal_slot*k + slice
physical neuron = 4*slice + temporal_slot
```

The ROM compiler alone applies this permutation. With input phase `p`, cycle
`c` presents source `(output-c-p) mod (4k+1)`; the final position is the bubble
and always receives weight zero. External input uses phase `k`, while a layer
handoff uses phase one. Weights are ternary and activations are integer counts
in `0..15`.

Each neuron has threshold zero, conventionally called its bias, followed by up
to 14 cumulative subtraction thresholds. All thresholds may be independent.
Making the later thresholds equal across a physical four-neuron slice merely
improves ROM compression. At activation end, outputs enter the same shifter,
the accumulators reset, and the next layer starts with phase one.

## Arithmetic

For output neuron `j`, accumulation computes

```text
s[j] = sum_i w[j,i] * x[i],    w[j,i] in {-1, 0, +1}.
```

The accumulator resets to `512`, which represents signed zero. Buffer values
`0..1024` represent all 1025 signed values `-512..512` inclusively. During
activation, subtraction saturates at buffer value `0`; software projects
weights and biases so normal computation remains in this signed range.

Each logical neuron has an independent sequence of up to 15 thresholds.
Threshold zero is the bias: the hardware first subtracts `512 + bias[j]` and
samples the residual. It then subtracts and samples after each later threshold:

```text
r = s[j] - bias[j]
y[j] = (r > 0)
for d in threshold_subtractions:
    r -= d
    y[j] += (r > 0)
```

Thus output range `0..q` uses threshold zero plus `q-1` later threshold
samples. The Python model stores the bias and those `q-1` cumulative
subtraction locations. Using the same later thresholds for all four neurons in
a physical slice is a ROM-compression convention, not a hardware or model
restriction.

## Weight Encoding

One RAM byte applies four ternary weights in parallel. Its layout is
`NNNNPPPP`: the upper nibble enables subtraction paths and the lower nibble
enables addition paths for the same four neurons.

| Pair | Weight |
| --- | ---: |
| `00` | 0 |
| `10` | +1 |
| `01` | -1 |
| `11` | forbidden in trained models |

The byte `B` is stored in a barrel at signal strength `B + 30`. The value cell
subtracts 15, so the decoder receives `B + 15`.

## Connectivity

The downward barrel shifter contains four temporal neurons per vertical
slice, numbered from top to bottom. Absolute transport down one slice takes
`6 RT`, while adjacent slices are activated with a bottom-to-top `2 RT`
offset. In each slice's local frame, a downward move is therefore exactly one
`8 RT` weight cycle.

The absolute bottom-to-top path takes `2 RT` per slice plus another `2 RT`.
The per-slice part is cancelled by the same activation offsets, leaving a
single `2 RT` temporal-slot delay at the wrap. If `carry` is the delayed value,
one cycle advances the state as follows:

```text
new top       = [carry, bottom[0], bottom[1], bottom[2]]
new slice s   = old slice s-1, for every lower slice
new carry     = bottom[3]
```

The initial carry is empty. This empty slot is a permanent circulating bubble,
not startup latency. The update is a permutation of all inputs and the bubble;
over `n+1` cycles every temporal neuron sees every input exactly once and the
bubble once. A bubble position disables only its corresponding ternary pair,
not the complete packed byte or ROM event.

Training and inference use temporal-major logical neuron order. For `k`
physical slices, physical location `(slice=s, temporal_slot=t)` has logical
index

```text
logical = t*k + s
```

An input therefore visits logical neurons `r, r+1, ...` consecutively as it
circulates. Position `4k` is the bubble. With input phase `p`, physical cycle
`c` presents logical input `(q-c-p) mod (4k+1)` to logical output `q`, unless
that position is the bubble. A sparse `c`-cycle layer is consequently a cyclic
diagonal strip of width `c`; this regular logical structure is what training
sees.

Physical slice-major order is used only while exporting the ROM:

```text
physical = 4*(logical mod k) + floor(logical/k)
```

The exporter applies this permutation to packed weight lanes and independent
biases. Shared threshold curves remain indexed by physical slice. The input
phase is global across all neurons; there is no per-neuron ROM-cycle offset.

Software instead builds a source schedule
`source[output_neuron, weight_cycle]`. Each entry is a logical input index or
`-1` for the propagating bubble. The matching two-bit weight is forced to
`00` for `-1`. `MinecraftLayerConfig.weight_cycles` sets the streamed prefix
directly. A dense width-`n` layer uses `n+1` cycles, during which
every neuron sees every input exactly once and one bubble. Sparse layers use a
prefix of this physical schedule, so bubble positions can differ by slice.
An externally loaded first layer has phase `k`, one cycle per physical slice.
This phase was confirmed directly from unique-valued hardware output: observed
source distance equals ROM cycle plus `k`, modulo `4k+1`. Later layers receive
their values through the activation handoff and use the separately verified
one-cycle phase advance.

For a single four-neuron slice, the complete schedule is:

```text
[0,1,2,3]
[-,0,1,2]
[3,-,0,1]
[2,3,-,0]
[1,2,3,-]
```

Every layer uses the same physical width. A logically narrower layer keeps the
unused neurons physically present with zero weights and bias `512`, forcing
their output to zero without changing the shifter wrap point.

## Event Schedule

All four-neuron slices run in parallel from one shared control lane. For a
layer with `c` weight cycles and `q` activation cycles:

```text
c packed weight bytes       8 RT each
4 independent bias values   2 RT each
q-1 shared subtractions     8 RT each
activation end / clear      8 RT when a handoff is required
```

The accumulation and activation costs are therefore

```text
accumulation = 8*c RT
activation   = 8*q RT
handoff      = 8 RT between layers
```

For `D` layers whose inputs are already loaded and whose final outputs are read
in place:

```text
L = sum_l 8*(c[l] + q[l]) + 8*(D-1) RT
```

Add 8 RT for an input handoff or a final output handoff. One redstone tick is
`0.1 s`.

Latency and arithmetic throughput are different. Every 2 RT, each vertical
four-neuron slice applies one ternary weight to its active temporal slot. For
physical width `m`, the tower sustains

```text
5 * (m/4) streamed multiply-accumulates per second.
```

The four temporal slots belong to one inference, so a single tower evaluates
complete examples sequentially. `MinecraftNetwork.timing()` reports both
first-result latency and streamed arithmetic rate.

See [ram.md](ram.md) for the event encoding and [hardware_debug.md](hardware_debug.md)
for the retained controller test ROMs.
