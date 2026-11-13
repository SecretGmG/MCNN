# Typed network builder

`mcnn_neural.builder.Network` is the common portable model for hardware composition. Native binary/ternary classes and the letter classifier's quantization-aware model are training backends; their compiled parameters enter this model for export.

| Module | Input | Logical output | Hardware export |
|---|---|---|---|
| `BinaryAffine` | binary 0/1 controls | integer affine sums | existing binary comparator engine |
| `MonotonicActivation` | matching raw sums | count of strictly exceeded thresholds | ungated subtraction tail, attached to its affine engine |
| `EncodeBits` | explicitly bounded integer values | binary rails, optional complements | declared external converter; creates an interface where needed |
| `Ternary` | values fitting the native width/range | native bounded hex values | event ROM for the existing ternary compute engine |

Thresholds are ordered absolute boundaries. The compiler subtracts the first threshold in accumulator coordinates, then threshold gaps. Equality is off. Zero gaps and always-on levels are preserved; any necessary bias normalization is recorded. Tail shelves sit one block closer to the chain than gated weight shelves. Final counts are exposed as positive-comparator prefixes; the user supplies their count readout.

A multilevel activation cannot feed binary arithmetic directly. `Network.add()` raises an error naming the binary module and the incompatible range. Add `EncodeBits` explicitly, or use a ternary engine. Declaring an encoder does not pretend its hardware exists.

## Export rules

- Adjacent binary affine/activation pairs stay in one schematic when the intermediate result is binary. The compiler adds the existing output normalization, routing and matched-delay handoff.
- Arithmetic and activation remain separate logical modules even though they share one physical section.
- Every binary section includes its terminal activation tail, including the binary section immediately before a ternary section or an external bit encoder.
- Consecutive compatible ternary modules share one ROM. Sparse schedules are merged only when rephasing preserves all supported weights; otherwise the boundary explains the conflict.
- Engine-family changes need physical interface wiring. Nontrivial explicit bit encoders need conversion hardware. These are listed in `export.json`; the exporter does not split at every logical module.
- A one-bit encoder of an already binary value is elided. Complement pairs are folded into the following affine weights/bias when the resulting physical coefficients fit; otherwise the converter boundary remains explicit.
- Binary survival-tail export currently supports at most 15 thresholds per neuron. Larger logical activations are representable but export fails before creating partial files. Dense classifier adaptation is implemented; convolution/pool adaptation is explicitly unsupported.

`Network.save()` writes self-contained `mcnn.network.v1` JSON. `Network.load()` revalidates widths, ranges and modules. `Network.evaluate()` provides exact logical inference. `Network.add_binary()` adapts a native binary network; `Ternary(name, native_network)` adapts a native ternary network.

```sh
uv run --project neural mcnn-network-export letters/models/balanced48/network.json --output out/classifier
```

Each export contains the portable network, maximal compatible schematic sections, per-section constants/coordinates and a global interface manifest. `internal_interfaces_complete` means no external *internal* interface remains; it does not claim that the user's terminal readout or the native ternary compute tower is supplied. Geometry and integer semantics are tested, not Minecraft physics or timing.

## Current classifier

The recommended classifier has 64 binary hidden neurons:

```text
144 binary pixels
  -> binary affine -> 1-threshold activation per hidden neuron
  -> internal normalization and routing
  -> binary affine -> 15-threshold activation per class
  -> user count-to-hex readout
```

Both layers and activation tails form one schematic. There is no hidden encoder or external internal interface. Older two-bit-hidden checkpoints require an explicit bit encoder and remain software references; their section exports do not imply a fully connected circuit.

The reusable training components `BinaryStack`, `WindowNetwork`, `LearnedWindowNetwork` and `TernaryHead` remain available. They share the native engines and do not define a competing export format.

`MonotonicActivation` is the general activation: each output has its own ordered integer thresholds, and its value counts thresholds strictly exceeded. Uneven spacing, repeated thresholds, a binary step and a clipped ramp all use the same module. `BinaryAffine` names only the weighted sum before this activation; it does not constrain activation shape. Old `ThresholdActivation` Python imports and `threshold_activation` JSON remain readable.
