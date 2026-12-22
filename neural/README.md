# Typed network builder

`mcnn_neural.builder.Network` is the common portable model for hardware composition. Native binary/ternary classes and the letter classifier's quantization-aware model are training backends; their compiled parameters enter this model for export.

| Module | Input | Logical output | Hardware export |
|---|---|---|---|
| `BinaryAffine` | binary 0/1 controls | integer affine sums | existing binary comparator engine |
| `MonotonicActivation` | matching raw sums | count of strictly exceeded thresholds | ungated subtraction tail, attached to its affine engine |
| `EncodeBits` | explicitly bounded integer values | binary rails, optional complements | declared external converter; creates an interface where needed |
| `Ternary` | values fitting the native width/range | native bounded hex values | event ROM for the existing ternary compute engine |

Thresholds are ordered absolute boundaries. The compiler subtracts the first threshold in accumulator coordinates, then threshold gaps. Equality is off. Zero gaps and always-on levels are preserved; any necessary bias normalization is recorded. Tail shelves sit one block closer to the chain than gated weight shelves. Folded v2 converts the final prefix to a direct 0–15 strength. The older section exporter exposes the prefix.

A multilevel activation cannot feed binary arithmetic directly. `Network.add()` raises an error naming the binary module and the incompatible range. Add `EncodeBits` explicitly, or use a ternary engine. Declaring an encoder does not pretend its hardware exists.

## Dense binary export

`mcnn-network-export` and `mcnn_neural.binary_export.export_binary()` use the
[fast parallel snake](../binary/SNAKE.md) by default. Every wall reverses
direction. Hidden activations are binary. The output has one threshold
for binary decisions or fifteen thresholds for analog scores.

```sh
uv run --project neural mcnn-network-export letters/models/12x12_digits/network.json --with-input-screen --output out/classifier.schem
```

Use `--fast` (the default) for the 11-block rail turn or `--slow` for the
compact 9-block observer turn. Both `export_binary()` and `export_snake()`
accept `variant="fast"` or `variant="slow"`. Full and shelf-only exports must
use the same variant and facing. A screen defaults to south with the reference run switch at (−13, −25, −6). The first weight matrix follows the player’s left-to-right order. Use `--facing east` for the previous screen and anchor. Without a screen, the original axes and first-tower origin remain the defaults. Changing layout requires a complete paste.

`mcnn_binary.v2.plan_stack()` and `FoldedNetwork` define training bounds.
The snake exporter checks a saved `layout.json` beside the checkpoint and
remaps ordinary ±15 weights to the selected columns. Legacy asymmetric
full-range plans depend on their original wiring. Use the separate
`mcnn_neural.folded.export_folded()` API with the saved plan for those models.

## Mixed and ternary section export

Use `--sections` for native ternary ROMs and older mixed networks. The
binary sections in this mode use the unfolded v1 layout.

- Adjacent binary affine/activation pairs stay in one schematic when the intermediate result is binary. The compiler adds the existing output normalization, routing and matched-delay handoff.
- Arithmetic and activation remain separate logical modules even though they share one physical section.
- Every binary section includes its terminal activation tail, including the binary section immediately before a ternary section or an external bit encoder.
- Consecutive compatible ternary modules share one ROM. Sparse schedules are merged only when rephasing preserves all supported weights; otherwise the boundary explains the conflict.
- Engine-family changes need physical interface wiring. Nontrivial explicit bit encoders need conversion hardware. These are listed in `export.json`; the exporter does not split at every logical module.
- A one-bit encoder of an already binary value is elided. Complement pairs are folded into the following affine weights/bias when the resulting physical coefficients fit; otherwise the converter boundary remains explicit.
- Binary survival-tail export currently supports at most 15 thresholds per neuron. Larger logical activations are representable but export fails before creating partial files. Dense classifier adaptation is implemented; convolution/pool adaptation is explicitly unsupported.

`Network.save()` writes self-contained `mcnn.network.v1` JSON. `Network.load()` revalidates widths, ranges and modules. `Network.evaluate()` provides exact logical inference. `Network.add_binary()` adapts a native binary network; `Ternary(name, native_network)` adapts a native ternary network.

```sh
uv run --project neural mcnn-network-export letters/models/balanced48/network.json --sections --output out/sections
```

Each export contains the portable network, maximal compatible schematic sections, per-section constants/coordinates and a global interface manifest. `internal_interfaces_complete` means no external *internal* interface remains; it does not claim that the user's terminal readout or the native ternary compute tower is supplied. Geometry and integer semantics are tested, not Minecraft physics or timing.

## Current classifier

The recommended folded classifier has 128 binary hidden neurons:

```text
144 binary pixels
  -> binary affine -> 1-threshold activation per hidden neuron
  -> internal normalization and routing
  -> binary affine -> 15-threshold activation per class
  -> inline count-to-hex readout
```

Both layers and activation tails form one schematic. There is no hidden encoder or external internal interface. Older two-bit-hidden checkpoints require an explicit bit encoder and remain software references; their section exports do not imply a fully connected circuit.

The reusable training components `BinaryStack`, `WindowNetwork`, `LearnedWindowNetwork` and `TernaryHead` remain available. They share the native engines and do not define a competing export format.

`MonotonicActivation` is the general activation: each output has its own ordered integer thresholds, and its value counts thresholds strictly exceeded. Uneven spacing, repeated thresholds, a binary step and a clipped ramp all use the same module. `BinaryAffine` names only the weighted sum before this activation; it does not constrain activation shape. Old `ThresholdActivation` Python imports and `threshold_activation` JSON remain readable.

The generic command has bare inputs by default. Add `--input-guard` to put a clocked input
sampler under the first layer. Power the clock lever to run and unpower
it to stop. The default controlled zero-tick guard samples every 5 GT (4 Hz
at 20 TPS); its stopped clock bus forces logical zero after propagation.

Add `--with-input-screen` to include the guard and an editable screen. The
checkpoint's `image` metadata supplies the row and column counts. Place an
ordinary inert solid block against a south-facing snake screen observer to turn that pixel
on, and remove it to turn that pixel off. The one-block lanes follow the
screen template's observer, blue concrete, and copper bulb pattern. The
first layer's weight columns are permuted to match the diagonal drops.
The manifest lists the pixel coordinates in logical row-major order and
the clock lever coordinate.

## Pipeline search

[Algorithm, storage constraints and timing model](SEARCH.md).
`mcnn_neural.search` provides a game-independent fixed-frontier search,
replaceable batched policy/value evaluator, and a runtime budget in GT, RT and
seconds. The executable example uses exact 4×4/6×6 Reversi rules and an
explicitly untrained heuristic. It creates no schematic or trained model.

```sh
uv run --project neural mcnn-search --size 4 --branching 4 2 --rollout-depth 2 --latency-rt 400
uv run --project neural mcnn-search --estimate-only --branching 4 4 10 --rollout-depth 4 --queue-capacity 160 --latency-rt 400
```

The [6×6/8×8 Reversi pilots](experiments/reversi/README.md) compare calibrated
move-value and position-value search with shared rules, teaching and timing code.

The [6×6 refinement](experiments/reversi/6x6/refinement/README.md) documents
the compact search candidate, frozen evaluation and mandatory memory guard.
