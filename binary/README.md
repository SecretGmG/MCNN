# Binary MCNN

A clean implementation of the original integer-weight, step-function network,
kept alongside `../ternary`. The name **binary** describes the activation, not
the weights. This model has dense layers of arbitrary positive width; it does
not impose the ternary model's cyclic connectivity or four-neuron slices.

Both hardware layouts use the same binary model semantics and bookshelf
encoding. The layout determines which models can be exported.

| Layout | Source | Reference schematics |
| --- | --- | --- |
| **v1** · Unfolded comparator chains, layers stacked along x | `mcnn_binary.v1` | [v1 artifacts](artifacts/v1/) |
| **v2** · Folded bookshelf walls, layers stacked along z | `mcnn_binary.v2` | [v2 layer](artifacts/v2/layer/), [v2 stack](artifacts/v2/stack/) |

The package-root compatibility exports use v1. The default classifier workflow
uses the [v2 planner, trainer and exporter](../letters/README.md).
The v2 exporter builds one folded layer from integer weights and biases.
The v2 stack planner supports dense stacks with widths divisible by four and
binary hidden activations. The typed exporter supports binary and hex outputs.

Each layer computes `s = inputs @ round(weights).T + round(bias)`:

- Weights are clamped to integers in **[-15, 15]** by default.
- Biases are rounded and clamped to a configured minimum (legacy default **1**).
- `binary_step` returns **1 exactly when s > 0**, otherwise **0**.
- `bounded_integer` rounds and clamps to a configured range (default **0–15**).
- There is no clipping between additions and no ternary threshold staircase.

The model uses additive bias, so a step with threshold `t` uses bias `-t`.
Set `bias_min` appropriately when using zero or negative biases.
Inputs are nonnegative integers up to `input_max` (15 by default).

## Run

```bash
cd binary
uv sync
uv run pytest -q
uv run python -m scripts.build_debug_network
```

The package is called `mcnn_binary` to allow importing both model families in
one process. Frozen `BinaryNetworkConfig` and `BinaryLayerConfig` classes,
`nn.ModuleList` layers, `project_()`, and checkpoint `save()` / `load()` follow
the ternary project's structure.

```python
import torch
from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig

network = BinaryNetwork(BinaryNetworkConfig(
    input_size=3,
    layers=(BinaryLayerConfig(4),
            BinaryLayerConfig(2, activation="bounded_integer")),
))
outputs = network(torch.tensor([[1., 0., 1.]]), mode="exact")
```

`exact` quantizes parameters and accumulates with int64 arithmetic. `ste` keeps
the discrete forward pass and uses the legacy identity surrogate for gradients.
An optional positive `surrogate_temperature` selects the legacy sigmoid
`sigmoid(temperature * s)` for binary gradients. `relaxed` uses continuous,
bounded parameters and the surrogate activation. It accepts fractional inputs.
Use `exact` for evaluation and export; surrogate arithmetic uses floating point.

## v1 debug reference

`artifacts/v1/debug/` contains a deterministic **3 → 4 → 4 → 3** network:

1. Inputs: `x`, `y`, and `distractor`, each 0 or 1.
2. First layer: `x`, `y`, `x AND y`, `distractor`.
3. Second layer: `XOR`, `AND`, `OR`, `NOR` of `x` and `y`.
4. Outputs:
   - `logic_code = 8*XOR + 4*AND + 2*OR + NOR`.
   - `upper_clip = clamp(15*(XOR + AND + OR), 0, 15)`.
   - `signed_clip = clamp(2 - 15*XOR + 15*NOR, 0, 15)`.

The distractor must not affect the outputs. The network exercises strict-zero
boundaries, negative biases, weights beyond +/-1, and both output clipping
bounds. For `(x,y) = (0,0), (0,1), (1,0), (1,1)`, outputs are respectively
`[1,0,15]`, `[10,15,0]`, `[10,15,0]`, `[6,15,2]`.

- `model.pt`: checkpoint loadable with `BinaryNetwork.load()`.
- `model.json`: exact integer weights, biases, and configuration.
- `truth-table.csv`: all eight inputs, logic gates, and final outputs.
- `traces.json`: every layer's preactivation and output for all eight inputs.

`mcnn_binary.portable.infer()` evaluates exported JSON independently with Python
integer arithmetic. The generator also writes `network.schem` and
`network.manifest.json` for the binary circuit. See the export instructions below.

## Compatibility

The recovered implementation from commit `cd11c1a` has been retired. Its arithmetic,
gradient and circuit-layout contracts are frozen in `tests/fixtures/` and tested
against the maintained implementation. `BinaryNetwork.from_legacy_state()` still
loads saved integer snapshots; the old training/pruning implementation is not needed.

## v1 schematic export

Export a saved checkpoint from this directory:

```bash
uv run python -m scripts.export_schematic artifacts/v1/debug/model.pt \
  --output artifacts/v1/debug/network.schem
```

The same API is available in Python:

```python
from mcnn_binary import BinaryNetwork, export_network

network = BinaryNetwork.load("artifacts/v1/debug/model.pt")
schematic_path, manifest_path = export_network(network, "artifacts/v1/debug/network.schem")
```

`export_network()` writes a Sponge schematic for **Java 1.21.5** and a JSON
manifest with every encoded signal, bias constant, layer output tap, overall
bounds, input control block, and final output coordinate. `save_schematic()`
writes only the schematic; `build_schematic()` returns an in-memory schematic.
The exporter quantizes a snapshot without changing the trainable parameters.

The circuit accepts binary inputs (`input_max=1`), binary hidden layers, and
binary or standard 0–15 final outputs. A bounded 0–1 layer is also binary.
Other ranges are rejected before writing files. This prevents a software
configuration being exported into a circuit with different arithmetic.
For barrel export, stored strengths and compensated bias constants must fit
[0, 1387]. Each output row uses the corresponding asymmetric weight bounds.
The default software weight mode still clamps to [-15, 15].
Zero weights omit the calibrated branch, while endpoint weights can require an
**empty barrel with signal zero**; those are kept distinct.

The implementation is divided into:

- `signals.py`: compatibility names for the shared barrel encoder.
- `export_plan.py`: immutable signal plans, coordinate mapping, hardware checks.
- `schematic.py`: relative block templates, routing, delay equalization, saving.

The known legacy circuit geometry is preserved. Long-delay connector routing
now consumes every required delay cell and closes the route. Binary final
outputs use a repeater to normalize a positive residual into physical strength
15; analog outputs retain their 0–15 wire strength.

Paste the debug schematic with WorldEdit, preserving its orientation and block
entities. Coordinates below are relative to its paste origin `(0,0,0)`:

| Interface | Coordinates | Meaning |
|---|---|---|
| Input control blocks | `(0,-3,2)`, `(2,-3,2)`, `(4,-3,2)` | x, y, distractor |
| Final output taps | `(21,1,-1)`, `(22,2,-1)`, `(23,3,-1)` | logic code, upper clip, signed clip |

Power an input control block for logical 1 and leave it unpowered for 0. Read
outputs after the circuit settles; `truth-table.csv` gives the eight expected
cases and `traces.json` gives intermediate logical results. Binary taps encode
logical 0/1 as physical strength 0/15. Keep the calibrated inventories intact:
they deliberately use oversized stacks of unstackable items, as the original
hardware does. Ordinary inventory editing can change their signal strength.

Verification covers all 1,388 barrel strengths, parameter and geometry parity
against frozen fixtures, delay
route completion, rejection of unsupported models, and saved schematic/NBT
round trips. These checks do **not** simulate redstone or establish in-game
correctness; the debug truth table is the hardware acceptance check.


## Shared export tools

Both families depend on the local `../shared` package, `mcnn-hardware`.
`uv sync` installs it as an editable dependency; changes to its source apply to
both projects. Barrel encoding now uses the same **99-item bow stacks** and
**0–1387 signal range** as ternary. The earlier binary 64-item/897 limit was an
incorrect assumption and has been removed from validation and generated artifacts.
The default model weight range remains [-15, 15]; the bookshelf mode below expands it.

Generate a complete barrel library from this project:

```bash
uv run mcnn-barrel-library --output artifacts/high_signal_barrels.schem
```

See [`../shared/README.md`](../shared/README.md) for the common API and tests.


## Bookshelf constants and full positive i32 mode

Use bookshelves in the existing circuit by selecting the constant source:

```bash
uv run python -m scripts.export_schematic artifacts/v1/debug/model.pt \
  --constant-source bookshelf --output artifacts/v1/debug/bookshelf.schem
```

Barrels remain the default. `compile_export_plan()`, `build_schematic()`,
`save_schematic()`, and `export_network()` all accept `constant_source="bookshelf"`.
Weight and compensated bias constants then use chiseled bookshelves with
`last_interacted_slot = signal - 1`. Signal zero uses -1; the maximum strength
**M = 2,147,483,647** uses slot **2,147,483,646**.

To train or define larger weights, opt in at model creation:

```python
from mcnn_binary import BinaryLayerConfig, BinaryNetwork, BinaryNetworkConfig

network = BinaryNetwork(BinaryNetworkConfig(
    input_size=3, input_max=1, weight_mode="bookshelf",
    bias_min=-2_147_483_647,
    layers=(BinaryLayerConfig(10),
            BinaryLayerConfig(4, activation="bounded_integer")),
))
```

`weight_mode="bookshelf"` replaces the uniform `weight_min`/`weight_max` settings
with physical row bounds. Row indices start at zero and reset for each layer:

| Row | Stored active connection strength | Allowed weight |
|---|---|---|
| Even | `15 + w` | `-15 .. M-15` |
| Odd | `15 - w` | `15-M .. 15` |

The compensated starting constant is `bias + sum(15+w)` over active connections
for even rows, and `bias + 15*active_count` for odd rows. Export rejects any
constant outside `[0, M]`, including a compensated bias that overflows despite
individually valid weights. Zero weights omit a branch; an active branch whose
encoded strength is zero is retained. Negative logical biases are supported by
setting `bias_min` appropriately, as above.

This mode creates **float64 parameters**, preserving every i32 integer. It
rejects later narrowing to float32. Exact inference uses int64 accumulation,
and the hard forward in STE mode is also evaluated with int64; its floating
surrogate only supplies gradients. Checkpoints preserve the mode and precision.
Existing checkpoints without this field load with the original bounded mode.

`trace_export_plan()` independently evaluates the inferred physical subtraction
path with Python integers. Each active module subtracts either 15 or its stored
strength, with choices swapped on alternating rows. Residuals clip at zero and
only decrease from the compensated starting constant. Thus all such residuals
fit `[0, M]` when the exported constants do. This is an arithmetic acceptance
model, not an in-game redstone simulation.

## Large-weight hardware debug network

```bash
uv run python -m scripts.build_bookshelf_debug
```

[`artifacts/v1/bookshelf_debug/`](artifacts/v1/bookshelf_debug/README.md) contains a
**3 → 10 → 4** reference, model checkpoint/JSON, bookshelf schematic, manifest,
complete truth table, and logical/physical arithmetic traces. The first layer
is dense and exercises both polarities at the maximum strength and at the
float32 precision boundary. The final layer cancels large constants down to
small readable signals.

| x | y | distractor | Outputs at signs 0, 1, 2, 3 |
|---|---|---|---|
| 0 | 0 | either | 0, 7, 1, 0 |
| 0 | 1 | either | 8, 7, 1, 0 |
| 1 | 0 | either | 4, 7, 1, 0 |
| 1 | 1 | either | 0, 7, 1, 0 |

Check this in-game before relying on the expanded range. Inserting/removing books
will overwrite programmed bookshelf values.

## Ordered-threshold activation export

`mcnn_binary.v1.activation_export` extends the affine comparator chain with ungated subtraction stages. The first shelf subtracts the first threshold in accumulator coordinates; later shelves subtract threshold gaps. Constants move from z+3 to z+2, and activation modules have no input gates. `compile_threshold_plan` and `export_threshold_schematic` are available from the package root. Exports include the complete affine-plus-tail schematic, a tail-only overlay and a manifest of container strengths and comparator coordinates. The user supplies the survival-count readout.

Negative first thresholds are supported by shifting the affine bias and thresholds together; capacity checks reject overflow. Zero gaps preserve repeated thresholds, and equality produces no surviving stage. The debug circuit at `artifacts/v1/activation_debug/network.schem` covers these cases. For trained letter classifiers use `letters/scripts/export_final_activation.py` from the repository root; it maps the saved integer final stage onto the existing physical binary engine before appending its threshold tail. Hardware timing and game simulation are not claimed.

## v2 folded debug schematics

The folded layer stores one weight per bookshelf in a solid wall. The ordered
stack aligns two layers along z and routes the first layer's output taps into
the second layer's inputs through two observer banks. The stack exporter
permutes the second layer's weight columns to match the physical lane order.

```bash
uv run python -m scripts.build_folded_debug artifacts/v2/layer
uv run python -m scripts.build_ordered_stack artifacts/v2/stack
```

The second command generates `ordered_debug_8_8_8.schem` and its manifest,
which records the lane permutation, launch phases, and tower probe coordinates.
An in-game check verified all 25 handoff bulbs were off after paste and
reset. Holding each input bit until it changed gave 16 of 16 correct
end-to-end output vectors at a 4 RT frame period. All 44 comparator
edges produced one bulb toggle each. The phase-adjusted handoff delay
is 10 RT with a solid block directly above each terminal bulb. Using 2 RT input pulses instead caused the first observer to
emit one pulse per comparator pulse, which made the bulbs accumulate XOR.

## Exact v1 and v2 comparison

Both exports use the same dense **8 → 8 → 8** binary-step network and
bookshelf signal constants. Dimensions include input, handoff, and output
circuitry.

| Measurement | v1 unfolded | v2 folded |
| --- | ---: | ---: |
| Bounding-box dimensions (x × y × z), in blocks | 40 × 14 × 10 | 12 × 12 × 17 |
| Sum of bounding-box lengths, in blocks | 64 | 41 |
| Bounding-box volume, in block positions | 5,600 | 2,448 |
| Placed blocks | 1,316 | 1,356 |
| First output latency, in redstone ticks | Unverified | 42.5 |
| Last output latency, in redstone ticks | Unverified | 49.5 |
| Verified interval between input frames, in redstone ticks | Unverified | 4 |

Latency is measured from the first scheduled input update of a frame.
The v2 Minecraft Java 1.21.11 trace measured output transitions at game
ticks 85, 87, 89, 91, 93, 95, 97, and 99 relative to that update. Two game
ticks equal one redstone tick. All 16 output vectors matched after the
bulbs were reset, with inputs held until they changed. The v1 bookshelf
export did not reproduce the reference outputs in the local Minecraft test,
so that run provides no valid inference timing for v1.

### Folded v2 input guard

Add `--input-guard` to the debug stack exporter to put a clocked register
under the first folded layer. It fits widths divisible by four and changes
the first layer's bottom torch course. Data is driven into the 2-RT repeaters
from the two outer faces. The manifest lists each data pin and its tower
output.

The built-in subtraction clock has a 4 RT period with a 2 RT low phase.
Power the lever to hold its output high and pause sampling. After paste,
leave it powered and hold the data low for at least input width + 8 RT,
then reset the handoff bulbs. Unpower the lever to launch continuously.
The first launch slot is 8 RT after each falling clock edge.

```sh
uv run python -m scripts.build_ordered_stack artifacts/v2/stack --input-guard
```

Run the debug command from the `binary` directory.
