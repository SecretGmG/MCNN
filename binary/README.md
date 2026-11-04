# Binary MCNN

A clean implementation of the original integer-weight, step-function network,
kept alongside `../ternary`. The name **binary** describes the activation, not
the weights. This model has dense layers of arbitrary positive width; it does
not impose the ternary model's cyclic connectivity or four-neuron slices.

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

## Debug reference

`artifacts/debug/` contains a deterministic **3 → 4 → 4 → 3** network:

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

## Recovered source and compatibility

`reference/model_legacy.py` is an unchanged recovery of
`src/mcnn/model.py` from commit
`cd11c1a` (26 October 2026), before removal in `f1012fd` (3 November 2026).
It is retained as provenance and a parity oracle, not imported by the package.

`BinaryNetwork.from_legacy_state(old_model.artifact_state())` migrates old
integer snapshots, including each layer's activation and output bounds. It
rejects nonintegral bounds. Randomized parity tests compare the rewrite with
this recovered implementation, and compare portable inference separately.
The old pruning, evolution, and task-specific training pipelines are not part
of the new model API. The schematic exporter is reimplemented separately.

## Minecraft schematic export

Export a saved checkpoint from this directory:

```bash
uv run python -m scripts.export_schematic artifacts/debug/model.pt \
  --output artifacts/debug/network.schem
```

The same API is available in Python:

```python
from mcnn_binary import BinaryNetwork, export_network

network = BinaryNetwork.load("artifacts/debug/model.pt")
schematic_path, manifest_path = export_network(network, "artifacts/debug/network.schem")
```

`export_network()` writes a Sponge schematic for **Java 1.21.5** and a JSON
manifest with every calibrated signal, bias barrel, layer output tap, overall
bounds, input control block, and final output coordinate. `save_schematic()`
writes only the schematic; `build_schematic()` returns an in-memory schematic.
The exporter quantizes a snapshot without changing the trainable parameters.

The circuit accepts binary inputs (`input_max=1`), binary hidden layers, and
binary or standard 0–15 final outputs. A bounded 0–1 layer is also binary.
Other ranges are rejected before writing files. This prevents a software
configuration being exported into a circuit with different arithmetic.
Weights must fit [-15, 15] and calibrated bias barrels must fit [0, 897].
Zero weights omit the calibrated branch, while endpoint weights can require an
**empty barrel with signal zero**; those are kept distinct.

The implementation is divided into:

- `signals.py`: exact barrel inventory encoding using integer arithmetic.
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

Verification covers all 898 barrel strengths, parameter and geometry parity
against `reference/export_legacy.py` (unchanged from commit `cd11c1a`), delay
route completion, rejection of unsupported models, and saved schematic/NBT
round trips. These checks do **not** simulate redstone or establish in-game
correctness; the debug truth table is the hardware acceptance check.
