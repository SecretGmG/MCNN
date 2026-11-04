# MCNN

MCNN defines the neural network executed by the streamed Minecraft redstone
machine and compiles its ternary weights, biases, and activation thresholds
into a vertically stacked event-ROM schematic.

The repository intentionally contains no task-specific training pipeline. Its
scope is the physical model, ROM encoding, schematic generation, and validated
hardware fixtures.

## Setup

```bash
uv sync
uv run pytest -q
```

## Generate Debug ROMs

```bash
uv run python -m scripts.build_debug_roms
```

Generated schematics and exact expected traces are written to
`artifacts/hardware_debug/`. The deepest retained fixture is a sparse
four-layer network over three physical slices that compresses its useful
outputs into the lowest slice.

## Generate The 4x4 Hex Classifier

```bash
uv run python -m scripts.build_hex_classifier
```

This produces an exact one-layer classifier, an annotated paste-ready ROM, and
an exhaustive verification manifest in `artifacts/hex4_classifier/`. The
physical input and output layout is a row-major 4x4 screen; output positions
are the scores for `0` through `F`.

## Define A Network

```python
from mcnn import MinecraftLayerConfig, MinecraftNetwork, MinecraftNetworkConfig

network = MinecraftNetwork(
    MinecraftNetworkConfig(
        input_size=12,
        layers=(
            MinecraftLayerConfig(
                output_size=12,
                weight_cycles=8,
                activation_steps=3,
            ),
            MinecraftLayerConfig(
                output_size=12,
                weight_cycles=6,
                activation_steps=4,
            ),
        ),
    )
)
network.project_().save("artifacts/network.pt")
```

`weight_cycles` is the logical width of the cyclic connection strip. A dense
width-`n` layer uses `n + 1`; smaller values produce a sparse prefix. The ROM
compiler applies the global input phase before emitting 8-RT bytes.

Model tensors use logical circulation order: an input visits consecutive
logical neurons on consecutive cycles. The ROM exporter alone transposes this
order into the hardware's vertically stacked four-neuron slices.

Export a saved network:

```bash
uv run python -m scripts.export_ram artifacts/network.pt
```

## Documentation

- [`hardware/streamed_neuron_reference.schem`](hardware/streamed_neuron_reference.schem):
  canonical hand-authored neuron hardware
- [`docs/minecraft_network.md`](docs/minecraft_network.md): arithmetic,
  connectivity, phase, and timing
- [`docs/ram.md`](docs/ram.md): event protocol and value encoding
- [`docs/hardware_debug.md`](docs/hardware_debug.md): retained validation ROMs
- [`docs/hex4_classifier.md`](docs/hex4_classifier.md): exact 4x4 hexadecimal
  classifier, interface, and 264-RT timing
