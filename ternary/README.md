# MCNN

MCNN models, trains, and exports neural networks for the streamed Minecraft
redstone computer. Every saved model uses ternary weights, integer threshold
activations, the measured cyclic barrel-shifter connectivity, and the exact
event-ROM timing used by the hardware.

The repository contains two complete applications:

- a binary 12x12 handwritten-digit classifier;
- a single-pass 7x7 Go policy with mechanical legality filtering.

Open both in the local browser playground:

```bash
uv run python -m scripts.serve
```

Then visit <http://127.0.0.1:8765/>.

## Layout

```text
app/                 dependency-free browser playground and portable models
artifacts/           final models, metrics, plots, and paste-ready ROMs
data/                generated 7x7 Go teacher data and provenance
docs/                hardware definition and task results
hardware/            canonical hand-built neuron schematic
scripts/             data generation, training, plotting, serving, ROM export
src/mcnn/            physical model, compiler, and task definitions
tests/                arithmetic, scheduling, export, and task tests
```

## Setup And Tests

```bash
uv sync
uv run pytest -q
```

## Train

MNIST is downloaded on first use:

```bash
uv run python -m scripts.train_digits
```

Generate the Go dataset with a local KataGo binary and model, then train:

```bash
uv run python -m scripts.generate_go_data \
  --katago /path/to/katago \
  --model /path/to/model.bin.gz \
  --config scripts/katago_analysis.cfg
uv run python -m scripts.train_go
```

Both trainers save an exact `model.pt`, metrics, and the compact JSON consumed
by the browser. Regenerate a paste-ready event ROM from either model with:

```bash
uv run python -m scripts.export_ram artifacts/digits_12x12/model.pt
```

## Hardware Validation

```bash
uv run python -m scripts.build_debug_roms
```

The retained fixtures in `artifacts/hardware_debug/` cover multiple slices,
multiple layers, sparse cyclic strips, activation ranges, and padded handoffs.

## Documentation

- [`docs/minecraft_network.md`](docs/minecraft_network.md): arithmetic,
  connectivity, phase, and exact timing
- [`docs/ram.md`](docs/ram.md): event protocol and value encoding
- [`docs/tasks.md`](docs/tasks.md): application architectures and results
- [`docs/hardware_debug.md`](docs/hardware_debug.md): validation ROMs
- [`hardware/streamed_neuron_reference.schem`](hardware/streamed_neuron_reference.schem):
  canonical hand-authored hardware


## Shared export tools

The local `../shared` package (`mcnn-hardware`) provides the canonical barrel
encoding and full barrel-library generator. `uv sync` installs this dependency
in editable mode. Existing `mcnn.high_signal` imports and the debug ROM build
command continue to work. The 99-item stack limit, bows, text labels, signal
range 0–1387, and generated barrel library are preserved.

Generate only the shared barrel library with:

```bash
uv run mcnn-barrel-library --output artifacts/hardware_debug/high_signal_barrels.schem
```

See [`../shared/README.md`](../shared/README.md) for the shared API and tests.

## Local playground

From the repository root, run `python -m http.server --bind 127.0.0.1 --directory ternary/app 8000` and open http://127.0.0.1:8000/. The two portable models load independently. Drag to paint or erase digits, or use the arrow keys and Space. In Go you play Black and Undo returns to the position before your move. Run `node ternary/tests/playground.test.mjs` with Node 22 to check the inference and rules code.
