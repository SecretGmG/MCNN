# MCNN

Minecraft neural-network engines with one typed network builder and exporter.

- [`neural/`](neural/README.md): the canonical `Network` model, explicit arithmetic/activation/encoding modules, and hardware-section compiler.
- [`binary/`](binary/README.md): integer-weight binary-input model with unfolded x-stacked v1 and folded z-stacked v2 hardware layouts.
- [`ternary/`](ternary/README.md): native ternary-weight streamed engine and event-ROM compiler.
- [`shared/`](shared/README.md): canonical barrel/bookshelf constants, named block/item encoding and hardware utilities.
- [`letters/`](letters/README.md): the current 12×12 hexadecimal recognizer, curated data, training and webapp.
- [`queuennect4/`](queuennect4/README.md): reusable game rules, search opponents and evaluation tools; generated NN experiment data was retired.

The builder separates `BinaryAffine`, `MonotonicActivation`, `EncodeBits` and `Ternary`. Binary arithmetic accepts only binary logical inputs. Feeding a multilevel value directly into it is an error; conversion must be declared. Export merges compatible binary stages, including their activation tails, and compatible ternary stages. Engine changes, explicit bit encoders without placed hardware, and incompatible sparse schedules produce named interfaces rather than silent conversions or unnecessary splits.

```python
from mcnn_neural.builder import Network, Signal, BinaryAffine, MonotonicActivation
from mcnn_neural.export import export_network

network = Network(Signal(2), name="example")
network.add(BinaryAffine("weighted_sum", ((9, 0),), (0,)))
network.add(MonotonicActivation("activation", ((3, 7, 10),)))
export_network(network, "out/example")
```

This exports one complete binary section. Its activation shelves subtract 3, 4, 3. The count-to-hex readout is user supplied. Native ternary exports are ROMs for the existing compute engine, not fabricated inter-engine wiring.

Current classifier:

```sh
uv run --project letters mcnn-letters serve
uv run --project letters mcnn-letters export --model binary64
uv run --project letters mcnn-letters train --model binary64
```

The webapp defaults to http://127.0.0.1:8766/. Current exports are in `letters/exports/`. See [the builder contract](neural/README.md) for interfaces and [the model catalog](letters/HEX_MODEL.md) for measured accuracy and conditional timing.

Run engine suites separately to avoid the legacy `scripts` package names colliding:

```sh
uv run --project binary pytest binary/tests
uv run --project ternary pytest ternary/tests
uv run --project shared pytest shared/tests
uv run --project letters pytest neural/tests letters/tests
```

[Retired experiments](EXPERIMENTS.md) are summarized briefly. Superseded checkpoints, sweep outputs and raw dataset caches were removed; working models, current data, user records and reusable libraries remain. `cleanup-manifest.json` records the audited removal paths.
