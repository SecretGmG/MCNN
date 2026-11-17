# MCNN

Minecraft neural-network engines with one typed network builder and exporter.

- [`neural/`](neural/README.md): the canonical `Network` model, explicit arithmetic/activation/encoding modules, and hardware-section compiler.
- [`binary/`](binary/README.md): integer-weight binary-input model with unfolded x-stacked v1 and folded z-stacked v2 hardware layouts.
- [`ternary/`](ternary/README.md): native ternary-weight streamed engine and event-ROM compiler.
- [`shared/`](shared/README.md): canonical barrel/bookshelf constants, named block/item encoding and hardware utilities.
- [`letters/`](letters/README.md): the current 12×12 hexadecimal recognizer, curated data, training and webapp.
- [`neural/experiments/go7/`](neural/experiments/go7/README.md): 7×7 Go training, evaluation, and folded policy export.
- [`queuennect4/`](queuennect4/README.md): reusable game rules, search opponents and evaluation tools; generated NN experiment data was retired.

The builder separates `BinaryAffine`, `MonotonicActivation`, `EncodeBits` and `Ternary`. Binary arithmetic accepts only binary logical inputs. Feeding a multilevel value directly into it is an error; conversion must be declared. Export merges compatible binary stages, including their activation tails, and compatible ternary stages. Engine changes, explicit bit encoders without placed hardware, and incompatible sparse schedules produce named interfaces rather than silent conversions or unnecessary splits.

Dense binary stacks use the folded v2 layout by default. Build a layout plan
before training to obtain handoff permutations and per-connection bounds. The
native ternary ROM and older mixed-section exporters are available with
`mcnn-network-export --sections`.

Current classifier:

```sh
uv run --project letters mcnn-letters serve
uv run --project letters mcnn-letters export --with-input-screen
uv run --project letters mcnn-letters train --grid-fraction 0.125 --steps 900 --validation-every 150 --learning-rate 0.006
```

The webapp defaults to http://127.0.0.1:8766/. Current exports are in `letters/exports/`. See [the builder contract](neural/README.md) for interfaces and [the model catalog](letters/HEX_MODEL.md) for measured accuracy and conditional timing.

Run engine suites separately to avoid the legacy `scripts` package names colliding:

```sh
uv run --project binary pytest binary/tests
uv run --project ternary pytest ternary/tests
uv run --project shared pytest shared/tests
uv run --project letters pytest neural/tests letters/tests
```

[Retired experiments](EXPERIMENTS.md) are summarized briefly. Superseded checkpoints, sweep outputs and raw dataset caches were removed; working models, current data, user records and reusable libraries remain.
