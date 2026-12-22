# MCNN

Minecraft neural-network engines with one typed network builder and exporter.

- [`neural/`](neural/README.md): the canonical `Network` model, explicit arithmetic/activation/encoding modules, and hardware-section compiler.
- [Pipeline search](neural/SEARCH.md): fixed-branching minimax, greedy frontier rollouts, and an explicit runtime estimator.
- [`binary/`](binary/README.md): integer-weight binary model with parallel snake, folded v2 and unfolded v1 hardware.
- [`ternary/`](ternary/README.md): native ternary-weight streamed engine and event-ROM compiler.
- [`shared/`](shared/README.md): canonical barrel/bookshelf constants, named block/item encoding and hardware utilities.
- [`letters/`](letters/README.md): the current 12×12 hexadecimal recognizer, curated data, training and webapp.
- [4×4 Reversi models and search](neural/experiments/reversi4/README.md): exact-oracle training, one-shot/search comparisons and conditional pipeline runtime budgets.
- [`neural/experiments/go5/`](neural/experiments/go5/README.md): fixed-White 5×5 Go, depth experiments, and the folded policy export.
- [`neural/experiments/go7/`](neural/experiments/go7/README.md): 7×7 Go training, evaluation, and folded policy export.
- [`queuennect4/`](queuennect4/README.md): reusable game rules, search opponents and evaluation tools; generated NN experiment data was retired.

The builder separates `BinaryAffine`, `MonotonicActivation`, `EncodeBits` and `Ternary`. Binary arithmetic accepts only binary logical inputs. Feeding a multilevel value directly into it is an error; conversion must be declared. Export merges compatible binary stages, including their activation tails, and compatible ternary stages. Engine changes, explicit bit encoders without placed hardware, and incompatible sparse schedules produce named interfaces rather than silent conversions or unnecessary splits.

Dense binary exports use the [fast parallel snake](binary/SNAKE.md) by default.
Choose `--slow` for a compact nine-block turn. Each design has its own
weight order. Paste the full machine when switching between them.
The native ternary ROM and mixed-section exporters use `mcnn-network-export --sections`.

The classifier's screen and 4 Hz clock lever share the south end with its
analog outputs. Turn the lever on to run and off to stop.

The default [12×12 classifier](letters/HEX_MODEL.md) matches the reference paste position. [Download Fast](letters/exports/12x12_digits/12x12_digits.schem) or [Slow](letters/exports/12x12_digits/12x12_digits_slow.schem). Look north to draw. For a previous east-facing installation use `--facing east`. See the [placement and patch guide](letters/README.md#pasting-and-swapping-weights).

Run:

```sh
uv run --project letters mcnn-letters serve
uv run --project letters mcnn-letters export
uv run --project letters mcnn-letters train --steps 900 --validation-every 150
```

The webapp defaults to http://127.0.0.1:8766/. Current exports are in `letters/exports/`. See [the builder contract](neural/README.md) for interfaces and [the model catalog](letters/HEX_MODEL.md) for measured accuracy and conditional timing.

Run engine suites separately to avoid the legacy `scripts` package names colliding:

```sh
uv run --project binary pytest binary/tests
uv run --project ternary pytest ternary/tests
uv run --project shared pytest shared/tests
node ternary/tests/playground.test.mjs
uv run --project letters pytest neural/tests letters/tests
```

[Retired experiments](EXPERIMENTS.md) are summarized briefly. Superseded checkpoints, sweep outputs and raw dataset caches were removed; working models, current data, user records and reusable libraries remain.
