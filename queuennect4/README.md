# Queuennect 4 tools

Reusable exact game rules, a dependency-free Rust alpha-beta opponent, random/tactical bots, paired tournaments, frozen tactical suites and an external-policy protocol. The NN competition trials were unsuccessful; generated training data, model runs and reports were removed. Their outcome is recorded briefly in [the retired-experiment notes](../EXPERIMENTS.md).

```sh
uv run --project queuennect4 mcnn-q4 build-search
uv run --project queuennect4 mcnn-q4 round-robin --pairs 100 --output /tmp/q4-match
uv run --project queuennect4 mcnn-q4 evaluate-suite queuennect4/artifacts/tactical-suite.json --output /tmp/q4-suite
```

The existing optional neural registry/training tools remain reusable library APIs; their old generated artifacts are gone. Shared engine components come from `mcnn-neural`. New hardware composition uses its typed builder; old benchmark code is not a second schematic exporter.

Tests cover bottom insertion, simultaneous-win resolution, exact search, process isolation and evaluation. Test fixtures and the tactical suite remain available.
