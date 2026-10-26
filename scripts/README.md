# Commands

Commands are grouped by the problem they operate on:

- `scripts.mnist`: digit training and evaluation
- `scripts.go`: 7x7 Go data generation, training, evaluation, and play
- `scripts.connect4`: Connect Four data generation, training, evaluation, and play
- `scripts.hex`: 16x16 hexadecimal classifier training
- `scripts.common`: model-agnostic export and shared command infrastructure

Run commands as modules from the repository root:

```bash
uv run python -m scripts.mnist.train --help
uv run python -m scripts.go.train_policy --help
uv run python -m scripts.connect4.train_policy --help
uv run python -m scripts.hex.train --help
```

The unified local game app uses both retained one-pass policies:

```bash
uv run python -m scripts.play
```

`mcnn.policy_training` contains the shared relaxed-to-exact optimization
helpers. `mcnn.policy_model.MinecraftPolicyModel` is the shared physical policy
definition used by both games.

The general dense-model schematic exporter is independent of any dataset:

```bash
uv run python -m scripts.common.export_schematic \
  artifacts/shift_digits_64_64_10/model.pt
```
