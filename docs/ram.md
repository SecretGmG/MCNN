# Event RAM

The event RAM streams values from right to left. Role-colored value circuits
stack vertically, one per four-neuron slice, while every slice shares one blue
timing and opcode lane.

Value-cell supports are color-coded by stream role: lime terracotta for
weights, green terracotta for biases, brown terracotta for thresholds, and red
terracotta for the final reset/handoff event.

## Events

Each event emits a one-RT opcode pulse on its rising edge and holds its value
for `2`, `4`, `6`, or `8 RT`. The opcode observers and their launch repeaters
sit in the leading column of the two-column event module; putting them in the
trailing column shifts the control pulse one event boundary late.

| Bits | Meaning |
| --- | --- |
| `00` | keep the current datapath mode |
| `01` | apply the current packed weight byte |
| `10` | begin activation |
| `11` | end activation, clear, and hand off |

The timing path contributes one fixed RT. Event durations therefore use
module-local repeater pairs `block+1`, `2+1`, `4+1`, and `4+3`. A module owns
the timing positions at its center and center plus one; assigning the second
delay to the next module breaks transitions between unlike durations.

## Values

The accumulator resets to 512. A logical bias `b` is sent as subtraction
operand `512+b`. Bias and threshold operands use barrel signal

```text
signal = operand + 30
```

so their ordinary encodable operand range is `0..1357`. The final event is a
special saturated clear: operand `1372` is stored at the maximum signal
strength `1387` and held for 8 RT. This immediately exhausts any valid
accumulator value while the end/reset state is asserted.

A packed weight byte `B` uses a different offset:

```text
stored signal = B + 30
decoder input = B + 15
```

The byte range `0..255` therefore uses barrel strengths `30..285`. Its bit
layout is `NNNNPPPP`. Reading each neuron as `(add, subtract)` gives `00=0`,
`10=+1`, `01=-1`, with `11` forbidden in trained networks.

## Layer Stream

One layer is serialized in this order:

```text
01  one packed byte per shifter cycle           8 RT each
10  bias for neuron 0                            2 RT
00  biases for neurons 1..3                      2 RT each
00  threshold subtraction 1..q-1                 2 RT per neuron
11  maximum clear operand and layer handoff      8 RT
```

The model shares each post-bias threshold across the four neurons in a slice,
so its four equal 2-RT slots compress to one 8-RT hold. Independent biases
remain four slots. The RAM compiler can also represent independent threshold
values; sharing is a model constraint chosen for compactness.

Each byte is assembled pair by pair from the source schedule documented in
[minecraft_network.md](minecraft_network.md). A bubble contributes pair `00`;
the remaining pairs in that same byte continue to carry ordinary weights.

## Stacking and Compression

One timing column contains the complete vertical value vector. Adjacent
columns can merge only when every slice has the same encoded signal, the opcode
boundary permits reuse, and the combined duration is at most 8 RT. Weight and
activation-start opcodes remain explicit even when values repeat.

Save any `MinecraftNetwork` with `network.save(...)`, then export it with:

```bash
uv run python -m scripts.export_ram path/to/network.pt
```

The command writes a stacked `.schem` and a JSON manifest with event times,
opcodes, operands, encoded signals, timing, and physicality checks.
Optional signs can be attached without writing a task-specific exporter:

```bash
uv run python -m scripts.export_ram path/to/network.pt \
  --sign 'Network ROM|16 inputs|16 outputs|dense layer' \
  --sign 'Runtime|264 RT|26.4 seconds|incl. handoff'
```

For an anchored, paste-ready ROM, use the consolidated exporter. Sign text is
optional; each supplied four-line tuple is placed automatically on the next
available module of the top value lane and recorded in the manifest:

```python
from mcnn import compile_network_stacked_ram, save_rom

program = compile_network_stacked_ram(network)
save_rom(
    output_dir,
    "network_rom",
    program,
    manifest,
    sign_texts=(
        ("Network ROM", "16 inputs", "16 outputs", "dense layer"),
        ("Runtime", "264 RT", "26.4 seconds", "incl. handoff"),
    ),
)
```
