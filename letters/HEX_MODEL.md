# Folded 12×12 hex classifiers

## Latest grid-trained model

The [current screen schematic](exports/binary128_grid_r5-v2/binary128_grid_r5_screen.schem)
uses the 144 → 128 → 16 folded circuit. The checkpoint uses prompt-balanced
sampling, capped hard-example weights on authored drawings, and small shape
variants. Its exact [training recipe](models/binary128_grid_r5/training_source.json)
includes the one-point output-bias adjustment applied after training.

| Checkpoint | Scanned validation | Drawing validation | Separate personal check | Full scanned test |
| --- | ---: | ---: | ---: | ---: |
| Previous grid-trained | 5,541/5,897 | 57/71 | 11/18 | 9,400/10,368 |
| Latest grid-trained | 5,564/5,897 | 63/71 | 11/18 | 9,437/10,368 |

The personal check and scanned test were evaluated after selecting the
checkpoint on validation.

## Original folded baseline · binary128

Use the [binary128 v2 schematic](exports/binary128-v2/binary128.schem) for the
12×12 display. It has one **128-neuron binary hidden layer**, 16 direct hex
outputs, and integer weights in **[-15, 15]**. It occupies **155 × 132 × 33
blocks** and uses **167,884 placed blocks**. All 16 class scores matched
the checkpoint on six Minecraft inputs after reset. The slowest tested
frame settled by **423 RT (42.3 seconds at 20 TPS)**, measured from the
first input update to the analog outputs.

| Hidden width | Scanned validation | Human validation |
| --- | ---: | ---: |
| 112 | 93.78% | 10/13 |
| **128** | **94.84%** | **10/13** |
| 144 | 94.51% | 10/13 |

The selected 128-wide refinement scores **94.43%** (9,344/9,895) on the
teacher-agreed test and **91.21%** (9,457/10,368) on the full test. The three
initial runs used matched settings and selected by scanned validation.
The table reports the best checkpoint per width, including follow-up
refinement runs for 112 and 128.

The [manifest](exports/binary128-v2/binary128.manifest.json) lists lever
positions, launch phases, and analog output coordinates. The
[typed checkpoint](models/binary128/network.json) and
[layout plan](models/binary128/layout.json) reproduce the export.

The [guarded schematic](exports/binary128-v2/binary128_guarded.schem) uses
the same checkpoint. Its [manifest](exports/binary128-v2/binary128_guarded.manifest.json)
gives the data pins, clock terminal, and output launch phases. Regenerate
it with `uv run --project letters mcnn-letters export --model binary128 --input-guard`.
The guard launches the first input 8 RT after the clock falls. The 423 RT
measurement above starts at the first input update. The guarded build has
an estimated 431 RT latency from the clock edge, and its bounding box is
155 × 134 × 33 blocks.

The [screen schematic](exports/binary128-v2/binary128_screen.schem) adds a
12×12 block-placement input and the built-in clock. Its
[port map](exports/binary128-v2/binary128_screen.manifest.json) shows where
to place each block against the west-facing observer grid and how the
diagonal drops map into the classifier. Isolated straight runs near the
guard replace pairs of relays with a solid block and copper bulb. The longest
12×12 pixel-to-guard data path is modeled at 76 RT. The powered clock lever
pauses inference. Before the first run, start with an empty screen and reset
the input and handoff bulbs
to unlit. Wait for the guard to initialize while paused.

```sh
uv run --project letters mcnn-letters export --model binary128 --with-input-screen
```

## Smaller displays

| Display and model | Architecture | Teacher-pruned test | Full test | Exported blocks | Estimated runtime |
|---|---|---:|---:|---:|---:|
| 10×10 binary | 100 → 56 binary → 16 scores | 85.34% | 82.43% | 49,371 | 20.8 s |
| 8×8 binary | 64 → 56 binary → 16 scores | 81.62% | 78.93% | 36,327 | 17.2 s |
| 8×8 hybrid | 64 → 40 binary → 16 ternary class scores | 75.73% | 73.23% | 28,746* | 55.6 s |

All class scores range from 0 to 15. The binary models each export as one connected schematic in `exports/binary10/` and `exports/binary8/`. The final activation tails expose the class scores as surviving stages.

Selection compared 24, 40, 48 and 56 binary hidden neurons and 24 and 40 hybrid hidden neurons. Within each group, the selected model had the fewest exported non-air blocks among candidates within one percentage point of the best scanned validation. The 40-neuron binary models used 35,340 blocks at 10×10 and 25,808 blocks at 8×8, with scanned validation 1.45 and 2.44 percentage points below the respective selected models. Both selected binary models use exact pixel-area coverage when resizing source rasters. The selected hybrid uses the existing adaptive-area resize. Test labels and the teacher agreement filter come from the same 12×12 source benchmark.

*The hybrid block count includes the binary layer and ROM. The existing ternary compute engine and its input wiring add to that footprint. The hybrid export in `exports/hybrid8/` supplies 40 single-bit features in logical neuron order. Feed them to the 40-wide ternary engine as strengths 0 or 1, using the engine's logical-to-physical ordering. The ROM uses 41 weight cycles and 16 active class outputs, in 0–9 then A–F order. The export manifest marks the handoff as external.

The runtime figures are planning estimates. Selection details and measured schematic dimensions are in `models/small-display-comparison.json`.

## 10×10 digits only

`digits10` recognizes 0–9 using 100 binary pixels, 48 binary hidden neurons and ten class scores in 0–15. It scores 92.06% on the teacher-pruned digit test (5,754/6,250) and 90.42% on the full digit test (5,859/6,480). The pruned subset uses teacher agreement on the original 12×12 rasters.

The connected schematic in `exports/digits10/part-00-binary.schem` contains 39,943 non-air blocks and has an estimated runtime of 20.0 seconds. The final survival-count readout uses the same interface as the hexadecimal model. The selected 48-neuron model had the smallest export within one percentage point of the best scanned digit validation result across widths 24, 32, 40, 48 and 56. Trial results are in `models/digits10/metrics.json`.
