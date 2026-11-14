# Recommended model: binary64

The 12×12 input recognizes digits 0–9 and uppercase A–F. Architecture:

```text
144 binary pixels → 64 binary step neurons (0/1) → 16 monotonic class scores (0..15)
```

All hidden signals are single bits. Each hidden neuron has exactly one learned threshold. Each final class score has 15 ordered thresholds. There is no bit encoder between layers. Both dense layers and activation tails, including the hidden normalization and routing, are in `exports/binary64/part_00_binary.schem`. The user supplies the final survival-count readout.

| Metric | Result |
|---|---:|
| Teacher-agreed scanned validation | 91.03% (5368/5897) |
| Human validation | 9/13 |
| Teacher-agreed test | 91.05% (9009/9895) |
| Full test | 87.86% (9109/10368) |
| Logical weights | 10,240 |
| Conditional runtime | 26.0 s |

Selection compared 48 and 64 strictly binary neurons, then refined the better 64-neuron checkpoint at a lower learning rate. Candidates had to reach 90% scanned validation, then selection used 80% scanned and 20% human validation accuracy. Only the selected checkpoint was evaluated on test images. Test/personal images did not train or select these weights. The 48-neuron run reached 89.44% scanned validation and 9/13 human validation.

Training initialized the dense weights from previous models, changed the hidden quantizer to one bit, then retrained; it did not claim to preserve the old two-bit model's predictions. Exact final weights, trainable shadow, architecture, training recipe, metrics and typed network are in `models/binary64/`. The comparison report is `artifacts/hex12-clean/training/binary-hidden/report.json`.

The benchmark is the fixed reused teacher-agreed test; filtering makes the task easier, and 13 human validation drawings are a small diagnostic. The runtime remains a planning estimate: activation/readout propagation, physical transport and reset have not been timed in Minecraft.

## Folded v2 export

The [v2 schematic](exports/binary64-v2/binary64.schem) uses the same
`binary64` checkpoint. Its bounding box is **155 × 68 × 33 blocks**, with
**81,644 placed blocks**. Yellow marks the 180° fold. The orange end-cap
turns the residual toward negative z. Adjacent rows share a column and
interlace their subtraction stages.
The lime threshold and decoder chains turn the active comparator count into
one **0–15 signal strength per class**. The class selector is external.

The [manifest](exports/binary64-v2/binary64.manifest.json) gives the input levers,
launch phases, interlayer permutation, threshold taps, and final 16 analog output
coordinates. Start with all inputs off and verify the handoff bulbs are unlit
after paste and reset. Hold each input bit until it changes.

Minecraft Java 1.21.11 produced all 16 possible strengths in a dedicated
decoder test. In a separate classifier test, all 16 scores matched the
checkpoint on five inputs, sampled at 405 RT. The local paste generated
updates, and the test required a separate handoff reset before inference.

Regenerate from the repository root:

```sh
uv run --project letters python letters/scripts/export_folded_classifier.py letters/models/binary64/network.json letters/exports/binary64-v2/binary64.schem
```

## Older software references

`balanced48`, `compact40`, `hex64`, `scores3` and `reference64` have **two-bit hidden features**, not binary hidden neurons. They remain available for comparison, explicitly labeled as requiring an encoder. Their previous higher scores do not describe a directly connected binary-hidden circuit. `reference64` also exceeds the final activation export limit. Earlier nonuniform-threshold fine-tuning of the two-bit model improved a small human validation set but slightly reduced scanned validation; it was not adopted.

## Smaller displays

| Display and model | Architecture | Teacher-pruned test | Full test | Exported blocks | Estimated runtime |
|---|---|---:|---:|---:|---:|
| 10×10 binary | 100 → 56 binary → 16 scores | 85.34% | 82.43% | 49,371 | 20.8 s |
| 8×8 binary | 64 → 56 binary → 16 scores | 81.62% | 78.93% | 36,327 | 17.2 s |
| 8×8 hybrid | 64 → 40 binary → 16 ternary class scores | 75.73% | 73.23% | 28,746* | 55.6 s |

All class scores range from 0 to 15. The binary models each export as one connected schematic in `exports/binary10/` and `exports/binary8/`. The final survival-count readout uses the same interface as binary64. The model picker switches the drawing grid to the selected resolution.

Selection compared 24, 40, 48 and 56 binary hidden neurons and 24 and 40 hybrid hidden neurons. Within each group, the selected model had the fewest exported non-air blocks among candidates within one percentage point of the best scanned validation. The 40-neuron binary models used 35,340 blocks at 10×10 and 25,808 blocks at 8×8, with scanned validation 1.45 and 2.44 percentage points below the respective selected models. Both selected binary models use exact pixel-area coverage when resizing source rasters. The selected hybrid uses the existing adaptive-area resize. Test labels and the teacher agreement filter come from the same 12×12 source benchmark.

*The hybrid block count includes the binary layer and ROM. The existing ternary compute engine and its input wiring add to that footprint. The hybrid export in `exports/hybrid8/` supplies 40 single-bit features in logical neuron order. Feed them to the 40-wide ternary engine as strengths 0 or 1, using the engine's logical-to-physical ordering. The ROM uses 41 weight cycles and 16 active class outputs, in 0–9 then A–F order. The export manifest marks the handoff as external.

The runtime figures are planning estimates. Selection details and measured schematic dimensions are in `models/small-display-comparison.json`.

## 10×10 digits only

`digits10` recognizes 0–9 using 100 binary pixels, 48 binary hidden neurons and ten class scores in 0–15. It scores 92.06% on the teacher-pruned digit test (5,754/6,250) and 90.42% on the full digit test (5,859/6,480). The pruned subset uses teacher agreement on the original 12×12 rasters.

The connected schematic in `exports/digits10/part-00-binary.schem` contains 39,943 non-air blocks and has an estimated runtime of 20.0 seconds. The final survival-count readout uses the same interface as the hexadecimal model. The selected 48-neuron model had the smallest export within one percentage point of the best scanned digit validation result across widths 24, 32, 40, 48 and 56. Trial results are in `models/digits10/metrics.json`. Select **Digits 0–9** in the webapp.
