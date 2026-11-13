# Threshold-subtraction debug

`network.schem` includes the existing two-input affine circuit and four three-stage activation rows. `network.activation.schem` contains only the activation tail, placed at local origin (0,0,0); its matching anchor in the full circuit is (4,0,0). Count only main activation comparators. There is no count-to-hex readout.

| Binary inputs | Row 0 | Row 1 | Row 2 | Row 3 |
|---|---:|---:|---:|---:|
| 0,0 | 0 | 0 | 1 | 1 |
| 0,1 | 0 | 0 | 1 | 1 |
| 1,0 | 2 | 3 | 1 | 1 |
| 1,1 | 2 | 2 | 1 | 1 |

Row 0: sum 9*x0, thresholds 3,7,10, subtraction shelves 3,4,3. Row 1: sum 15*x0-x1, thresholds 0,0,14; equality at 14 produces two surviving comparators. Row 2 tests an always-on first threshold: the export raises its initial bias to 1, allowing shelves 0,1,1 for original thresholds -1,0,1. Row 3 tests exact equality with sum 2 and thresholds 1,2,3.

Use the full circuit for the negative-threshold bias test; the tail-only overlay requires the documented initial bias constants. All shelves are named by their programmed strength. No in-game timing or physics simulation is claimed.
