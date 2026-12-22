"""Check the actual schematics and logical/physical input equivalence."""

import hashlib
import json
import re
from pathlib import Path

import torch
from mcnn_neural import Network
from mcnn_neural.folded import complement_inputs, idle_low_network
from mcschematic import MCSchematic

root = Path(__file__).resolve().parents[2]
full = MCSchematic(str(root / "exports/12x12_digits/12x12_digits.schem"))
patch = MCSchematic(str(root / "exports/12x12_digits/12x12_digits_weights_only.schem"))
old = MCSchematic(
    str(root / "artifacts/hex12_strokes/baseline/12x12_digits_baseline.schem")
)


def wiring_state(state):
    if state.startswith(("minecraft:comparator[", "minecraft:repeater[")):
        state = state.split("{")[0]
        state = re.sub(r",powered=(true|false)", "", state)
    return state


def wiring_hash(s):
    rows = sorted(
        (p, wiring_state(s.getBlockDataAt(p)))
        for p in s.getStructure().getBlockStates()
        if not s.getBlockDataAt(p).startswith("minecraft:chiseled_bookshelf")
    )
    return hashlib.sha256(repr(rows).encode()).hexdigest()


assert wiring_hash(full) == wiring_hash(old), "Non-parameter hardware changed"
positions = list(patch.getStructure().getBlockStates())
assert positions and all(
    patch.getBlockDataAt(p).startswith("minecraft:chiseled_bookshelf")
    for p in positions
)
assert all(patch.getBlockDataAt(p) == full.getBlockDataAt(p) for p in positions)
bulbs = [
    full.getBlockDataAt(p)
    for p in full.getStructure().getBlockStates()
    if "copper_bulb" in full.getBlockDataAt(p)
]
assert all("lit=false" in b for b in bulbs)
graph = Network.load(root / "models/12x12_digits/network.json")
physical = idle_low_network(complement_inputs(graph))
rng = torch.Generator().manual_seed(809)
rows = torch.cat(
    (
        torch.zeros(1, 144, dtype=torch.long),
        torch.ones(1, 144, dtype=torch.long),
        torch.randint(2, (64, 144), generator=rng),
    )
)
for row in rows.tolist():
    assert physical.evaluate([1 - x for x in row]) == graph.evaluate(row)
assert graph.evaluate([0] * 144) == [0] * 16
out = {
    "structural_wiring_unchanged": True,
    "comparison_excludes_cached_comparator_outputs_and_repeater_power": True,
    "wiring_sha256": wiring_hash(full),
    "patch_shelves_checked": len(positions),
    "all_bulbs_initially_unlit": True,
    "logical_physical_cases_checked": len(rows),
    "blank_scores": graph.evaluate([0] * 144),
    "full_screen_scores": graph.evaluate([1] * 144),
    "minecraft_simulation_rerun": False,
}
(root / "artifacts/hex12_strokes/verification.json").write_text(
    json.dumps(out, indent=2) + "\n"
)
print(out)
