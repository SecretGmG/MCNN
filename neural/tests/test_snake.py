import json
from itertools import product

import mcschematic
import nbtlib
import pytest
from mcnn_binary.snake import _row_plan, assemble, guard, phase, route
from mcnn_binary.v2.folded import _plan
from mcnn_binary.v2.stack import plan_stack

from mcnn_neural.binary_export import export_binary
from mcnn_neural.builder import BinaryAffine, MonotonicActivation, Network, Signal
from mcnn_neural.cli import main as export_main
from mcnn_neural.snake import export_snake, lower


@pytest.mark.parametrize("n", [4, 8, 12, 16, 20, 32, 64, 128, 144, 256])
def test_slow_frame_alignment(n):
    blocks, lanes, start = route(n, fast=False)
    assert start == 3 * n // 2 + 4
    assert [lane["row"] for lane in lanes] == [i ^ 1 for i in range(n)]
    for i, lane in enumerate(lanes):
        x, y, z = lane["terminal"]
        assert "copper_bulb" in blocks[x, y, z]
        assert "torch" in blocks[lane["probe"]]
        row = lane["row"]
        height = row + lane["rise"]
        source_x = lane["source"][0]
        horizontal = max(1, x - source_x) + lane["rise"]
        vertical = sum("observer" in blocks[x, k, z] for k in range(-1, height + 1))
        assert row + horizontal + vertical + lane["receiver"] == start + phase(n, i)
        assert all(
            (x + k) % 2 == 1 for k in range(height) if "copper_bulb" in blocks[x, k, z]
        )
    assert not any("trapdoor" in state for state in blocks.values())


def test_clock_and_gate_timing():
    g = guard(8)
    assert [p.clock_tap_gt for p in g.ports] == [10, 18, 8, 16, 6, 14, 4, 12]
    assert g.manifest()["clock_period_gt"] == 5
    assert "repeater" in g.blocks[10, -10, 3]
    assert "lever" in g.blocks[g.run_switch]
    assert all((i ^ 1, -10, 0) == p.data for i, p in enumerate(g.ports))


def test_signed_rails():
    for y in (0, 1):
        weights = [-15, 15, 1, -1, 12, -7, 0, 3]
        bias = -3
        off, s, t = _row_plan(weights, bias, y)
        strengths, _, _ = _plan(weights, bias, y)
        active = strengths if y % 2 else [15] * 8
        for bits in product((0, 1), repeat=8):
            v = [a if b else o for a, b, o in zip(active, bits, off)]
            score = max(0, t - sum(v[1::2]) - max(0, s - sum(v[::2])))
            assert score == max(0, bias + sum(w * b for w, b in zip(weights, bits)))


def sample():
    model = Network(Signal(8), metadata={"image": [2, 4]})
    for k, (inputs, outputs) in enumerate([(8, 4), (4, 12), (12, 3)]):
        w = tuple(
            tuple((x + 2 * y) % 9 - 4 for x in range(inputs)) for y in range(outputs)
        )
        model.add(BinaryAffine(f"w{k}", w, tuple(range(outputs))))
        thresholds = tuple(range(15)) if k == 2 else (0,)
        model.add(MonotonicActivation(f"a{k}", (thresholds,) * outputs))
    return model


@pytest.mark.parametrize("variant", ["fast", "slow"])
def test_alternating_walls_and_shelf_patch(tmp_path, variant):
    net = sample()
    blocks, m = lower(net, screen=True, variant=variant)
    assert len(m["input_screen"]["pixels"]) == 8
    assert m["variant"] == variant
    assert m["orders"][1] == ([3, 1, 0, 2] if variant == "fast" else [1, 0, 3, 2])
    assert m["pitch"] == (9 if variant == "slow" else 11)
    assert [
        blocks[row[0]].split("facing=")[1].split(",")[0] for row in m["outputs"]
    ] == ["south", "north", "south"]
    assert len(m["analog_outputs"]) == 3
    assert all(len(row) == 15 for row in m["analog_taps"])
    path, metadata = export_snake(
        net, tmp_path / "patch", variant=variant, screen=True, weights_only=True
    )
    patch = mcschematic.MCSchematic(str(path))
    props = json.loads(metadata.read_text())
    positions = {
        p
        for p in patch.getStructure().getBlockStates()
        if "bookshelf" in patch.getBlockDataAt(p)
    }
    shelves = {p for p, v in blocks.items() if "bookshelf" in v}
    # Read the WorldEdit offset independently from the loading library.
    offset = tuple(map(int, nbtlib.load(path)["Offset"]))
    assert (
        offset == tuple(props["paste_offset"]) == tuple(min(c) for c in zip(*shelves))
    )
    delta = tuple(min(c) - min(d) for c, d in zip(zip(*shelves), zip(*positions)))
    assert {tuple(a + b for a, b in zip(p, delta)) for p in positions} == shelves
    assert props["placed_blocks"] == len(shelves)
    assert props["paste_origin"] == [0, 0, 0]


def test_bad_dimensions_and_live_idle_tap_rejected():
    with pytest.raises(ValueError, match="multiple"):
        route(6)
    with pytest.raises(ValueError, match="idle low"):
        assemble([([[0] * 4] * 4, [1] * 4), ([[0] * 4], [0])])


@pytest.mark.parametrize("screen", [False, True])
@pytest.mark.parametrize("variant", ["fast", "slow"])
def test_decoded_hardware_matches_typed_network(screen, variant):
    """Reconstruct both operand chains directly from their actual shelf NBT."""
    net = sample()
    blocks, m = lower(net, screen=screen, variant=variant)

    sx, sy, sz = m["first_tower"]

    def shelf(x, y, z):
        pos = (z + sx, y + sy, x + sz) if screen else (x, y, z)
        state = blocks[pos]
        return int(state.split("last_interacted_slot:")[1].split(",")[0]) + 1

    for bits in product((0, 1), repeat=8):
        v = [1 - b for b in bits] if screen else list(bits)
        for j, rows in enumerate(m["outputs"]):
            step = (-1) ** j
            probe = m["probes"][j][0]
            origin = probe[2] - sz if screen else probe[0]
            z = m["pitch"] * j
            v = [v[i] for i in m["orders"][j]]
            scores = []
            for y in range(len(rows)):
                values = []
                for bank in (0, 1):
                    source = origin + step * (len(v) - 1 + (bank ^ (y % 2)))
                    value = shelf(source, y, z + 6 * bank)
                    for i in range(bank, len(v), 2):
                        x = origin + step * (i ^ (y % 2))
                        value -= shelf(x, y, z + 3) if v[i] == y % 2 else 15
                    values.append(max(0, value))
                margin = max(0, values[1] - values[0])
                score = int(margin > 0)
                if j == len(m["outputs"]) - 1:
                    for tx, ty, tz in m["analog_taps"][y][1:]:
                        margin -= (
                            shelf(tz - sz, ty - sy, tx - sx - 2)
                            if screen
                            else shelf(tx, ty, tz - 2)
                        )
                        score += int(margin > 0)
                scores.append(score)
            v = scores
        assert v == net.evaluate(bits)


@pytest.mark.parametrize("rows,cols", [(1, 4), (2, 4), (4, 3), (12, 12)])
def test_clock_side_screen_from_player_view(rows, cols):
    n = rows * cols
    stages = [([[1] * n] * 4, [0] * 4), ([[1] * 4], [0])]
    for fast in (True, False):
        blocks, m = assemble(stages, screen_shape=(rows, cols), fast=fast)
        for j, p in enumerate(m["input_screen"]["pixels"]):
            x, y, z = p["position"]
            r, c = divmod(j, cols)
            # Facing west, left is south. Trace the actual observer row to the drop.
            assert (x, y, z) == (n + 3, 18 + rows - 1 - r, -6 - c)
            assert "facing=east" in blocks[x - 1, y, z]
            while (x - 1, y, z) in blocks:
                x -= 1
            assert (x, y - 1, z) in blocks
            lane = x ^ 1
            assert p["terminal_bulb"] == (x, -10, -1)
            assert m["orders"][0][lane] == j
            assert p["guard_lane"] == lane
            assert m["switch"][0] >= n


def test_default_command_and_range_compatibility(tmp_path):
    graph = Network(Signal(8), metadata={"image": [2, 4]})
    for k in range(2):
        graph.add(BinaryAffine(f"w{k}", ((1, -1) * 4,) * 8, (0,) * 8))
        graph.add(MonotonicActivation(f"a{k}", ((0,),) * 8))
    checkpoint = graph.save(tmp_path / "network.json")
    plan = plan_stack((8, 8, 8), output_max=1)
    (tmp_path / "layout.json").write_text(json.dumps(plan.to_dict()))

    def spec(*args):
        export_main([str(checkpoint), "--output", str(tmp_path / "out.schem"), *args])
        return json.loads((tmp_path / "out.manifest.json").read_text())

    assert route(8)[-1] == 9
    assert assemble([([[1] * 8] * 8, [0] * 8)] * 2)[1]["pitch"] == 11
    result = spec()
    assert result["routes"][0]["start"] == 9 and result["pitch"] == 11
    assert result["variant"] == "fast" and result["handoff"] == "aligned_rail"
    assert "switch" not in result
    assert spec("--fast") == result
    slow = spec("--slow")
    assert slow["variant"] == "slow" and slow["routes"][0]["start"] == 16
    assert slow["pitch"] == 9 and slow["handoff"] == "observer"
    with pytest.raises(SystemExit):
        spec("--fast", "--slow")
    for stale in ("--aligned", "--quiet", "--folded-v2"):
        with pytest.raises(SystemExit):
            spec(stale)
        with pytest.raises(ValueError, match="fast or slow"):
            lower(graph, variant=stale[2:].replace("-", "_"))
    screen = spec("--with-input-screen")
    assert screen["handoff"] == "aligned_rail"
    assert screen["orders"][0] == [1, 0, 3, 2, 5, 4, 7, 6]
    assert screen["switch"] == [-13, -25, -6]
    assert screen["facing"] == "south"
    assert spec("--with-input-screen", "--facing", "south") == screen
    east = spec("--with-input-screen", "--facing", "east")
    assert east["orders"][0] == [2, 3, 0, 1, 6, 7, 4, 5]
    assert east["first_tower"] == [0, 0, 0]
    assert east["layout_id"] != screen["layout_id"]
    with pytest.raises(ValueError, match="training plan"):
        export_binary(graph, tmp_path / "bad", layout=plan_stack((4, 8, 8)))
    full = plan_stack((8, 8, 8), output_max=1, full_weight_range=True)
    (tmp_path / "layout.json").write_text(json.dumps(full.to_dict()))
    for args in ((), ("--fast",), ("--slow",)):
        with pytest.raises(ValueError, match="Full-range"):
            spec(*args)


@pytest.mark.parametrize("n", [4, 8, 12, 16, 20, 28, 32, 64, 128, 144, 256])
def test_fast_turn(n):
    blocks, lanes, start = route(n)
    assert sorted(lane["row"] for lane in lanes) == list(range(n))
    assert lanes[n - 2]["row"] == lanes[n - 2]["phase"] == 0
    assert start <= n + 4
    assert start == {4: 8, 8: 9, 12: 12}.get(n, n // 2 + 5 + (n - 2) // 26)
    if n == 128:
        assert sorted(lane["row"] for lane in lanes if lane["pitch"] == 26) == list(
            range(114, 128)
        )
        assert [lane["row"] for lane in lanes[:2]] == [126, 127]
        assert all("glass" in blocks[4, k, z] for k, z in [(113, 2), (114, 3)])
    for i, lane in enumerate(lanes):
        x, _, z = lane["terminal"]
        x0, y, _ = lane["source"]
        assert lane["physical"] == i == n - 1 - (x ^ 1)
        assert y == lane["row"]
        assert "copper_bulb" in blocks[lane["terminal"]]
        assert "torch" in blocks[lane["probe"]]
        h = y + lane["rise"]
        deck = lane["deck"]
        if deck == 0:
            horizontal = h + 3
        elif deck == 1:
            horizontal = max(1, x - x0) + lane["rise"]
        else:
            end = lane["rail_end"]
            pitch = lane["pitch"]
            assert pitch in (10, 26)
            # Verify the actual booster columns and signal limits, including
            # the clipped span at the tap and the observer tail at the bend.
            wire = rail = 0
            for k in range(x0, end + 1):
                block = blocks[k, y, deck]
                assert ("observer" in block) == ((k + 2) % pitch == 0)
                wire = wire + 1 if "redstone_wire" in block else 0
                rail = rail + 1 if "powered_rail" in block else 0
                assert wire <= 15 and rail <= 9
                if wire:
                    assert pitch == 26
                    assert (k, y - 1, deck) in blocks
            horizontal = (
                (4 if deck == 3 else 2)
                + sum("observer" in blocks[k, y, deck] for k in range(x0, end + 1))
                + sum("observer" in blocks[k, y, 2] for k in range(end + 1, x - 1))
            )
        vertical = sum("observer" in blocks[x, k, z] for k in range(-2, h + 1))
        if deck == 1 and "observer" in blocks[x, h, 2]:
            vertical += 1
        assert lane["receiver"] == 3 + i % 2
        assert lane["receiver"] == 1 + sum(
            "comparator" in blocks[x, -3, k] for k in range(4, lane["probe"][2])
        )
        assert horizontal == lane["horizontal"]
        assert y + horizontal + vertical + lane["receiver"] == start + phase(n, i)


def test_fast_mirrored_rails_and_interfaces():
    n = 16
    stages = [([[int(i == j) for i in range(n)] for j in range(n)], [0] * n)] * 3
    blocks, m = assemble(stages, screen_shape=(4, 4))
    assert (blocks, m) == assemble(stages, fast=True, screen_shape=(4, 4))
    _, slow = assemble(stages, fast=False, screen_shape=(4, 4))
    for key in ("switch", "inputs", "frame_period_gt"):
        assert m[key] == slow[key]
    assert (m["pitch"], slow["pitch"]) == (11, 9)
    assert (
        m["last_result_rt_from_first_input_torch"]
        < slow["last_result_rt_from_first_input_torch"]
    )
    # Only the turns use horizontal rails. The guard and screen have their own tracks.
    rails = [
        state
        for (_, y, z), state in blocks.items()
        if y >= 0 and z in (8, 9, 19, 20) and "powered_rail" in state
    ]
    assert rails and all("shape=east_west" in state for state in rails)
    for j, turn in enumerate(m["routes"]):
        assert m["orders"][j + 1] == [lane["row"] for lane in turn["lanes"]]
        for lane in turn["lanes"]:
            assert lane["source"] == m["outputs"][j][lane["row"]]


@pytest.mark.parametrize("variant", ["fast", "slow"])
@pytest.mark.parametrize("facing", ["south", "east", "north", "west"])
def test_screen_orientation_and_ports(variant, facing):
    blocks, m = lower(sample(), screen=True, variant=variant, facing=facing)
    assert m["facing"] == facing
    assert m["switch"] == m["input_guard"]["run_switch"]
    assert "facing=" + facing in blocks[m["switch"]]
    assert "lever" in blocks[m["switch"]]
    assert m["clock"] == m["input_guard"]["clock_output"]
    direction = {"south": (1, 0), "east": (0, -1), "north": (-1, 0), "west": (0, 1)}[
        facing
    ]
    x, y, z = m["inputs"][0]
    assert m["inputs"][1] == (x + direction[0], y, z + direction[1])
    for i, pixel in enumerate(m["input_screen"]["pixels"]):
        assert pixel["position"] == m["inputs"][i]
        assert m["orders"][0][pixel["guard_lane"]] == i
        assert "bulb" in blocks[pixel["terminal_bulb"]]
    for row in m["analog_taps"]:
        for p in row:
            assert "comparator" in blocks[p]
    for turn in m["routes"]:
        for lane in turn["lanes"]:
            assert "bulb" in blocks[lane["terminal"]]
    if facing == "south":
        assert m["switch"] == (-13, -25, -6)
    if facing == "south" and variant == "fast":
        original, _ = lower(sample(), screen=True, variant=variant, facing="east")
        sx, sy, sz = m["first_tower"]
        shapes = {
            "east_west": "north_south",
            "north_south": "east_west",
            "ascending_east": "ascending_south",
            "ascending_west": "ascending_north",
            "ascending_south": "ascending_east",
            "ascending_north": "ascending_west",
        }
        rails = {p: state for p, state in original.items() if "powered_rail" in state}
        assert rails
        for (x, y, z), state in rails.items():
            shape = state.split("shape=")[1].split(",")[0].rstrip("]")
            assert "shape=" + shapes[shape] in blocks[z + sx, y + sy, x + sz]


def test_reference_state_axes_and_nbt():
    from mcnn_binary.placement import orient_state

    directions = {"north": "west", "east": "south", "west": "north", "south": "east"}
    assert (
        orient_state("rail[shape=ascending_west]", directions)
        == "rail[shape=ascending_north]"
    )
    assert (
        orient_state("redstone_wire[north=side,east=up,power=0]", directions)
        == "redstone_wire[west=side,south=up,power=0]"
    )
    assert (
        orient_state("bookshelf[facing=east]{last_interacted_slot:12}", directions)
        == "bookshelf[facing=south]{last_interacted_slot:12}"
    )
