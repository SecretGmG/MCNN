"""Bottom output first. Coordinates are local to the sender before reflection."""

from mcnn_binary.hardware import GRAY, GREEN
from mcnn_binary.snake import AIR, TORCH, phase
from mcnn_binary.v2.handoff import BULB, READER
from mcnn_binary.v2.input_guard import WHITE

WALL = "minecraft:polished_blackstone_wall"
RAIL = "minecraft:powered_rail[shape=east_west,powered=false,waterlogged=false]"
DOOR = "minecraft:iron_trapdoor[facing=north,half=bottom,open=false,powered=false,waterlogged=false]"
GLASS = "minecraft:light_blue_stained_glass"
DUST = "minecraft:redstone_wire[east=side,north=none,power=0,south=none,west=side]"
BLUE = "minecraft:light_blue_concrete"


def route(n):
    """Start at row zero and land each signal on its receiving bank's phase.

    At the last pair, row n-1 crosses the two planes in 4 RT plus one per
    full span, drops in 1 RT and reaches the rear torch in 4 more. Subtract
    its launch phase (n/2 + 3). Tiny bends need a minimum return path.
    """
    if type(n) is not int or n < 4 or n % 4:
        raise ValueError("A hidden layer must be a positive multiple of four")
    start = {4: 8, 8: 9, 12: 12}.get(n, n // 2 + 5 + (n - 2) // 26)
    # Pick an even bend near half the start time. Leave at least one
    # observer in the vertical run of the first straight pair.
    split = min(2 * ((start + 5) // 4), 2 * ((start - 3) // 3)) if n > 4 else 4
    assert (split + 2 <= n or n == 4) and split >= 4, (n, start, split)
    plateau = start - 3 * (split // 2) - 2
    assert plateau >= 1 or n == 4, (n, start, split, plateau)
    lanes = []
    for x in range(n):
        # The folded fan climbs to two neighboring heights. The first
        # two taps exchange rows to avoid a one-block sideways turn.
        y = split - x if 0 < x < split else x
        if x in (1, 2):
            y = split - 3 + x
        i = n - 1 - (x ^ 1)
        rear = x % 2
        p = x // 2
        target = start + phase(n, i)
        receiver = 3 + rear
        end = None
        pitch = None
        if x == 0:
            rise = (start - 8) // 2
            deck = 0
            horizontal = rise + 3
        elif x < split + 2:
            rise = split - 2 + rear - y if 2 < x < split else 0
            deck = 1
            horizontal = max(1, x - (1 - y % 2)) + rise
        else:
            rise = 0
            deck = 2 + rear
            # Use dust only where a nine-rail run would miss the deadline.
            # Both lanes of each pair have the same vertical time. Put the
            # remaining delay at the end of the horizontal run. A booster
            # at column pitch - 2, then every pitch columns, costs 1 RT.
            pitch = 26 if p + 5 + (x // 10) >= start else 10
            extra = max(x // pitch, start - p - 5 - (1 if pitch == 26 else plateau))
            end = next(
                k
                for k in range(x - 2, 0, -1)
                if (k + 2) // pitch + (x - 2 - k) == extra
            )
            horizontal = 2 + 2 * rear + extra
        vertical = target - y - horizontal - receiver
        # Walls replace observers one for one. Negative values mean a
        # short return needs a final observer or an extra one at the bend.
        skip = y + rise + 2 - vertical
        assert 1 <= vertical <= y + rise + 2 + (2 if x == 1 else 1 if x == 0 else 0), (
            n,
            start,
            x,
            y,
            rise,
            vertical,
        )
        lanes.append(
            {
                "row": y,
                "physical": i,
                "phase": phase(n, i),
                "receiver": receiver,
                "delay": target - y,
                "source": (1 - y % 2, y, 0),
                "terminal": (x, -3, 3),
                "probe": (x, -2, 9 if i % 2 else 7),
                "rise": rise,
                "skip": skip,
                "deck": deck,
                "rail_end": end,
                "pitch": pitch,
                "horizontal": horizontal,
            }
        )
    return _layout(lanes), sorted(lanes, key=lambda lane: lane["physical"]), start


def _layout(lanes):
    b = {}
    supports = set()
    solids = set()

    def add(x, y, z, block):
        p = (x, y, z)
        assert p not in b, (p, b.get(p), block)
        b[p] = block

    def obs(x, y, z, f):
        add(x, y, z, "minecraft:observer[facing=" + f + ",powered=false]")

    for lane in lanes:
        x = lane["terminal"][0]
        x0, y, _ = lane["source"]
        rise = lane["rise"]
        h = y + rise
        z = lane["deck"]
        skip = lane["skip"]
        obs(x0, y, 1, "north")
        if z == 0:
            obs(1, 0, 2, "north")
            obs(0, 0, 2, "east")
            for yy in range(1, h + 1):
                obs(0, yy, 2, "down")
        elif z == 1:
            for xx in range(x0 + 1, x + int(bool(rise))):
                obs(xx, y, 1, "west")
            for yy in range(y + 1, h):
                obs(x, yy, 1, "down")
            if x != x0:
                add(x, h, 1, GRAY)
        else:
            if z == 3:
                obs(x0, y, 2, "north")
            end = lane["rail_end"]
            for xx in range(x0, end + 1):
                # Both planes line up on the same column grid. The first span
                # is clipped to make room for the two sender positions.
                if lane["pitch"] == 10:
                    if (xx + 2) % 10 == 0:
                        obs(xx, y, z, "west")
                    else:
                        add(xx, y, z, RAIL)
                        supports.add((xx, y - 1, z))
                    continue
                k = (xx + 1) % 26
                # Finish with a rail if the run would end on the solid.
                if (end + 1) % 26 == 15 and xx >= end - 1:
                    k += 1
                if k == 25:
                    obs(xx, y, z, "west")
                elif k == 15:
                    add(xx, y, z, BLUE)
                elif k > 15:
                    add(xx, y, z, RAIL)
                    supports.add((xx, y - 1, z))
                else:
                    add(xx, y, z, DUST)
                    # Opaque blocks prevent diagonal dust connections. At
                    # the rail boundary use glass under the first pair so
                    # their dust cannot power the rails one layer below.
                    if lanes[x - 2]["pitch"] != 26:
                        supports.add((xx, y - 1, z))
                    else:
                        solids.add((xx, y - 1, z))
                    if z == 2:
                        solids.add((xx, y + 1, z))
            if z == 3:
                obs(end, y, 2, "south")
            for k in range(end + 1, x):
                obs(k, y, 2, "west")

        if z == 0:
            obs(0, h, 3, "north")
        elif skip > 0:
            add(x, h, 2, DOOR)
            for yy in range(h, h - skip, -1):
                add(x, yy, 3, WALL)
        else:
            if skip == -2:
                obs(x, h, 2, "north")
            else:
                add(x, h, 2, BULB)
            obs(x, h, 3, "north")
        for yy in range(h - max(1, skip), -2, -1):
            obs(x, yy, 3, "up")
        # Common receiver. The rear bank adds one comparator and solid.
        add(x, -3, 3, BULB)
        if skip < 0:
            obs(x, -2, 3, "up")
        else:
            add(x, -2, 3, GREEN)
        end = lane["probe"][2]
        for k in range(4, end, 2):
            add(x, -4, k, GREEN)
            add(x, -3, k, READER)
            add(x, -3, k + 1, GREEN)
        add(x, -2, end, TORCH)
    for p in solids:
        other = b.setdefault(p, BLUE)
        assert other.startswith((BLUE, "minecraft:observer")), (p, other)

    # Form straight walls first. A white side support can support a rail too.
    for (x, y, z), v in list(b.items()):
        if v != WALL:
            continue
        for dx in [-1, 1]:
            other = b.setdefault((x + dx, y, z), WHITE)
            assert other.startswith((WALL, WHITE, BLUE, "minecraft:observer")), (
                x,
                y,
                dx,
                other,
            )
    for p in supports:
        other = b.setdefault(p, GLASS)
        assert other.startswith((GLASS, WHITE, BLUE, "minecraft:observer")), (p, other)
    for (x, y, z), v in list(b.items()):
        if v != WALL:
            continue
        assert b.get((x, y, 2), AIR) in [DOOR, AIR], (x, y, b.get((x, y, 2)))
        a = "low" if b.get((x, y + 1, z), AIR) == AIR else "tall"
        b[x, y, z] = (
            f"{WALL}[west={a},east={a},north=none,south=none,up=false,waterlogged=false]"
        )
    return b
