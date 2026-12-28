"""A small redstone simulator for the tests of the readout circuits."""

import re

DIRECTIONS = {
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
}
UP, DOWN = (0, 1, 0), (0, -1, 0)


def add(p, d):
    return tuple(a + b for a, b in zip(p, d, strict=True))


def neg(d):
    return tuple(-a for a in d)


class Simulator:
    """Dust, solids, diodes and torches in whole redstone ticks."""

    def __init__(self, blocks, inputs):
        self.solids = {p for p, s in blocks.items() if "concrete" in s or "lamp" in s}
        self.sources = {p for p, s in blocks.items() if "redstone_block" in s}
        self.torches, self.lit = {}, {}
        self.wires, self.parts = {}, {}
        for p, state in blocks.items():
            fields = dict(re.findall(r"(\w+)=(\w+)", state))
            if "redstone_wire" in state:
                self.wires[p] = {
                    d for n, d in DIRECTIONS.items() if fields[n] != "none"
                }
            elif "comparator" in state or "repeater" in state:
                out = neg(DIRECTIONS[fields["facing"]])
                delay = int(fields.get("delay", 1))
                self.parts[p] = out, fields.get("mode"), delay
            elif "torch" in state:
                facing = fields.get("facing")
                away = neg(DIRECTIONS[facing]) if facing else DOWN
                self.torches[p] = add(p, away)
                self.lit[p] = fields["lit"] == "true"
            if p in self.wires or p in self.parts:
                assert (
                    "concrete" in blocks[add(p, DOWN)]
                    or "glass" in blocks[add(p, DOWN)]
                )
        self.out = {
            p: int(state.split("OutputSignal:")[1][:-1])
            if "OutputSignal" in state
            else 15 * ("powered=true" in state)
            for p, state in blocks.items()
            if p in self.parts
        }
        self.queue = {p: [self.out[p]] * (d - 1) for p, (_, _, d) in self.parts.items()}
        self.inputs = inputs
        self.links = {p: list(self.neighbors(p)) for p in self.wires}
        self.settle()
        for p in self.wires:
            assert self.dust[p] == int(re.search(r"power=(\d+)", blocks[p])[1]), p

    def neighbors(self, p):
        for d in DIRECTIONS.values():
            q = add(p, d)
            above, below = add(q, UP), add(q, DOWN)
            if q in self.wires:
                yield q
            elif q in self.solids:
                if above in self.wires and add(p, UP) not in self.solids:
                    yield above
            elif below in self.wires:
                yield below

    def driven(self, p):
        """Strength of diodes facing p."""
        value = self.inputs.get(p, 0)
        if p in self.solids:
            # Torches power only the block above them.
            if self.lit.get(add(p, DOWN)):
                return 15
        elif any(self.lit.get(add(p, d)) for d in DIRECTIONS.values()):
            return 15
        for d in DIRECTIONS.values():
            q = add(p, neg(d))
            if q in self.parts and self.parts[q][0] == d:
                value = max(value, self.out[q])
        return value

    def settle(self):
        around = [*DIRECTIONS.values(), UP, DOWN]
        self.dust = {
            p: max(
                self.driven(p),
                *(self.driven(add(p, d)) for d in around if add(p, d) in self.solids),
                0,
            )
            for p in self.wires
        }
        while changed := {
            p: best
            for p in self.wires
            if (best := max([self.dust[q] - 1 for q in self.links[p]], default=0))
            > self.dust[p]
        }:
            self.dust.update(changed)

    def rear(self, p, out):
        q = add(p, neg(out))
        if q in self.wires:
            return self.dust[q]
        if q in self.sources or self.lit.get(q):
            return 15
        if q in self.parts and self.parts[q][0] == out:
            return self.out[q]
        return self.powered(q) if q in self.solids else 0

    def powered(self, q):
        """Strength of a solid block for the parts next to it."""
        value = max(self.driven(q), self.dust.get(add(q, UP), 0))
        for d in DIRECTIONS.values():
            wire = add(q, d)
            if wire in self.wires and neg(d) in self.wires[wire]:
                value = max(value, self.dust[wire])
        return value

    def step(self, inputs):
        new = {}
        for p, (out, mode, _) in self.parts.items():
            value = self.rear(p, out)
            if mode is None:
                value = 15 * (value > 0)
            else:
                x, _, z = out
                side = 0
                for q in (add(p, (z, 0, x)), add(p, (-z, 0, -x))):
                    side = max(side, self.dust.get(q, 0))
                    if q in self.parts and add(q, self.parts[q][0]) == p:
                        side = max(side, self.out[q])
                value = (
                    max(0, value - side)
                    if mode == "subtract"
                    else value * (value >= side)
                )
            new[p] = value
        self.lit = {p: not self.powered(q) for p, q in self.torches.items()}
        for p, value in new.items():
            self.queue[p].append(value)
            self.out[p] = self.queue[p].pop(0)
        self.inputs = inputs
        self.settle()
