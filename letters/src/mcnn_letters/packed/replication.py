"""Minimize convolution engine copies under an exact modeled latency budget."""

import math
from dataclasses import replace

from .certificate import affine_certificate
from .model import CompiledNetwork


def minimize_replicas(model, core_budget_rt):
    """Dynamic programming over discrete scan latencies; weights stay unchanged."""
    timing = model.timing()
    fixed = sum(s["lead_rt"] + s["rail_handoff_rt"] for s in timing["stages"])
    allowance = math.floor(core_budget_rt - fixed)
    if allowance < 0:
        raise ValueError("fixed layer lead time exceeds budget")
    conv = []
    for stage, entry in zip(model.stages, timing["stages"], strict=True):
        if entry["kernel"] and entry.get("kind") != "pool":
            unit = affine_certificate(stage)["nonzero_bookshelf_constants_per_engine"]
            windows = entry["windows"]
            options = {}
            for replicas in range(1, windows + 1):
                scan = 2 * math.ceil(windows / replicas)
                if scan <= allowance and (
                    scan not in options or replicas < options[scan]
                ):
                    options[scan] = replicas
            conv.append((unit, options))
    states = {0: (0, ())}
    for unit, options in conv:
        nextstates = {}
        for previous, (cost, counts) in states.items():
            for scan, replicas in options.items():
                latency = previous + scan
                if latency > allowance:
                    continue
                candidate = (cost + unit * replicas, counts + (replicas,))
                if latency not in nextstates or candidate[0] < nextstates[latency][0]:
                    nextstates[latency] = candidate
        states = nextstates
    if not states:
        raise ValueError("insufficient convolution scan allowance")
    latency, (cost, replicas) = min(
        states.items(), key=lambda item: (item[1][0], item[0])
    )
    config = replace(model.config, conv_replicas=replicas)
    result = CompiledNetwork(config)
    result.load_state_dict(model.state_dict(), strict=True)
    assert result.timing()["total_rt"] - config.decision_rt <= core_budget_rt
    return result, {
        "convolution_replicas": replicas,
        "nonzero_convolution_bookshelves": cost,
        "scan_rt": latency,
        "core_budget_rt": core_budget_rt,
    }
