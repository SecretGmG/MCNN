"""Explicit pipeline-service estimates, independent of Python execution time.

All arithmetic is in game ticks, so a 5-GT input interval is represented
exactly. One GT is 0.05 s and one redstone tick is two GT at 20 TPS.
"""

from __future__ import annotations

from dataclasses import dataclass

from .frontier import SearchConfig


def _ceil_div(a, b):
    return (a + b - 1) // b


@dataclass(frozen=True)
class PipelineTiming:
    latency_gt: int
    initiation_interval_gt: int = 5
    feedback_delay_gt: int = 0
    reduction_delay_gt: int = 0

    def __post_init__(self):
        for name, minimum in (
            ("latency_gt", 1),
            ("initiation_interval_gt", 1),
            ("feedback_delay_gt", 0),
            ("reduction_delay_gt", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                requirement = "positive" if minimum else "nonnegative"
                raise ValueError(f"{name} must be a {requirement} integer")

    @classmethod
    def from_redstone_ticks(cls, latency_rt: int, **kwargs):
        if type(latency_rt) is not int or latency_rt < 1:
            raise ValueError("latency_rt must be a positive integer")
        return cls(2 * latency_rt, **kwargs)


@dataclass(frozen=True)
class FillWave:
    depth: int
    parent_slots: int
    child_slots: int
    model_requests: int
    duration_gt: int


@dataclass(frozen=True)
class RuntimeEstimate:
    frontier_slots: int
    queue_capacity: int
    loop_slots: int
    loop_period_gt: int
    fill_waves: tuple[FillWave, ...]
    fill_gt: int
    rollout_gt: int
    final_value_wave_gt: int
    reduction_gt: int
    total_gt: int
    planned_model_requests: int
    steady_utilization: float

    @property
    def total_rt(self) -> float:
        return self.total_gt / 2

    @property
    def total_seconds(self) -> float:
        return self.total_gt / 20

    @property
    def positions_per_second(self) -> float:
        return self.frontier_slots * 20 / self.loop_period_gt


def estimate_runtime(config: SearchConfig, timing: PipelineTiming) -> RuntimeEstimate:
    """Budget a nonterminal search with serialized fill and circulating rollouts.

    Fill is level-synchronous. A parent policy is queried once, then its fixed
    children are emitted one per input interval. Fill waves do not overlap.
    The rollout loop retains empty slots if the frontier underfills it. One
    final value wave is always required, including at rollout depth zero.
    Latency and feedback must include the entire policy/selection/rules path.
    This is a service model, not a validated Minecraft wiring schedule.
    """
    latency = timing.latency_gt
    interval = timing.initiation_interval_gt
    feedback = timing.feedback_delay_gt
    parents = 1
    waves = []
    for depth, branching in enumerate(config.branching):
        children = parents * branching
        waves.append(
            FillWave(
                depth + 1,
                parents,
                children,
                parents,
                latency + (children - 1) * interval + feedback,
            )
        )
        parents = children
    loop_slots = max(config.capacity, _ceil_div(latency + feedback, interval))
    loop = loop_slots * interval
    fill = sum(wave.duration_gt for wave in waves)
    rollout = config.rollout_depth * loop
    value_wave = latency + (config.frontier_slots - 1) * interval
    total = fill + rollout + value_wave + timing.reduction_delay_gt
    requests = (
        sum(wave.model_requests for wave in waves)
        + (config.rollout_depth + 1) * parents
    )
    return RuntimeEstimate(
        parents,
        config.capacity,
        loop_slots,
        loop,
        tuple(waves),
        fill,
        rollout,
        value_wave,
        timing.reduction_delay_gt,
        total,
        requests,
        parents / loop_slots,
    )


def folded_model_latency_gt(
    widths: tuple[int, ...],
    *,
    active_outputs: int | None = None,
    binary_readout: bool = False,
) -> int:
    """Logical v2 model-core timing estimate, excluding guard and game controller.

    From the first scheduled input: a raw layer takes n+8 RT initially,
    n+7 RT after a handoff, plus one RT per output row. Handoffs use their
    builder's actual schedule. A final binary repeater adds one RT. The
    half-RT phase term reproduces the measured 8->8->8 debug reference
    (42.5 RT first binary output). Other dimensions are estimates, not new
    Minecraft measurements. Raw policy/value heads are read before repeaters.
    """
    from mcnn_binary.v2.stack import plan_stack

    layout = plan_stack(widths, output_max=1)
    outputs = widths[-1] if active_outputs is None else active_outputs
    if type(outputs) is not int or not 1 <= outputs <= widths[-1]:
        raise ValueError("active_outputs must fit the output width")
    first_row_rt = 1 + sum(width + 7 for width in widths[:-1])
    first_row_rt += sum(timing["frame_start_rt"] for _, timing in layout.handoffs)
    return 2 * (first_row_rt + outputs - 1 + int(binary_readout)) + 1
