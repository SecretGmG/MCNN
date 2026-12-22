import pytest
from mcnn_neural.search import PipelineTiming, SearchConfig, estimate_runtime


def test_exact_full_capacity_budget():
    config = SearchConfig((4, 4, 10), 4, 160)
    report = estimate_runtime(config, PipelineTiming.from_redstone_ticks(400))
    assert report.frontier_slots == report.loop_slots == 160
    assert report.loop_period_gt == 800
    assert [w.parent_slots for w in report.fill_waves] == [1, 4, 16]
    assert [w.duration_gt for w in report.fill_waves] == [815, 875, 1595]
    assert report.fill_gt == 3285
    assert report.rollout_gt == 3200
    assert report.final_value_wave_gt == 1595
    assert report.planned_model_requests == 821
    assert report.total_gt == 8080
    assert report.total_rt == 4040
    assert report.total_seconds == 404
    assert report.steady_utilization == 1
    assert report.positions_per_second == 4


def test_underfilled_queue_does_not_claim_full_throughput():
    report = estimate_runtime(SearchConfig((4, 2), 2), PipelineTiming(800))
    assert report.loop_slots == 160
    assert report.steady_utilization == 0.05
    assert report.positions_per_second == 0.2
    assert report.loop_period_gt == 800  # A dependent ply must wait for a full trip.


def test_rounds_and_half_redstone_tick_cadence():
    report = estimate_runtime(SearchConfig((3,), 0), PipelineTiming(11, 5, 2, 7))
    assert report.loop_slots == 3 and report.loop_period_gt == 15
    assert report.fill_gt == 23
    assert report.rollout_gt == 0
    assert report.final_value_wave_gt == 21
    assert report.total_gt == 51 and report.total_rt == 25.5
    assert report.total_seconds == 2.55


def test_declared_capacity_can_require_a_longer_loop():
    report = estimate_runtime(SearchConfig((4, 4), 1, 200), PipelineTiming(800))
    assert report.loop_period_gt == 1000
    assert report.steady_utilization == 0.08


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latency_gt": 0},
        {"latency_gt": True},
        {"latency_gt": 8, "initiation_interval_gt": 0},
        {"latency_gt": 8, "feedback_delay_gt": -1},
        {"latency_gt": 8, "reduction_delay_gt": 1.5},
    ],
)
def test_invalid_pipeline_timing(kwargs):
    with pytest.raises(ValueError):
        PipelineTiming(**kwargs)


def test_cli_reports_the_documented_budget_without_a_game(monkeypatch, capsys):
    import json

    from mcnn_neural.search.cli import main

    monkeypatch.setattr(
        "sys.argv",
        [
            "mcnn-search",
            "--estimate-only",
            "--branching",
            "4",
            "4",
            "10",
            "--rollout-depth",
            "4",
            "--queue-capacity",
            "160",
            "--latency-rt",
            "400",
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["runtime"]["total_seconds"] == 404
    assert "demo" not in report
