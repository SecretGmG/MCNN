"""Reusable evaluation of a validation-selected architecture comparison run."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .benchmark import round_robin
from .suite import evaluate_suite


def compare(summary_path: Path, output: Path, suite: Path, pairs=20, seed=2026):
    summary = json.loads(summary_path.read_text())
    bots = []
    for name, raw in summary["selected"].items():
        relative = Path(raw)
        if relative.is_absolute():
            relative = relative.relative_to(summary_path.parent.resolve())
        checkpoint = summary_path.parent / relative
        bots.append("model:" + str(checkpoint))
    baselines = ["random", "tactical", "search:10000", "search:100000"]
    matches = round_robin(
        bots + baselines,
        pairs,
        seed,
        [0, 2, 4, 6, 8],
        output / "round-robin",
        progress=True,
    )
    tactics = evaluate_suite(suite, bots + baselines, output / "tactics.json", seed)
    rows = []
    for bot, (name, selected) in zip(bots, summary["selected"].items(), strict=True):
        runs = [r for r in summary["runs"] if r["architecture"] == name]
        selected_run = min(runs, key=lambda r: r["validation"]["cross_entropy"])
        opponents = {}
        for match in matches["matchups"]:
            if match["a"] == bot:
                opponents[match["b"]] = match["a_score"]
            elif match["b"] == bot:
                opponents[match["a"]] = 1 - match["a_score"]
        tactical = next(r for r in tactics["results"] if r["bot"] == bot)
        rows.append(
            {
                "architecture": name,
                "checkpoint": selected,
                "timing": selected_run["timing"],
                "parameters": selected_run["parameters"],
                "test_teacher_agreement": selected_run["test"][
                    "teacher_agreement_uniform_ties"
                ],
                "test_agreement_mean_across_seeds": statistics.mean(
                    r["test"]["teacher_agreement_uniform_ties"] for r in runs
                ),
                "test_agreement_std_across_seeds": statistics.stdev(
                    r["test"]["teacher_agreement_uniform_ties"] for r in runs
                )
                if len(runs) > 1
                else 0,
                "match_scores": opponents,
                "tactical": {
                    k: v for k, v in tactical.items() if k not in ("bot", "decisions")
                },
            }
        )
    result = {
        "format": "mcnn.queuennect4.architecture_comparison.v1",
        "pairs_per_matchup": pairs,
        "seed": seed,
        "training_data_sha256": summary["data_sha256"],
        "rows": rows,
        "limitations": "Initial search distillation; planning latencies are not physical measurements. Check confidence intervals and seed variation before ranking.",
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Five-architecture comparison",
        "",
        f"{pairs} colour-swapped opening pairs per matchup. All policies use exact quantized inference.",
        "",
        "| Model | Planned seconds | Test teacher agreement | vs random | vs tactical | vs 10k search | vs 100k search |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        scores = row["match_scores"]
        lines.append(
            f"| {row['architecture']} | {row['timing']['seconds']:.1f} | {row['test_teacher_agreement']:.1%} | "
            + " | ".join(f"{scores[b]:.1%}" for b in baselines)
            + " |"
        )
    lines += [
        "",
        "These are initial results, not evidence that the architectures are fully optimized. Match scores count draws as half a win.",
        "See round-robin/report.json for paired uncertainty intervals, tactics.json for tactical errors, and comparison.json for seed variation.",
        "No search or tactical move override is added to the neural policies. Software latency does not establish redstone timing.",
    ]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    return result
