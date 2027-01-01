from __future__ import annotations

import math

from backend.simulator import (
    BENCHMARK_REPORT_SCHEMA,
    _decision_timing_summary,
    _percentile,
    benchmark_models,
)


def test_percentile_interpolates_and_handles_empty_values() -> None:
    assert _percentile([], 0.5) is None
    assert _percentile([2.0], 0.95) == 2.0
    assert _percentile([0.0, 1.0, 2.0, 3.0], 0.5) == 1.5


def test_decision_timing_summary_reports_latency_distribution() -> None:
    summary = _decision_timing_summary([0.1, 0.2, 0.3, 0.4])

    assert summary["count"] == 4
    assert math.isclose(summary["total_seconds"], 1.0)
    assert math.isclose(summary["average_seconds"], 0.25)
    assert math.isclose(summary["p50_seconds"], 0.25)
    assert math.isclose(summary["p95_seconds"], 0.385)
    assert summary["max_seconds"] == 0.4


def test_benchmark_reports_bot_decision_latency() -> None:
    report = benchmark_models(
        1,
        1,
        "random",
        "stupid",
        "greedy",
        show_progress=False,
        three_player=True,
        seed=0,
    )

    timing = report["bot_decision_timing"]
    assert timing["all"]["count"] == (
        timing["auction"]["count"] + timing["play"]["count"]
    )
    assert timing["auction"]["count"] == 3
    assert timing["play"]["count"] == 18
    assert timing["all"]["p95_seconds"] is not None
    assert timing["all"]["max_seconds"] >= 0.0

    timing_by_model = report["bot_decision_timing_by_model"]
    assert set(timing_by_model) == {"random", "stupid", "greedy"}
    assert sum(
        model_timing["all"]["count"]
        for model_timing in timing_by_model.values()
    ) == timing["all"]["count"]
    assert sum(
        model_timing["auction"]["count"]
        for model_timing in timing_by_model.values()
    ) == timing["auction"]["count"]
    assert sum(
        model_timing["play"]["count"]
        for model_timing in timing_by_model.values()
    ) == timing["play"]["count"]
    assert all(
        model_timing["play"]["count"] == 6
        for model_timing in timing_by_model.values()
    )


def test_fair_benchmark_reports_complete_seed_cluster_outcomes() -> None:
    report = benchmark_models(
        7,
        1,
        "random",
        "stupid",
        "greedy",
        show_progress=False,
        fair=True,
        three_player=True,
        seed=41,
    )

    blocks = report["fair_seed_blocks"]
    assert [block["seed"] for block in blocks] == [41, 42]
    assert [block["games_played"] for block in blocks] == [6, 1]
    assert [block["complete"] for block in blocks] == [True, False]
    assert blocks[0]["assignment_indices"] == [1, 2, 3, 4, 5, 6]
    assert blocks[1]["assignment_indices"] == [1]
    assert sum(block["games_played"] for block in blocks) == 7
    assert sum(block["draws"] for block in blocks) == report["draws"]
    for model_key, model_stats in report["models"].items():
        assert math.isclose(
            sum(
                block["models"][model_key]["games_won"]
                for block in blocks
            ),
            model_stats["games_won"],
        )
    provenance = report["evaluation_provenance"]
    assert provenance["report_schema"] == BENCHMARK_REPORT_SCHEMA
    assert provenance["root_seed"] == 41
    assert provenance["rules"] == {"alpha": 1, "target_score": 21}
    assert provenance["model_keys"] == ["greedy", "random", "stupid"]
    assert sorted(provenance["model_artifact_fingerprints"]) == [
        "greedy",
        "random",
        "stupid",
    ]
    assert all(
        isinstance(fingerprint, str) and "sha256:" in fingerprint
        for fingerprint in provenance[
            "model_artifact_fingerprints"
        ].values()
    )
    assert (
        provenance["fair_schedule"]["assignment_count"]
        == report["fair_schedule"]["assignment_count"]
    )
