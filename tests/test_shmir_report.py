import json
from math import sqrt
from statistics import stdev

import pytest

from backend.shmir_report import build_report, main


def _fixture(
    folder,
    name,
    bot,
    results,
    *,
    rival="optimal-bot",
    start=0,
    info="fair-information",
    size=1,
    alternating=False,
    fingerprint=None,
):
    players = 3 if size == 1 else 4
    manifest = {
        "event": "manifest",
        "schema": "smear.bot-benchmark.v1",
        "candidate": bot,
        "opponents": [rival],
        "models": {
            bot: {"fingerprint": fingerprint or bot, "information_class": "fair-information"},
            rival: {"fingerprint": rival, "information_class": info},
        },
        "players": players,
        "team_size": size,
        "alternating": alternating,
        "seed": start,
        "blocks": len(results),
        "target_score": 21,
        "max_rounds": 100,
        "timeout": 90,
    }
    path = folder / f"{name}.jsonl"
    with path.open("w") as out:
        print(json.dumps(manifest), file=out)
        for seed, block in enumerate(results, start):
            for seat, result in enumerate(block):
                row = {
                    "event": "match",
                    "opponent": rival,
                    "seed": seed,
                    "candidate_team": seat,
                }
                row.update(result if isinstance(result, dict) else {"outcome": result})
                print(json.dumps(row), file=out)
        summary = {
            "event": "summary",
            "opponent": rival,
            "candidate_latency": {"p95_seconds": 0.072, "count": 81},
        }
        print(json.dumps(summary), file=out)
    return path


LOSS = ["loss"] * 3
WIN = ["win"] * 3
ONE = ["win", "loss", "draw"]


def test_shards_use_only_matched_complete_rotations(tmp_path):
    _fixture(tmp_path, "old", "shmir", [WIN, LOSS, WIN, ONE, LOSS, WIN, WIN])
    _fixture(tmp_path, "new", "shmir-v3", [ONE, ["win", "timeout", "win"], LOSS], start=1)
    _fixture(tmp_path, "more", "shmir-v3", [["illegal", "error", "loss"], ["win"]], start=4)
    report = build_report([tmp_path])
    row = report["opponents"][0]
    assert row["baseline"]["games"] == 21
    candidate = row["candidate"]
    assert candidate["wins"] == candidate["draws"] == 1
    assert candidate["timeouts"] == candidate["errors"] == candidate["illegal"] == 1
    assert candidate["missing"] == 2
    assert candidate["raw_counts"]["win"] == 4
    assert candidate["win_rate"] == 1 / 6
    assert [file["p95_ms"] for file in candidate["timings"]] == [72, 72]
    paired = row["paired"]
    assert paired["seeds"] == 2
    assert paired["baseline"]["games"] == paired["candidate"]["games"] == 6
    assert paired["delta"] == 0
    assert paired["new_wins"] == paired["lost_wins"] == 1


def test_paired_interval_clusters_all_rivals_sharing_a_seed(tmp_path):
    before = [ONE] * 4
    after = [ONE, ONE, ["win", "win", "loss"], LOSS]
    for rival in ["A", "B"]:
        _fixture(tmp_path, f"old-{rival}", "shmir", before, rival=rival)
        _fixture(tmp_path, f"new-{rival}", "shmir-v3", after, rival=rival)
    pair = build_report([tmp_path])["totals"][0]["paired"]
    assert pair["seeds"] == 4
    assert pair["blocks"] == 8
    assert pair["candidate"]["games"] == 24
    half = 3.1824 * stdev([0, 0, 1 / 3, -1 / 3]) / sqrt(4)
    assert pair["ci95"] == pytest.approx([-half, half])


def test_incompatible_tables_and_information_classes_stay_separate(tmp_path):
    _fixture(tmp_path, "a", "shmir", [ONE])
    _fixture(tmp_path, "b", "shmir-v3", [ONE], rival="oracle", info="omniscient")
    _fixture(tmp_path, "c", "shmir", [WIN[:2]], size=2)
    _fixture(tmp_path, "d", "shmir-v3", [WIN[:2]], size=2, alternating=True)
    totals = build_report([tmp_path])["totals"]
    assert len(totals) == 4
    assert all(row["paired"]["delta"] is None for row in totals)


@pytest.mark.parametrize("alternating,partner", [(False, "Player 2"), (True, "Player 3")])
def test_late_misses_and_outbids_include_teammate(tmp_path, alternating, partner):
    us = f"Player 1 / {partner}"
    them = "Player 2" if alternating else "Player 3"
    events = [
        {"scores": {us: 15}},
        {"scores": {us: 11}, "bids": [[partner, 4], [them, 0]], "points": {us: 3}},
        {"scores": {us: 16}},
        {"scores": {us: 20, f"{them} / Player 4": 21}, "bids": [[partner, 4], [them, 5]]},
    ]
    row = {
        "outcome": "loss",
        "round_trace": events,
        "rounds": len(events),
        "scores": events[-1]["scores"],
    }
    _fixture(tmp_path, "team", "shmir-v3", [[row, "draw"]], size=2, alternating=alternating)
    stats = build_report([tmp_path])["opponents"][0]["candidate"]["late"]
    assert stats["late_rounds"] == 2
    for k in (
        "late_contracts",
        "late_misses",
        "lost_after_late_miss",
        "lost_at_cap",
        "lost_four_to_five",
        "lost_outbid",
        "traced_losses",
    ):
        assert stats[k] == 1


def test_mixed_model_versions_require_explicit_fingerprints(tmp_path, capsys):
    _fixture(tmp_path, "v1", "shmir", [LOSS], fingerprint="before")
    _fixture(tmp_path, "v2", "shmir", [ONE], fingerprint="after")
    with pytest.raises(ValueError, match="conflicting fingerprints"):
        build_report([tmp_path])
    args = [str(tmp_path), "--baseline", "before", "--candidate", "after"]
    main(args + ["--json"])
    pair = json.loads(capsys.readouterr().out)["totals"][0]["paired"]
    assert pair["delta"] == pytest.approx(1 / 3)
    assert pair["ci95"] is None
    main(args)
    assert "1/3 (33.3%)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "reason,results",
    [
        ("overlapping schedules", [WIN]),
        ("outside manifest", [WIN + ["draw"]]),
        ("unknown outcome", [["typo"]]),
    ],
)
def test_bad_input_is_not_silently_pooled(tmp_path, reason, results):
    _fixture(tmp_path, "file", "shmir-v3", results)
    with pytest.raises(ValueError, match=reason):
        build_report([tmp_path, tmp_path])


def test_unequal_schedules_weight_games_and_pair_within_each_rival(tmp_path):
    _fixture(tmp_path, "old-a", "shmir", [LOSS], rival="A")
    _fixture(tmp_path, "new-a", "shmir-v3", [WIN], rival="A")
    _fixture(tmp_path, "old-b", "shmir", [LOSS, LOSS, WIN], rival="B")
    _fixture(tmp_path, "new-b", "shmir-v3", [LOSS, LOSS], rival="B")
    pair = build_report(tmp_path)["totals"][0]["paired"]
    assert pair["seeds"] == 2
    assert pair["blocks"] == 3
    assert pair["baseline"]["wins"] == 0
    assert pair["candidate"]["wins"] == 3
    assert pair["delta"] == pytest.approx(1 / 3)


def test_report_rejects_a_false_win(tmp_path):
    false_win = {"outcome": "win", "scores": {"Player 1": 20, "Player 2": 21, "Player 3": 9}}
    _fixture(tmp_path, "bad", "shmir-v3", [[false_win, "loss", "draw"]])
    with pytest.raises(ValueError, match="final scores"):
        build_report(tmp_path)
