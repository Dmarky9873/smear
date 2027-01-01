from __future__ import annotations

from dataclasses import replace
import json
import random
import signal

import pytest

from backend.bot_benchmark import Match, _play, _summary, main


BASE = Match(
    candidate="stupid",
    opponent="random",
    seed=37,
    candidate_team=0,
    players=3,
    team_size=1,
    alternating=False,
    max_rounds=3,
    timeout=0,
)


def test_deals_stay_paired_despite_opponents_consuming_different_rng() -> None:
    def deals(match: Match):
        controller = match.controller()
        history = []
        for index in range(3):
            if index:
                controller.next_round()
            history.append(
                [
                    tuple(sorted(card.code for card in player.cards))
                    for player in controller.session.game.round_state.players
                ]
            )
            controller.run_bot_turns()
        return history

    before = random.getstate()
    try:
        original = deals(BASE)
        assert original == deals(replace(BASE, candidate_team=2))
        assert original == deals(replace(BASE, opponent="stupid"))
        assert original != deals(replace(BASE, seed=38))
    finally:
        random.setstate(before)


@pytest.mark.parametrize(
    "alternating,team",
    [
        (False, ("Player 3", "Player 4")),
        (True, ("Player 2", "Player 4")),
    ],
)
def test_both_2v2_layouts_score_and_time_by_team(alternating, team) -> None:
    match = replace(
        BASE,
        players=4,
        team_size=2,
        alternating=alternating,
        candidate_team=1,
    )
    before = random.getstate()
    row, own, other = _play(match)
    assert random.getstate() == before
    assert row["outcome"] == "draw"
    assert " / ".join(team) in row["scores"]
    assert len(own) == len(other) == 3 * 2 * 7


def test_cli_balances_each_seed_and_emits_full_matches(capsys) -> None:
    main(
        [
            "--candidate",
            "stupid",
            "--opponents",
            "random",
            "--blocks",
            "2",
            "--seed",
            "123",
            "--workers",
            "2",
        ]
    )
    manifest, *matches, summary = [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
    ]
    assert manifest["target_score"] == 21
    assert manifest["games_per_opponent"] == len(matches) == 6
    assert "sha256:" in manifest["models"]["random"]["fingerprint"]
    assert {(m["seed"], m["candidate_team"]) for m in matches} == {
        (seed, team) for seed in (123, 124) for team in range(3)
    }
    for match in matches:
        if match["outcome"] == "draw":
            assert match["rounds"] == manifest["max_rounds"]
        else:
            assert max(match["scores"].values()) >= 21
            name = f"Player {match['candidate_team'] + 1}"
            assert (match["outcome"] == "win") == (match["scores"][name] >= 21)
    assert summary["complete_blocks"] == 2
    assert summary["wins"] + summary["losses"] + summary["draws"] == 6
    assert summary["win_rate"] == summary["wins"] / 6
    assert summary["candidate_latency"]["count"] == sum(m["rounds"] * 7 for m in matches)


def test_timeout_never_counts_as_win_or_partial_block() -> None:
    rows = [
        {"seed": 1, "outcome": "win"},
        {"seed": 1, "outcome": "timeout"},
        {"seed": 2, "outcome": "loss"},
        {"seed": 2, "outcome": "draw"},
    ]
    summary = _summary("random", rows, [], [])
    assert summary["timeouts"] == 1
    assert summary["complete_blocks"] == 1
    assert summary["balanced_games"] == 2
    assert summary["balanced_wins"] == 0
    assert summary["win_rate"] == 0.0
    assert _summary("random", rows[:2], [], [])["win_rate"] is None


def test_round_trace_is_public_and_does_not_change_play() -> None:
    for players, size in [(3, 1), (4, 2)]:
        match = replace(BASE, players=players, team_size=size)
        original, _, _ = _play(match)
        logged, _, _ = _play(replace(match, trace_rounds=True))
        trace = logged.pop("round_trace")
        assert len(trace) == logged["rounds"]
        assert trace[-1]["scores"] == logged["scores"]
        original.pop("seconds")
        logged.pop("seconds")
        assert logged == original
        for row in trace:
            assert set(row) == {"bids", "tricks", "points", "scores"}
            assert row["points"].keys() == row["scores"].keys()
            assert len(row["bids"]) == players
            assert len(row["tricks"]) == 6
            winner, _ = max(row["bids"], key=lambda action: action[1])
            assert row["tricks"][0][0] == winner
            played = [card for _, cards in row["tricks"] for card in cards]
            assert len(set(played)) == len(played) == players * 6


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="Unix only")
def test_worker_can_play_another_match_after_timeout() -> None:
    row, own, other = _play(replace(BASE, timeout=0.00001))
    assert row["outcome"] == "timeout"
    assert own == other == []
    assert _play(BASE)[0]["outcome"] == "draw"


@pytest.mark.parametrize(
    "extra",
    [
        ["--players", "3", "--team-size", "2"],
        ["--blocks", "0"],
        ["--timeout", "nan"],
    ],
)
def test_invalid_schedule_fails_before_simulation(extra) -> None:
    with pytest.raises(SystemExit):
        main(["--candidate", "random", "--opponents", "stupid", *extra])
