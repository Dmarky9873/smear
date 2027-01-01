"""Checks of the archived bidding model and its observation boundary."""

import json
from types import SimpleNamespace

import pytest

from backend.bots.shmir_bidnet import (
    BidEvidence, _hand, _legal, _networks, _probability, _auction, contract_probability,
)
from backend.bots.shmir_bot import _estimate
from backend.bots.shmir_sampling import encode_card
from backend.models import Card
from backend.train_shmir_bidnet import _dataset, _examples


def estimate(cards):
    return _estimate([encode_card(Card(c)) for c in cards.split()], 10, 0)


def position(*bids, me=2, target=21):
    return SimpleNamespace(
        three_solo=True, target=target, me=me,
        seat_scores=[14, 10, 10], bids=bids,
    )


def test_evidence_is_bounded_and_ignores_self_and_forced_passes():
    assert BidEvidence(position()).weight({}) == 1.0
    forced = position((0, 6), (1, 0), (2, 0), me=0)
    assert BidEvidence(forced).weight({}) == 1.0
    useful = BidEvidence(position((0, 2)))
    strong = useful.weight({0: estimate("10H AH KH JH J1 J2")})
    weak = useful.weight({0: estimate("QH QS KC JD JH JC")})
    assert 0.25 <= weak < strong <= 3.0
    assert useful.weight({0: estimate("J2 JH AH KH J1 10H")}) == strong


def test_unsupported_formats_are_neutral_and_contracts_are_conditioned_on_price():
    hand = estimate("10H AH KH JH J1 J2")
    for p in (position((0, 2), target=11), position((0, 2))):
        p.three_solo = p.target != 21
        assert BidEvidence(p).weight({}) == 1.0
        assert contract_probability(p, 0, hand, 5) is None
    p = position()
    assert contract_probability(p, 0, hand, 0) is None
    assert 0 < contract_probability(p, 0, hand, 6) < contract_probability(p, 0, hand, 3) < 1
    assert contract_probability(p, 0, hand, 5) > contract_probability(
        p, 0, estimate("10C 10H 10S JD QS KC"), 5
    )


def test_network_masks_illegal_actions_and_normalizes():
    assert _legal(0, 0) == tuple(range(7))
    assert _legal(2, 0) == tuple(range(1, 7))
    assert _legal(2, 4) == (0, 5, 6)
    assert _legal(1, 6) == (0,)
    net = _networks()["bid"]
    for index, high in ((2, 0), (2, 4), (1, 6)):
        x = _auction((18, 2, 3), index, index, high, 0) + _hand(estimate("10C 10H 10S JD QS KC"))
        legal = _legal(index, high)
        assert sum(_probability(net, x, legal, b) for b in legal) == pytest.approx(1.0)


def match(seed, candidate):
    return {
        "seed": seed, "candidate_team": candidate, "opponent": "test", "event": "match",
        "round_trace": [{
            "bids": [["Player 1", 2], ["Player 2", 4], ["Player 3", 0]],
            "tricks": [
                ["Player 2", ["QS", "10S", "J2"]],
                ["Player 2", ["KS", "KH", "J1"]],
                ["Player 2", ["AS", "JC", "JS"]],
                ["Player 2", ["KD", "QH", "JD"]],
                ["Player 3", ["JH", "AH", "10D"]],
                ["Player 3", ["QC", "AC", "10C"]],
            ],
            "points": {"Player 1": 0, "Player 2": 5, "Player 3": 1},
            "scores": {"Player 1": 0, "Player 2": 5, "Player 3": 1},
        }],
    }


def test_training_uses_only_the_active_hand_and_prebid_scores():
    row = match(10, 2)
    first, second, contract = list(_examples(row))
    assert first[2] == _hand(estimate("J2 J1 JS JD AH AC"))
    assert second[2] == _hand(estimate("QS KS AS KD 10D 10C"))
    assert contract[2] == second[2]
    assert contract[3] == 1
    trace = row["round_trace"][0]
    trace["points"]["Player 2"] = 3
    trace["scores"]["Player 2"] = -4
    # A changed label leaves every feature (and both bids) unchanged.
    new_first, new_second, new_contract = list(_examples(row))
    assert (first, second) == (new_first, new_second)
    assert contract[:3] == new_contract[:3] and new_contract[3] == 0


def test_training_partitions_all_rotations_of_a_seed_together(tmp_path):
    path = tmp_path / "trace.jsonl"
    meta = {
        "players": 3, "team_size": 1, "target_score": 21,
        "trace_rounds": True, "candidate": "shmir",
    }
    rows = [meta, *(match(seed, i) for seed in (11, 10, 12) for i in range(3))]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    examples, details = _dataset([path])
    assert (details["training_seeds"], details["test_seeds"]) == (2, 1)
    assert list(map(len, examples["contract"])) == [6, 3]
    assert list(map(len, examples["bid"])) == [12, 6]
