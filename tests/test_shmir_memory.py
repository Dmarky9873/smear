"""Check match-local opponent reads at the public observation boundary."""

from dataclasses import replace
import json
import pickle
from random import Random
import unittest
from unittest.mock import patch

from backend.bots.shmir_memory import OpponentMemory, SeatRead
from backend.gameplay import MatchController, build_bot_observation


def completed_round(
    bids=(1, 3, 0),
    *,
    names=("North", "East", "West"),
    teams=None,
):
    """Deal deterministically, then play only actions accepted by the engine."""
    with patch("backend.models.random.shuffle", Random(41).shuffle):
        game = MatchController.create(len(names), list(names), teams)
    before = build_bot_observation(game.session, names[0])
    for amount in bids:
        if amount:
            game.place_bid(amount)
        else:
            game.pass_auction()
    while game.session.phase == "play":
        game.play_card(game.get_legal_actions()[0]["card_code"])
    # The match controller calls record just before crediting the round.
    return replace(
        build_bot_observation(game.session, names[0]),
        match_scores=before.match_scores,
    )


def following(obs):
    return replace(obs, round_number=obs.round_number + 1)


class OpponentMemoryTests(unittest.TestCase):
    def test_learns_only_from_completed_public_play_once(self):
        obs = completed_round()
        memory = OpponentMemory()
        neutral = (SeatRead(),) * 3
        self.assertEqual(memory.reads(obs), neutral)
        self.assertFalse(memory.record(replace(obs, trick_history=obs.trick_history[:-1])))
        self.assertEqual(memory.reads(following(obs)), neutral)
        self.assertTrue(memory.record(obs))
        self.assertFalse(memory.record(obs))
        self.assertEqual(memory.reads(obs), neutral)
        me, east, west = memory.reads(following(obs))
        self.assertEqual(me, SeatRead())
        self.assertGreater(east.raise_bias, 0)
        self.assertGreater(east.jump_bias, 0)
        self.assertLess(west.raise_bias, 0)
        self.assertLess(west.trump_bias, 0)
        self.assertLess(west.contest_bias, 0)
        self.assertEqual(west.finish_bias, 0)
        self.assertEqual(OpponentMemory().reads(following(obs)), neutral)
        memory.reset()
        self.assertEqual(memory.reads(following(obs)), neutral)

    def test_only_voluntary_bids_are_evidence(self):
        for bids in ((0, 0, 1), (6, 0, 0)):
            memory = OpponentMemory()
            memory.record(completed_round(bids))
            seats = memory.snapshot()["seats"]
            self.assertEqual(seats[2]["raises"]["count"], 0)
            self.assertEqual(seats[1]["raises"]["count"], int(bids[0] == 0))
        # Passing a teammate's bid need not imply a timid player.
        obs = completed_round(
            (2, 0, 3, 0),
            names=("A", "B", "C", "D"),
            teams=[("A", "B"), ("C", "D")],
        )
        memory = OpponentMemory()
        memory.record(obs)
        reads = memory.reads(following(obs))
        self.assertEqual(reads[1].raise_bias, 0)
        self.assertEqual(reads[3].raise_bias, 0)
        self.assertGreater(reads[2].raise_bias, 0)
        self.assertTrue(all(r.informed == 0.25 for r in reads))

    def test_late_pressure_uses_pre_deal_scores(self):
        obs = completed_round()
        late = replace(obs, match_scores=(("North", 19), ("East", 8), ("West", 5)))
        memory = OpponentMemory()
        memory.record(late)
        _, east, west = memory.reads(following(late))
        self.assertGreater(east.finish_bias, 0)
        self.assertLess(west.finish_bias, 0)

    def test_agreement_with_completed_deals_shifts_forecast_probability(self):
        # On these six-card hands the retrospective middle-seat reply is
        # two over one. Only the price changes, so the same seat leads.
        normal = completed_round((1, 2, 0))
        jump = completed_round((1, 3, 0))
        self.assertEqual(normal.trick_history, jump.trick_history)
        for obs, expected in ((normal, True), (jump, False)):
            memory = OpponentMemory()
            for number in range(1, 9):
                memory.record(replace(obs, round_number=number))
            read = memory.reads(replace(obs, round_number=9))[1]
            self.assertTrue(0 < read.informed < 1)
            if expected:
                self.assertGreater(read.informed, 0.9)
            else:
                self.assertLess(read.informed, 0.05)

    def test_checkpoint_excludes_player_identities_and_cards(self):
        memory = OpponentMemory()
        obs = completed_round()
        memory.record(obs)
        checkpoint = json.dumps(memory.snapshot())
        for player in obs.players:
            self.assertNotIn(player.name, checkpoint)
        clone = OpponentMemory()
        clone.restore(json.loads(checkpoint))
        self.assertEqual(clone.reads(following(obs)), memory.reads(following(obs)))
        self.assertEqual(pickle.loads(pickle.dumps(memory)).snapshot(), memory.snapshot())
        # Player names and unplayed cards are not inputs to the learned model.
        renamed = completed_round(names=("Unknown", "Robot", "Opponent"))
        other = OpponentMemory()
        other.record(replace(renamed, hidden_card_count=0, own_hand=obs.public_cards))
        self.assertEqual(memory.snapshot(), other.snapshot())
        damaged = memory.snapshot()
        damaged["seats"][0]["raises"]["count"] = -1
        with self.assertRaises(ValueError):
            clone.restore(damaged)
        self.assertEqual(clone.snapshot(), memory.snapshot())

    def test_hypothetical_reply_and_likelihood_remain_legal_and_soft(self):
        assertive = SeatRead(raise_bias=0.25, jump_bias=0.2)
        careful = SeatRead(raise_bias=-0.3, jump_bias=-0.1)
        self.assertEqual(assertive.adjust_bid(0, 3, 4, 0.1), 4)
        self.assertEqual(careful.adjust_bid(4, 3, 4, 0.1), 0)
        self.assertGreater(assertive.bid_weight(3, 5, 1), careful.bid_weight(3, 5, 1))
        for high in range(7):
            for predicted in (0, *range(high + 1, 7)):
                for read in (SeatRead(), assertive, careful):
                    for draw in (0.0, 0.1, 0.5, 0.99):
                        reply = read.adjust_bid(predicted, high, 3, draw)
                        self.assertTrue(reply == 0 or high < reply <= 6)
                        if not high or high == 6 or read == SeatRead():
                            self.assertEqual(reply, predicted)
                    weight = read.bid_weight(high, predicted, 3)
                    self.assertTrue(0 < weight < 2)
                    if read == SeatRead():
                        self.assertEqual(weight, 1.0)
