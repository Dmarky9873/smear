"""Close auctions with a five-point threat from the dealer."""

from random import Random
from unittest import TestCase
from unittest.mock import patch

from backend.bots import shmir_auction
from backend.bots.shmir_bot import _Position, _estimate
from backend.bots.shmir_endgame import Endgame, informed_weight
from backend.bots.shmir_memory import SeatRead
from backend.bots.shmir_rollout import play_out
from backend.bots.shmir_sampling import encode_card
from backend.gameplay import MatchController, build_bot_observation
from backend.models import Card


def _hand(codes):
    return [encode_card(Card(code)) for code in codes.split()]


class EndgameTests(TestCase):
    def setUp(self):
        with patch("backend.models.random.shuffle", Random(13).shuffle):
            self.game = MatchController.create(3, list("ABC"), None)
        self.game.session.match_scores.update(A=16, B=11, C=20)
        self.game.place_bid(2)
        self.pos = _Position(build_bot_observation(self.game.session, "B"))
        # A possible deal from a completed match. C overcalled four with
        # five and won the match. Only the public auction goes into pos.
        self.hands = [
            _hand("QH JH 10S 10D AD KD"),
            _hand("J1 J2 10C KS JD AS"),
            _hand("AH KH 10H QS QC JS"),
        ]
        self.est = {i: _estimate(self.hands[i], 10, 0) for i in (0, 2)}
        self.forecasts = shmir_auction.forecast(self.hands, [2], Random(4), informed=True)

    def test_four_exposes_a_winning_reply_while_five_retains_the_contract(self):
        pos = self.pos
        policy = Endgame(pos)
        before = [h.copy() for h in self.hands]
        self.assertEqual(policy.prepare(self.hands, self.est, self.forecasts, pos.opponents), 1)
        self.assertEqual(policy.predict(4), (2, 5, False))
        self.assertEqual(policy.predict(5), (1, 5, False))
        self.assertEqual(policy.predict(6), (1, 6, False))
        # The ordinary projected lead underestimates this rival's chances.
        standard = self.est[2].lead
        tactical = policy.lead(2, False)
        self.assertLess(play_out(self.hands, pos.units, 2, [], standard, pos.opponents)[2], 5)
        points = play_out(self.hands, pos.units, 2, [], tactical, pos.opponents)
        self.assertGreaterEqual(points[2], 5)
        self.assertEqual(pos.value(points, 2, 5), 0)
        self.assertEqual(policy.lead(2, True), self.est[2].opening_lead)
        self.assertEqual(self.hands, before)
        # A different forecast must not reuse the previous tactical lead.
        normal = shmir_auction.forecast(self.hands, [2], Random(9), informed=False)
        policy.prepare(self.hands, self.est, normal, pos.opponents)
        self.assertEqual(policy.lead(2, False), standard)

    def test_public_overcall_downweights_inconsistent_deals_without_eliminating_them(self):
        self.game.place_bid(4)
        self.game.place_bid(5)
        pos = _Position(build_bot_observation(self.game.session, "B"))
        reads = (SeatRead(), SeatRead(), SeatRead(informed=1.0))
        self.assertEqual(informed_weight(pos, self.hands, self.est, reads), 1.0)
        self.hands[0][0], self.hands[2][0] = self.hands[2][0], self.hands[0][0]
        other = {i: _estimate(self.hands[i], 10, 0) for i in (0, 2)}
        informed = informed_weight(pos, self.hands, other, reads)
        mixed = (SeatRead(informed=0.7),) * 3
        likely = informed_weight(pos, self.hands, other, mixed)
        self.assertGreater(informed, 0)
        self.assertLess(informed, likely)
        self.assertLess(likely, 1)
        with patch.object(shmir_auction, "project", side_effect=AssertionError):
            for reads in (None, (SeatRead(),) * 3, (SeatRead(informed=0.5),) * 3):
                self.assertEqual(informed_weight(pos, self.hands, other, reads), 1.0)

    def test_memory_adjusts_uncertain_replies_and_preserves_the_old_default(self):
        older = self.pos.predict_three_player
        projections = {2: self.forecasts[2] * 5}
        reads = (SeatRead(), SeatRead(), SeatRead(raise_bias=-0.3))
        self.assertEqual(older(4, self.est, projections), (2, 5, False))
        self.assertEqual(older(4, self.est, projections, (SeatRead(),) * 3), (2, 5, False))
        replies = {older(4, self.est, projections, reads, k) for k in range(16)}
        self.assertEqual(replies, {(2, 5, False), (1, 4, False)})
        # A tactical forecast has already accounted for the specific deal.
        for k in range(16):
            self.assertEqual(older(4, self.est, self.forecasts, reads, k), (2, 5, False))
