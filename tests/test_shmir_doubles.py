"""Partnership decisions from the same redacted view used in real games."""

import random
import unittest
from unittest.mock import patch

from backend.bots.shmir_bot import _estimate
from backend.bots.shmir_doubles import _Partnership, applies, choose_bid, choose_card
from backend.bots.shmir_memory import SeatRead
from backend.bots.shmir_sampling import encode_card, sample_deals
from backend.engine import get_legal_actions, get_legal_auction_actions
from backend.gameplay import MatchController, build_bot_observation
from backend.models import Card


ADJACENT = [("A", "B"), ("C", "D")]
OPPOSITE = [("A", "C"), ("B", "D")]


def table(teams=ADJACENT, hands=None):
    with patch("backend.models.random.shuffle", random.Random(92).shuffle):
        game = MatchController.create(4, list("ABCD"), teams)
    if hands:
        state = game.session.game.round_state
        hidden = set(state.deck.get_copy())
        for player, hand in zip(state.players, hands):
            cards = set(map(Card, hand.split()))
            assert len(cards) == 6 and cards <= hidden
            player.receive_new_hand(cards)
            hidden -= cards
        state.hidden_cards = hidden
    return game


def view(game, name):
    return build_bot_observation(game.session, name)


def lead(game, card):
    game.place_bid(2)
    for _ in range(3):
        game.pass_auction()
    game.play_card(card)


class DoublesTests(unittest.TestCase):
    def test_only_two_pairs(self):
        for teams in [ADJACENT, OPPOSITE, list(reversed(OPPOSITE))]:
            self.assertTrue(applies(view(table(teams), "A")))
        self.assertFalse(applies(view(table(None), "A")))

    def test_bank_point_with_partner_ace_in_both_layouts(self):
        # Simulate equal match values to isolate the partnership tie-break.
        for teams, partner in ((ADJACENT, "B"), (OPPOSITE, "C")):
            with self.subTest(teams=teams):
                hand = "AH KH QH JH 10H 9H"
                gift = "J1 10S QS AC KC QC"
                rival = "KS 9S JD 10D 9D AD"
                game = table(
                    teams,
                    [
                        "AS JS J2 KD QD JC",
                        gift if partner == "B" else rival,
                        rival if partner == "B" else gift,
                        hand,
                    ],
                )
                lead(game, "AS")
                if partner == "C":
                    game.play_card("9S")
                chosen = choose_card(view(game, partner), samples=10, value=lambda *_: 0.5)
                self.assertEqual(chosen.code, "J1")

    def test_last_bid_and_lead_secure_team_win(self):
        game = table(
            OPPOSITE,
            [
                "AH KH QH JH 10H 9H",
                "JS KS QS 10S J1 JD",
                "AC KC JC QC 10C 9C",
                "AS 9S AD 9D KD J2",
            ],
        )
        game.session.match_scores.update({"A / C": 20, "B / D": 19})
        game.place_bid(1)
        game.pass_auction()
        game.pass_auction()
        with patch("backend.bots.shmir_doubles.sample_deals", side_effect=AssertionError):
            bid = choose_bid(view(game, "D"))
            self.assertEqual(bid.amount, 2)
            game.place_bid(bid.amount)
            game.play_card(choose_card(view(game, "D")).code)
        while game.session.phase == "play":
            game.play_card(game.get_legal_actions()[0]["card_code"])
        self.assertEqual(game.session.match_winner_names, ["B / D"])

    def test_later_partner_requires_extra_margin_to_raise(self):
        pos = _Partnership(view(table(), "A"), None)
        estimate = _estimate([encode_card(Card(c)) for c in "AS 9S QS KS J1 J2".split()], 9, 1)
        # A hand willing to pay four is insufficient to raise a partner
        # already on three, but enough to take over from a rival.
        self.assertEqual(pos.reply(1, estimate, 3, 0, 4, 0.5), 0)
        self.assertEqual(pos.reply(2, estimate, 3, 0, 4, 0.5), 4)
        self.assertEqual(pos.reply(1, estimate, 3, 0, 5, 0.5), 4)

    def test_fifth_trick_counts_every_remaining_allocation(self):
        game = table(
            ADJACENT,
            [
                "AS AH AC AD 10S 9S",
                "KS KH KC KD JS J1",
                "QS QH QC QD 10C 9C",
                "J2 JH JC JD 10D 9D",
            ],
        )
        lead(game, "AS")
        for code in "KS QS J2 AH KH QH JH AC KC QC JC AD KD QD JD 10S".split():
            game.play_card(code)
        obs = view(game, "B")
        counts = []

        def record_deals(*args, **kwargs):
            deals = sample_deals(*args, **kwargs)
            counts.append(len(deals))
            return deals

        reads = (SeatRead(), SeatRead(), SeatRead(contest_bias=-0.2), SeatRead(contest_bias=0.4))
        with patch("backend.bots.shmir_doubles.sample_deals", side_effect=record_deals):
            for budget in [10, 96]:
                chosen = choose_card(obs, samples=budget, reads=reads)
                self.assertIn(chosen, get_legal_actions(game.session.game.round_state))
        # Seven unknown cards split into hands of 1, 2, 2 with two undealt.
        self.assertEqual(counts, [10, 630])

    def test_neutral_memory_keeps_decisions_unchanged(self):
        obs = view(table(OPPOSITE), "A")
        neutral = (SeatRead(),) * 4
        self.assertEqual(choose_bid(obs, samples=10), choose_bid(obs, samples=10, reads=neutral))

    def test_private_cards_do_not_change_bid_or_lead(self):
        a = table()
        b = table()
        p = b.session.game.round_state.players
        # Exchange the partner and opposing hands, preserving the public view.
        h1, h2 = p[1].cards, p[2].cards
        p[1].receive_new_hand(h2)
        p[2].receive_new_hand(h1)
        before = random.getstate()
        self.assertEqual(
            choose_bid(view(a, "A"), samples=16), choose_bid(view(b, "A"), samples=16)
        )
        for game in [a, b]:
            game.place_bid(3)
            for _ in range(3):
                game.pass_auction()
        self.assertEqual(
            choose_card(view(a, "A"), samples=16), choose_card(view(b, "A"), samples=16)
        )
        self.assertEqual(before, random.getstate())

    def test_complete_deals_with_permuted_teams(self):
        for teams in [ADJACENT, OPPOSITE, [("D", "A"), ("C", "B")]]:
            with self.subTest(teams=teams):
                game = table(teams)
                session = game.session
                while session.phase == "auction":
                    auction = session.auction.state
                    bid = choose_bid(view(game, auction.current_bidder_name), samples=6)
                    self.assertIn(bid, get_legal_auction_actions(auction))
                    if bid.amount:
                        game.place_bid(bid.amount)
                    else:
                        game.pass_auction()
                while session.phase == "play":
                    state = session.game.round_state
                    card = choose_card(view(game, state.current_player.name), samples=6)
                    self.assertIn(card, get_legal_actions(state))
                    game.play_card(card.code)
                self.assertEqual(session.phase, "round_complete")


if __name__ == "__main__":
    unittest.main()
