"""Strategy and integration checks at the public observation boundary."""

import random
import unittest
from unittest.mock import patch

from backend.bots.base import BotInformationAccess
from backend.bots.registry import build_ready_bot, list_ready_bot_metadata
from backend.bots.shmir_bot import ShmirPlayer, _Position, _estimate
from backend.bots.shmir_sampling import encode_card, sample_deals
from backend.engine import get_legal_actions
from backend.gameplay import MatchController, build_bot_observation
from backend.learn import _explain_play_action, generate_learn_challenge
from backend.models import Card


def table(names="ABC", teams=None, **kwargs):
    with patch("backend.models.random.shuffle", random.Random(44).shuffle):
        return MatchController.create(len(names), list(names), teams, **kwargs)


def deal(controller, hand, seat=0, shift=0):
    state = controller.session.game.round_state
    own = set(map(Card, hand.split()))
    state.players[seat].receive_new_hand(own)
    remaining = sorted(set(state.deck.get_copy()) - own, key=lambda c: c.code)
    remaining = remaining[shift:] + remaining[:shift]
    for i, player in enumerate(state.players):
        if i != seat:
            player.receive_new_hand(set(remaining[:6]))
            remaining = remaining[6:]
    state.hidden_cards = set(remaining)


class ShmirTests(unittest.TestCase):
    def test_raising_to_five_prevents_a_block_at_twenty(self):
        # On this development deal, four was overcalled by the last seat.
        # Five secures the contract despite only two unconditional points.
        names = ["Player 1", "Player 2", "Player 3"]
        game = table(names, player_bot_ids=["optimal-bot", "shmir", "optimal-bot"])
        state = game.session.game.round_state
        state.hidden_cards = set(state.deck.get_copy())
        for player, codes in zip(
            state.players,
            ("JC KD AD JH 10S QS", "10C QC AC 10D JS J1", "JD 10H QH KH AH KS"),
        ):
            player.receive_new_hand(set(map(Card, codes.split())))
            state.hidden_cards -= player.cards
        game.session.match_scores.update(zip(names, (6, 20, -2)))
        game.run_bot_turns()
        self.assertEqual(
            [action.amount for action in game.session.auction.state.bid_history], [1, 5, None]
        )
        self.assertEqual(game.session.match_winner_names, ["Player 2"])

    def test_uncontested_opening_and_seat_order(self):
        game = table("ABC", [("C",), ("A",), ("B",)])
        game.session.match_scores.update(A=14, B=8, C=19)
        game.place_bid(1)
        game.pass_auction()
        pos = _Position(build_bot_observation(game.session, "C"))
        self.assertEqual(pos.seat_scores, [14, 8, 19])
        hand = [encode_card(Card(c)) for c in "AH 10D JD QD KD KC".split()]
        opener = _estimate(hand, 10, 0)
        self.assertEqual(opener.opening_lead, encode_card(Card("KD")))
        self.assertEqual(pos.predict_three_player(0, {0: opener}, {}), (0, 1, True))
        self.assertEqual(pos.predict_three_player(2, {0: opener}, {}), (2, 2, False))

    def test_registry_and_practice_use_fair_observations(self):
        bot = build_ready_bot("shmir", "A")
        self.assertIsInstance(bot, ShmirPlayer)
        self.assertEqual(bot.information_access, BotInformationAccess.FAIR_INFORMATION)
        metadata = next(b for b in list_ready_bot_metadata() if b["id"] == "shmir")
        self.assertEqual(metadata["information_class"], "fair-information")
        self.assertEqual(generate_learn_challenge(seed=10)["best_bot_id"], "shmir")

    def test_redistributing_private_cards_and_restoring_does_not_change_choices(self):
        results = []
        for shift in (0, 5):
            game = table()
            deal(game, "10H AH J1 KD QD JC", shift=shift)
            before = random.getstate()
            obs = build_bot_observation(game.session, "A")
            bid = ShmirPlayer("A").choose_auction_action_from_observation(obs)
            game.place_bid(3)
            game.pass_auction()
            game.pass_auction()
            # A restored game creates a new instance with no bidding cache.
            lead = ShmirPlayer("A").choose_card_from_observation(
                build_bot_observation(game.session, "A")
            )
            self.assertIn(lead, get_legal_actions(game.session.game.round_state))
            self.assertEqual(random.getstate(), before)
            results.append((bid, lead))
        self.assertEqual(results[0], results[1])

    def test_last_bid_and_lead_lock_in_team_victory_at_nonstandard_target(self):
        game = table(
            "ABCD", [("A", "B"), ("C", "D")], target_score=11, player_bot_ids={"D": "shmir"}
        )
        deal(game, "AS 9S JD KC J1 J2", seat=3)
        game.session.match_scores.update({"A / B": 10, "C / D": 9})
        game.place_bid(1)
        game.pass_auction()
        game.pass_auction()
        with patch("backend.bots.shmir_bot.sample_deals", side_effect=AssertionError):
            game.advance_bot_turn()
            self.assertEqual(game.session.auction.state.highest_bid, 2)
            game.advance_bot_turn()
        self.assertEqual(game.session.game.round_state.trump, "S")
        while game.session.phase == "play":
            game.play_card(game.get_legal_actions()[0]["card_code"])
        self.assertEqual(game.session.match_winner_names, ["C / D"])

    def test_the_low_alone_can_win_even_if_opponents_capture_it(self):
        game = table(player_bot_ids={"C": "shmir"})
        deal(game, "10D KC JC J1 QS QH", seat=2)
        game.session.match_scores["C"] = 20
        game.pass_auction()
        game.pass_auction()
        game.advance_bot_turn()
        self.assertEqual(game.session.auction.state.highest_bid, 1)
        game.advance_bot_turn()
        self.assertEqual(game.session.game.round_state.trump, "D")

    def test_partner_bid_penalty_and_nonbidder_cap(self):
        game = table("ABCD", [("A", "C"), ("B", "D")])
        game.session.match_scores.update({"A / C": 19, "B / D": 19})
        pos = _Position(build_bot_observation(game.session, "A"))
        self.assertEqual(pos.value([2, 4], bidder=2, bid=2), 1)
        self.assertEqual(pos.value([4, 2], bidder=3, bid=2), 0)
        self.assertLess(pos.value([2, 4], bidder=2, bid=4), pos.value([2, 4], bidder=2, bid=3))
        self.assertEqual(pos.value([1, 2], bidder=1, bid=3), pos.value([4, 2], bidder=1, bid=3))

    def test_two_tricks_left_visit_each_of_the_420_possible_deals_once(self):
        game = table()
        state = game.session.game.round_state
        state.hidden_cards = set(state.deck.get_copy())
        for p, hand in zip(
            state.players,
            (
                "AH AD AC AS KS KD",
                "KH JD JC JS J1 QD",
                "10H 10D 10C 10S JH J2",
            ),
        ):
            p.receive_new_hand(set(map(Card, hand.split())))
            state.hidden_cards -= p.cards
        game.place_bid(2)
        game.pass_auction()
        game.pass_auction()
        for code in "AH KH 10H AD JD 10D AC JC 10C AS JS 10S".split():
            game.play_card(code)
        obs = build_bot_observation(game.session, "A")
        deals = sample_deals(obs, 5, enumerate_limit=ShmirPlayer.ENDGAME_LIMIT)
        self.assertEqual(len(deals), 420)
        self.assertEqual(len({tuple(map(frozenset, d)) for d in deals}), 420)
        self.assertEqual(len(sample_deals(obs, 5, enumerate_limit=419)), 5)

    def test_practice_distinguishes_game_value_from_trump_points(self):
        game = table()
        state = game.session.game.round_state
        state.hidden_cards = set(state.deck.get_copy())
        for player, hand in zip(
            state.players,
            (
                "AH JD AC AS KS KD",
                "KH AD JC JS J1 QD",
                "10H 10D 10C 10S JH J2",
            ),
        ):
            player.receive_new_hand(set(map(Card, hand.split())))
            state.hidden_cards -= player.cards
        game.place_bid(1)
        game.pass_auction()
        game.pass_auction()
        game.play_card("AH")
        game.play_card("KH")
        low = _explain_play_action(game.session, {"card_code": "10H"}, "Shmir")
        self.assertIn("low point", low)
        game.play_card("10H")
        game.play_card("JD")
        side = _explain_play_action(game.session, {"card_code": "AD"}, "Shmir")
        self.assertIn("5 toward game", side)
        self.assertNotIn("Capturing", side)
        game.play_card("AD")
        jack = _explain_play_action(game.session, {"card_code": "JH"}, "Shmir")
        self.assertIn("Capturing JH earns 1 point", jack)

    def test_all_seat_counts_run_through_real_dispatch(self):
        with patch.object(ShmirPlayer, "AUCTION_SAMPLES", 4), patch.object(
            ShmirPlayer, "PLAY_SAMPLES", 4
        ):
            for n in range(3, 9):
                with self.subTest(seats=n):
                    names = "ABCDEFGH"[:n]
                    teams = [names[::2], names[1::2]] if n % 2 == 0 else None
                    game = table(names, teams, player_bot_ids=["shmir"] * n)
                    game.run_bot_turns()
                    self.assertEqual(game.session.phase, "round_complete")
                    self.assertEqual(len(game.session.game.round_state.trick_history), 6)


if __name__ == "__main__":
    unittest.main()
