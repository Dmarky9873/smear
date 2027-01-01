"""Differential tests for Shmir's fast round simulator against the game engine."""

import random
import unittest
from itertools import combinations
from unittest.mock import patch

from backend.bots.shmir_rollout import SUIT, legal_cards, play_out
from backend.bots.shmir_sampling import encode_card
from backend.engine import Game, get_legal_actions, score_round
from backend.models import Card, Deck, Play, Player, RoundState, TrickState


class ShmirRolloutTests(unittest.TestCase):
    def test_following_rules_for_each_suit_and_joker_lead(self):
        pool = list(map(Card, "10C QD KH 10H KS J2".split()))
        leader, follower, third = map(Player, "ABC")
        players = [leader, follower, third]
        for trump in "CDHS":
            for lead in map(Card, "AC AD AH AS J1".split()):
                trick = TrickState(leader, [Play(leader, lead)], players, trump)
                state = RoundState(players, follower, trump, trick, set(), [], [], Deck("10"))
                for size in range(1, len(pool) + 1):
                    for hand in combinations(pool, size):
                        follower.cards.clear()
                        follower.cards.update(hand)
                        actual = legal_cards(
                            list(map(encode_card, hand)),
                            "CDHS".index(trump),
                            SUIT[encode_card(lead)],
                        )
                        self.assertCountEqual(
                            actual, map(encode_card, get_legal_actions(state))
                        )

    def _assert_replay(self, hands, plays, expected):
        with patch("backend.models.random.shuffle", random.Random(0).shuffle):
            game = Game(3, list("ABC"), [("A",), ("B",), ("C",)])
        state = game.round_state
        state.hidden_cards = set(state.deck.get_copy())
        for player, codes in zip(state.players, hands):
            player.receive_new_hand(set(map(Card, codes.split())))
            state.hidden_cards -= player.cards

        cards = list(map(Card, plays.split()))
        for card in cards[:-1]:
            game.apply_trick_action(Play(game.curr_player, card))
        remaining = [list(map(encode_card, p.cards)) for p in state.players]
        history = list(map(encode_card, cards[:-1]))
        fast = play_out(remaining, [0, 1, 2], 0, history, encode_card(cards[-1]))
        game.apply_trick_action(Play(game.curr_player, cards[-1]))
        self.assertEqual(list(score_round(state).values()), expected)
        self.assertEqual(fast, expected)

    def test_first_joker_wins_low_stays_with_owner_and_hidden_jack_does_not_score(self):
        self._assert_replay(
            ("AH J1 AS KS QS JS", "10H J2 AC KC QC JC", "KH 10D AD KD QD JD"),
            "AH 10H KH J1 J2 10D AS AC AD KS KC KD QS QC QD JS JC JD",
            [4, 1, 0],
        )

    def test_game_point_withheld_when_two_players_capture_23_each(self):
        self._assert_replay(
            ("10D J1 JD QD QH QS", "10H 10S AH J2 JC QC", "AD JH JS KC KD KS"),
            "QH 10H JH 10D 10S KD KS J1 AH J2 KC JD JC AD QS QC JS QD",
            [1, 4, 0],
        )

    def test_generated_trajectories_from_opening_and_partial_tricks(self):
        for n in range(3, 9):
            for unit_count in (n, 2):
                for prefix in (0, 1, n + 1, 3 * n, 5 * n - 1, 6 * n - 1):
                    with self.subTest(players=n, units=unit_count, prefix=prefix):
                        self._assert_trajectory(n, unit_count, prefix)

    def _assert_trajectory(self, n, unit_count, prefix):
        rng = random.Random(10000 * n + 100 * unit_count + prefix)
        names = list("ABCDEFGH"[:n])
        units = [seat % unit_count for seat in range(n)]
        teams = [names[i::unit_count] for i in range(unit_count)]
        bidder = rng.randrange(n)
        with patch("backend.models.random.shuffle", rng.shuffle):
            game = Game(n, names, teams, starting_player_name=names[bidder])
        state = game.round_state
        deck = {encode_card(card): card for card in state.deck.get_copy()}

        def random_card():
            return rng.choice(sorted(get_legal_actions(state), key=encode_card))

        history = []
        for _ in range(prefix):
            card = random_card()
            history.append(encode_card(card))
            game.apply_trick_action(Play(game.curr_player, card))

        # Observe the actual cards spent in the simulation, including forced
        # moves. The engine independently validates turn order and legality.
        class TracedHand(list):
            def copy(self):
                return TracedHand(self)

            def remove(self, card):
                game.apply_trick_action(Play(game.curr_player, deck[card]))
                super().remove(card)

        hands = [TracedHand(sorted(map(encode_card, p.cards))) for p in state.players]
        original = [list(h) for h in hands]
        actual = play_out(
            hands, units, bidder, history, encode_card(random_card()), rng.getrandbits(n)
        )
        self.assertEqual(hands, original)
        self.assertTrue(state.is_terminal)
        self.assertEqual(actual, list(score_round(state).values()))


if __name__ == "__main__":
    unittest.main()
