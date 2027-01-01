from __future__ import annotations

import random
import unittest
from dataclasses import replace
from unittest.mock import patch

from backend.bots.shmir_sampling import encode_card, sample_deals
from backend.engine import Game, get_legal_actions
from backend.gameplay import MatchController, build_bot_observation
from backend.models import Card, Deck, Play


def _controller(names="ABC"):
    with patch("backend.models.random.shuffle", random.Random(len(names)).shuffle):
        controller = MatchController.create(len(names), list(names), None)
    controller.place_bid(1)
    for _ in names[1:]:
        controller.pass_auction()
    return controller


def _position(hands, plays, names="ABC"):
    controller = _controller(names)
    state = controller.session.game.round_state
    remaining = set(state.deck.get_copy())
    for player, codes in zip(state.players, hands):
        hand = set(map(Card, codes.split()))
        player.receive_new_hand(hand)
        remaining -= hand
    state.hidden_cards = remaining
    for code in plays.split():
        controller.play_card(code)
    return build_bot_observation(controller.session, names[0])


class ShmirSamplingTests(unittest.TestCase):
    HANDS = ("AH AD 10H JC KC JS", "AC 10C QC 10S KS AS", "KH QH JD KD J1 10D")

    def test_encoding_and_reproducibility(self):
        codes = [
            rank + suit for suit in "CDHS" for rank in "2 3 4 5 6 7 8 9 10 J Q K A".split()
        ] + ["J1", "J2"]
        self.assertEqual([encode_card(Card(c)) for c in codes], list(range(54)))
        obs = _position(self.HANDS, "AH 10S")
        renamed = _position(self.HANDS, "AH 10S", ["A Knight", "B / C", "D"])
        before = random.getstate()
        deals = sample_deals(obs, 8)
        self.assertEqual(deals, sample_deals(renamed, 16)[:8])
        self.assertEqual(before, random.getstate())
        self.assertEqual(sample_deals(obs, 0), [])
        deals[0][0].clear()
        self.assertEqual(len(deals[1][0]), 5)
        self.assertEqual(len(obs.own_hand), 5)

    def test_current_trick_and_history_distinguish_discards_from_trumping(self):
        # B discards to hearts (trump), then to diamonds. C legally trumps
        # diamonds while holding JD. Nobody has to follow a joker lead.
        for plays in ("AH 10S", "AH 10S KH AD 10C QH J1 JS QC"):
            with self.subTest(plays=plays):
                deals = sample_deals(_position(self.HANDS, plays), 96)
                b_suits = {card // 13 for _, b, _ in deals for card in b}
                self.assertNotIn(2, b_suits)  # hearts
                self.assertNotIn(4, b_suits)  # jokers
                if "AD" in plays:
                    self.assertNotIn(1, b_suits)
                    jack = encode_card(Card("JD"))
                    self.assertTrue(any(jack in c for _, _, c in deals))

    def test_overlapping_voids_weight_by_legal_completions(self):
        obs = _position(
            ("AH AD 10H JC KC JS", "AC 10D JD 10S KS AS", "KH QH QC QS J1 J2"),
            "AH 10S KH AD 10D QC",
        )
        # B can take the three diamonds, C can take four hearts/jokers,
        # and five cards are eligible for either seat. Counting pairs of
        # four-card hands gives 1,875 deals, 350 with all diamonds in B.
        # Sampling B uniformly before C would give just 5 / 70 here.
        deals = sample_deals(obs, 3000)
        all_diamonds = sum(sum(card // 13 == 1 for card in b) == 3 for _, b, _ in deals)
        self.assertAlmostEqual(all_diamonds / len(deals), 350 / 1875, delta=0.03)

    def test_sampled_hands_replay_all_observed_moves_in_engine(self):
        for n in range(3, 9):
            names = list("ABCDEFGH"[:n])
            controller = _controller(names)
            state = controller.session.game.round_state
            deck = {encode_card(c): c for c in Deck(state.deck.low).get_copy()}
            rng = random.Random(n)
            seen = {name: set() for name in names}
            history = []
            with self.subTest(players=n):
                while not state.is_terminal:
                    me = state.current_player.name
                    obs = build_bot_observation(controller.session, me)
                    for hands in sample_deals(obs, 2):
                        self.assertEqual(
                            [len(h) for h in hands], [p.hand_size for p in obs.players]
                        )
                        self.assertEqual(
                            set(hands[names.index(me)]), set(map(encode_card, obs.own_hand))
                        )
                        covered = {deck[c] for hand in hands for c in hand} | set(history)
                        self.assertEqual(len(deck) - len(covered), obs.hidden_card_count)
                        with patch("backend.models.random.shuffle", rng.shuffle):
                            replay = Game(n, names, controller.session.teams)
                        for player, hand in zip(replay.round_state.players, hands):
                            player.receive_new_hand(seen[player.name] | {deck[c] for c in hand})
                        for card in history:
                            replay.apply_trick_action(Play(replay.curr_player, card))
                    card = rng.choice(sorted(get_legal_actions(state), key=encode_card))
                    history.append(card)
                    seen[me].add(card)
                    controller.play_card(card.code)

    def test_inconsistent_counts_are_rejected(self):
        obs = _position(self.HANDS, "AH 10S")
        with self.assertRaisesRegex(ValueError, "card counts"):
            sample_deals(replace(obs, hidden_card_count=0), 1)


if __name__ == "__main__":
    unittest.main()
