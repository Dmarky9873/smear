import random
import unittest

from backend.bots.neural_3p_bot import NeuralThreePlayerBot
from backend.engine import get_legal_actions
from backend.models import AuctionState, Card, Deck, Player, RoundState, Team, TrickState


class NeuralHiddenInformationTests(unittest.TestCase):
    def _build_round_state(self, *, unseen_rotation: int) -> RoundState:
        own_hand = {
            Card("AH"),
            Card("10H"),
            Card("KC"),
            Card("QD"),
            Card("JS"),
            Card("10C"),
        }
        unseen_cards = sorted(
            set(Deck("10").get_copy()) - own_hand,
            key=lambda card: card.code,
        )
        rotation = unseen_rotation % len(unseen_cards)
        redistributed_cards = unseen_cards[rotation:] + unseen_cards[:rotation]

        player_a = Player("A", set(own_hand))
        player_b = Player("B", set(redistributed_cards[:6]))
        player_c = Player("C", set(redistributed_cards[6:12]))
        players = [player_a, player_b, player_c]
        return RoundState(
            players=players,
            current_player=player_a,
            trump=None,
            current_trick=TrickState(
                leader=player_a,
                plays=[],
                players=players,
                trump=None,
            ),
            hidden_cards=set(redistributed_cards[12:]),
            trick_history=[],
            teams=[Team([player], set()) for player in players],
            deck=Deck("10"),
        )

    def _build_bot(self, own_hand: set[Card]) -> NeuralThreePlayerBot:
        bot = NeuralThreePlayerBot("A", cards=set(own_hand))
        bot.set_match_context(
            player_names=["A", "B", "C"],
            teams=[("A",), ("B",), ("C",)],
            match_scores={"A": 4, "B": 3, "C": 2},
            target_score=21,
            auction_state=AuctionState(
                dealer_index=2,
                current_bidder_index=0,
                player_names=["A", "B", "C"],
                highest_bid=3,
                highest_bidder_name="A",
                is_complete=True,
            ),
        )
        return bot

    def test_play_choice_ignores_opponent_hands_and_hidden_cards(self):
        state_a = self._build_round_state(unseen_rotation=0)
        state_b = self._build_round_state(unseen_rotation=5)
        bot = self._build_bot(set(state_a.current_player.cards))

        random.seed(8675309)
        scores_a = [
            (card.code, score)
            for card, score, _features in bot.score_play_candidates(state_a)
        ]
        choice_a = bot.choose_card(state_a)

        random.seed(8675309)
        scores_b = [
            (card.code, score)
            for card, score, _features in bot.score_play_candidates(state_b)
        ]
        choice_b = bot.choose_card(state_b)

        self.assertEqual(scores_a, scores_b)
        self.assertEqual(choice_a, choice_b)
        self.assertIn(choice_a, get_legal_actions(state_a))
        self.assertIn(choice_b, get_legal_actions(state_b))


if __name__ == "__main__":
    unittest.main()
