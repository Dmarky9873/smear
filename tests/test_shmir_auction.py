"""Compare Shmir's three-seat auction forecasts with the original search bots."""

import random
import unittest

from backend.bots.omniscient_minimax_n_trick_bot import OmniscientMinimaxNTrickPlayer
from backend.bots.optimal_bot import OptimalBotPlayer
from backend.bots.search_eval import build_round_state_for_world, choose_rollout_card
from backend.bots.shmir_auction import choose, forecast, project
from backend.bots.shmir_sampling import encode_card
from backend.engine import Auction, apply_trick_action_for_search, score_round
from backend.models import Card, Deck, Play

NAMES = ["A", "B", "C"]
TEAMS = [(name,) for name in NAMES]


def round_for(hands, leader):
    return build_round_state_for_world(
        player_names=NAMES,
        teams=TEAMS,
        starting_player_name=leader,
        hands=hands,
        hidden_cards=set(Deck("10").get_copy()).difference(*hands.values()),
        low="10",
    )


def encode(hands):
    return [sorted(map(encode_card, hands[name])) for name in NAMES]


class ShmirAuctionTests(unittest.TestCase):
    def test_projection_matches_six_tricks_of_engine_rollout_for_each_leader(self):
        rng = random.Random(412)
        deck = Deck("10").get_copy()
        for _ in range(40):
            rng.shuffle(deck)
            hands = {name: set(deck[6 * i : 6 * i + 6]) for i, name in enumerate(NAMES)}
            cards = encode(hands)
            for seat, leader in enumerate(NAMES):
                state = round_for(hands, leader)
                while not state.is_terminal:
                    card = choose_rollout_card(state)
                    apply_trick_action_for_search(state, Play(state.current_player, card))
                totals = score_round(state)
                self.assertEqual(project(cards, seat), [totals[name] for name in NAMES])
                self.assertEqual(cards, encode(hands))

    def test_ordinary_bidder_resamples_everything_beyond_its_hypothetical_hand(self):
        deck = list(map(encode_card, Deck("10").get_copy()))
        random.Random(99).shuffle(deck)
        hands = [deck[:6], deck[6:12], deck[12:18]]
        changed = [deck[12:18], hands[1], deck[18:] + deck[:2]]
        for informed in (False, True):
            actual = forecast(hands, [1], random.Random(1), informed=informed)[1]
            other = forecast(changed, [1], random.Random(1), informed=informed)[1]
            if informed:
                self.assertEqual(actual, [[project(hands, k) for k in range(3)]])
                self.assertNotEqual(actual, other)
            else:
                self.assertEqual(actual, other)

    def _compare(self, bot_type, deal, history, scores, target):
        hands = {name: set(map(Card, codes.split())) for name, codes in zip(NAMES, deal)}
        auction = Auction(NAMES, dealer="C")
        for bid in history:
            auction.apply_event(
                next(a for a in auction.legal_actions() if (a.amount or 0) == bid)
            )
        state = auction.state
        actor = state.current_bidder_name
        bot = bot_type(actor, hands[actor])
        bot.set_match_context(
            player_names=NAMES,
            teams=TEAMS,
            match_scores=dict(zip(NAMES, scores)),
            target_score=target,
            round_state=(
                round_for(hands, actor) if bot_type == OmniscientMinimaxNTrickPlayer else None
            ),
        )
        # Evaluate both policies on identical worlds. Only the reference bot
        # generates them, and only the fast policy uses projected point vectors.
        worlds = bot._build_auction_worlds(state)
        points = [[project(encode(w["hands"]), k) for k in range(3)] for w in worlds]
        bidder = NAMES.index(state.highest_bidder_name) if state.highest_bid else -1
        prediction = choose(
            points,
            NAMES.index(actor),
            scores,
            target,
            state.highest_bid or 0,
            bidder,
            len(history) == 2,
        )
        self.assertEqual(prediction, bot.choose_auction_action(state).amount or 0)
        return prediction

    def test_middle_and_last_replies_against_full_auction_search(self):
        # B and C have no aces or tens so even after passes they reach the
        # search stage, bypassing the separate guaranteed opening rule.
        deal = ("AH AD AS AC 10C 10D", "J1 JH QD KD JS KC", "J2 QH JD KS QC JC")
        for bot in (OmniscientMinimaxNTrickPlayer, OptimalBotPlayer):
            for history in ((0,), (1,), (4,), (6,), (0, 0), (1, 0), (1, 3), (0, 6)):
                with self.subTest(bot=bot.__name__, history=history):
                    self._compare(bot, deal, history, [19, 18, -2], 21)

    def test_cap_creates_a_tie_and_pass_is_preferred(self):
        capped = ("JH KH QD JS AC KD", "JD 10D AD 10H QH 10C", "QS KC AH JC KS J1")
        bot = OmniscientMinimaxNTrickPlayer
        self.assertEqual(self._compare(bot, capped, (2,), [10, 10, 10], 11), 0)

    def test_middle_bidder_jumps_but_last_bidder_takes_cheapest_contract(self):
        deal = ("JH QC JC KD 10S AC", "JD KH AD J2 J1 QH", "QD KS JS KC 10H AS")
        bot = OmniscientMinimaxNTrickPlayer
        self.assertEqual(self._compare(bot, deal, (1,), [4, 7, 9], 21), 6)
        self.assertEqual(self._compare(bot, deal, (1, 0), [4, 7, 9], 21), 2)


if __name__ == "__main__":
    unittest.main()
