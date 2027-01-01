"""Fair, full-round Monte Carlo search for the house rules of Smear."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from random import Random

try:
    from backend.constants import RANK_ORDER
    from backend.engine import get_legal_actions, get_legal_auction_actions
    from backend.models import AuctionEvent, Card
except ImportError:
    from constants import RANK_ORDER
    from engine import get_legal_actions, get_legal_auction_actions
    from models import AuctionEvent, Card

from . import shmir_auction
from .base import BotPlayer
from .observation import BotObservation
from .shmir_rollout import JOKER, RANK, SUIT, play_out
from .shmir_sampling import encode_card, sample_deals


@dataclass(frozen=True, slots=True)
class _Estimate:
    lead: int
    strength: float
    guaranteed: int
    suits: list[list[int]]
    opening_lead: int


def _estimate(hand: list[int], low: int, partners: int) -> _Estimate:
    """Fast opponent model, used only to predict bids and opening leads."""
    suits = [[] for _ in range(5)]
    for c in hand:
        suits[SUIT[c]].append(c)
    best = -1.0
    opening_key = ()
    for suit in range(4):
        cards = suits[suit]
        if not cards:
            continue
        top = max(cards)
        high = RANK[top] == 14
        bottom = RANK[min(cards)] == low
        # A common opening promises an ace and/or the deck low. When
        # several suits qualify, length and top rank break ties.
        key = (high + bottom, len(cards), RANK[top], suit)
        if key > opening_key:
            opening_key, opening_lead = key, top
        # Top trumps and length help cash jokers and win game. A lone
        # jack or joker, on the other hand, is often forced under the ace.
        strength = (
            0.45
            + 1.15 * high
            + 0.9 * bottom
            + 0.44 * (len(cards) - 1)
            + 0.36 * (RANK[top] == 13)
            + 0.46 * len(suits[JOKER])
            + 0.3 * (suit * 13 + 9 in cards and len(cards) > 1)
            + 0.48 * partners
        )
        if strength > best:
            best, lead = strength, top
    return _Estimate(lead, best, opening_key[0], suits, opening_lead)


class _Position:
    """Public context shared by all actions and all sampled hands."""

    def __init__(self, obs: BotObservation):
        seats = {name: i for i, name in enumerate(obs.player_names)}
        self.me = seats[obs.perspective_player_name]
        self.n = len(seats)
        self.low = RANK_ORDER[obs.deck_low]
        self.units = [0] * self.n
        self.partners = [0] * self.n
        scores = obs.match_score_map
        self.scores = []
        for unit, team in enumerate(obs.teams):
            self.scores.append(scores[" / ".join(team)])
            for name in team:
                self.units[seats[name]] = unit
                self.partners[seats[name]] = len(team) - 1
        self.us = self.units[self.me]
        self.three_solo = self.n == 3 and len(self.scores) == 3 and self.low == 10
        self.seat_scores = [self.scores[unit] for unit in self.units]
        self.opponents = sum(1 << i for i, unit in enumerate(self.units) if unit != self.us)
        self.target = obs.target_score
        self.bidder = seats.get(obs.auction.highest_bidder_name, -1)
        self.bid = obs.auction.highest_bid or 0
        self.bids = [
            (seats[event.bidder_name], event.amount or 0) for event in obs.auction.bid_history
        ]
        self.later = [
            (self.me + offset) % self.n for offset in range(1, self.n - len(self.bids))
        ]
        self.history = []
        self.played = [[] for _ in seats]
        for trick in (*obs.trick_history, obs.current_trick):
            for play in trick.plays:
                card = encode_card(play.card)
                self.history.append(card)
                self.played[seats[play.player_name]].append(card)

        # Estimate the race to the target with a softmax over projected
        # scores. Three solo players can spend many rounds stuck at the
        # non-bidder cap. A wider scale keeps a lead from looking decisive.
        # Precompute every possible delta, including a failed six contract.
        leader = max(self.scores)
        self.close = leader >= self.target - 6
        scale = 8.0 if self.three_solo else 4.5 + 0.13 * min(21, self.target - leader)
        self.equity = [
            {
                delta: exp(max(-60, (min(score + delta, self.target - 1) - leader) / scale))
                for delta in range(-6, 7)
            }
            for score in self.scores
        ]

    def winning_lead(self, cards: list[int], bid: int) -> int | None:
        """Ace and deck low are unconditional even if all other tricks are lost."""
        needed = max(bid, self.target - self.scores[self.us])
        if needed > 2:
            return None
        for suit in range(4):
            ace = suit * 13 + 12
            low = suit * 13 + self.low - 2
            if (ace in cards) + (low in cards) >= needed:
                return ace if ace in cards else low
        return None

    def value(self, points: list[int], bidder: int, bid: int) -> float:
        unit = self.units[bidder]
        made = points[unit] >= bid
        if made and self.scores[unit] + points[unit] >= self.target:
            return float(unit == self.us)
        weights = [table[p] for table, p in zip(self.equity, points)]
        if not made:
            weights[unit] = self.equity[unit][-bid]
        if self.three_solo:
            # Trials with two search opponents favored a continuing game
            # over a risky race. At equal scores use even odds against the
            # field, while actual match wins and losses above stay exact.
            weights[self.us] *= 2.0
        return weights[self.us] / sum(weights)

    def weight(self, estimates: dict[int, _Estimate]) -> float:
        """Soft evidence, never a hard exclusion based on how someone bids."""
        weight = 1.0
        high = 0
        for seat, bid in self.bids:
            if seat != self.me:
                est = estimates[seat]
                if high == 0:
                    if self.three_solo:
                        wrong_suit = (
                            seat == self.bidder
                            and self.history
                            and SUIT[est.opening_lead] != SUIT[self.history[0]]
                        )
                        if est.guaranteed and (bid != est.guaranteed or wrong_suit):
                            weight *= 0.055
                        elif not est.guaranteed and bid in (1, 2):
                            weight *= 0.25
                    elif bid <= 2 and bid != est.guaranteed:
                        weight *= 0.32
                elif bid:
                    # Late defensive raises say less about the cards.
                    expected = 1.65 * est.strength - 1.35
                    if not self.close:
                        weight *= max(0.12, min(1.0, 0.85 + 0.34 * (expected - bid)))
                    elif bid >= 4:
                        weight *= max(0.45, min(1.0, 0.95 + 0.15 * (expected - bid)))
                elif est.strength >= high + 1:
                    weight *= 0.65
                if seat == self.bidder and self.history:
                    lead = self.history[0]
                    cards = est.suits[SUIT[lead]]
                    # Winning bidders tend to choose length and to draw
                    # trump from the top. Keep some mass on a surprise lead.
                    if len(cards) == 1:
                        weight *= 0.25
                    elif SUIT[est.lead] == SUIT[lead]:
                        weight *= 2.0
                    if RANK[lead] != 14 and RANK[max(cards)] == 14:
                        weight *= 0.4
            high = max(high, bid)
        return weight

    def reserve(self, seat: int, est: _Estimate, rng: Random) -> int:
        # Estimate how far a later player will go. Opponents frequently
        # defend game point even when the hand alone does not justify it.
        strength = 1.6 * est.strength - 1.2
        if self.close:
            pressure = 4.75 if seat != self.later[-1] else 4.1
            strength = 0.5 * strength + 0.5 * pressure
        return min(6, round(rng.gauss(strength, 1.05)))

    def predict_three_player(
        self,
        amount: int,
        estimates: dict[int, _Estimate],
        forecasts: shmir_auction.Forecasts,
        reads=None,
        sample_index: int = 0,
    ) -> tuple[int, int, bool]:
        """Predict jumps and blocking bids, including the forced last bid.

        The third return value indicates a predicted bidder who committed
        to a suit by opening on guaranteed points in this simulation.
        """
        bidder, high = (self.me, amount) if amount else (self.bidder, self.bid)
        # Passing may leave an earlier opener in charge. Count the
        # opening signal only if no intervening raise displaced that bid.
        committed = (
            bidder >= 0
            and bidder != self.me
            and high == estimates[bidder].guaranteed
            and sum(bool(bid) for _, bid in self.bids) == 1
        )
        for seat in self.later:
            if high == 6:
                break
            opening = not high and estimates[seat].guaranteed > 0
            reply = (
                estimates[seat].guaranteed
                if opening
                else shmir_auction.choose(
                    forecasts[seat],
                    seat,
                    self.seat_scores,
                    self.target,
                    high,
                    bidder,
                    last=seat == self.later[-1],
                )
            )
            if reads is not None and high and len(forecasts[seat]) > 1:
                # Use the same draw for every offer in this sampled deal,
                # with a different low-discrepancy sequence for each seat.
                step = (0.61803398875, 0.41421356237, 0.73205080757)[seat]
                reply = reads[seat].adjust_bid(
                    reply, high, estimates[seat].strength, ((sample_index + 0.5) * step) % 1
                )
            if reply:
                bidder, high, committed = seat, reply, opening
        return bidder, high, committed

    def predict_auction(
        self,
        amount: int,
        estimates: dict[int, _Estimate],
        reserves: dict[int, int],
    ) -> tuple[int, int]:
        """Play out the rest of the one-lap auction, including a forced bid."""
        bidder, high = (self.me, amount) if amount else (self.bidder, self.bid)
        for seat in self.later:
            if not high:
                high = max(1, estimates[seat].guaranteed)
                bidder = seat
            elif reserves[seat] > high and (
                self.units[seat] != self.units[bidder] or reserves[seat] >= high + 2
            ):
                bidder, high = seat, high + 1
        return bidder, high


class ShmirPlayer(BotPlayer):
    """Compare legal decisions over shared, public-information samples."""

    # The 3-player fifth trick has at most C(8, 2) * C(6, 2) allocations.
    ENDGAME_LIMIT = 420
    AUCTION_SAMPLES = 112
    PLAY_SAMPLES = 96

    def choose_auction_action_from_observation(
        self, observation: BotObservation
    ) -> AuctionEvent:
        legal = get_legal_auction_actions(observation.auction.to_state())
        if len(legal) == 1:
            return legal[0]
        pos = _Position(observation)
        leads = sorted(encode_card(c) for c in observation.own_hand if not c.is_joker)
        # A larger bid never adds points. In last seat it cannot deter a
        # later bidder either, so the cheapest contract dominates.
        if not pos.later:
            legal = [a for a in legal if not a.amount or a.amount == pos.bid + 1]
            if len(legal) == 1 or pos.winning_lead(leads, pos.bid + 1) is not None:
                return next(a for a in legal if a.amount)
        rng = Random(bytes(leads))
        values = {a.amount or 0: [0.0] * len(leads) for a in legal}
        for i, hands in enumerate(sample_deals(observation, self.AUCTION_SAMPLES)):
            estimates = {
                seat: _estimate(hand, pos.low, pos.partners[seat])
                for seat, hand in enumerate(hands)
                if seat != pos.me
            }
            weight = pos.weight(estimates)
            if pos.three_solo:
                # One in four trials models opponents with unusually precise
                # information. Even then they see only our hypothetical deal.
                forecasts = shmir_auction.forecast(hands, pos.later, rng, informed=i % 4 == 0)
                aggressive = pos.opponents if i % 3 != 0 else 0
            else:
                reserves = {seat: pos.reserve(seat, estimates[seat], rng) for seat in pos.later}
                aggressive = pos.opponents if i % 5 == 0 else 0
            # A bid only affects the scoring of the resulting tricks. Reuse
            # the full-round outcomes for different prices of the same lead.
            outcomes = {}
            for offer, totals in values.items():
                if pos.three_solo:
                    bidder, amount, committed = pos.predict_three_player(
                        offer, estimates, forecasts
                    )
                else:
                    bidder, amount = pos.predict_auction(offer, estimates, reserves)
                    committed = False
                if bidder == pos.me:
                    choices = leads
                else:
                    est = estimates[bidder]
                    choices = (est.opening_lead if committed else est.lead,)
                for j, card in enumerate(choices):
                    if card not in outcomes:
                        outcomes[card] = play_out(
                            hands, pos.units, bidder, [], card, aggressive
                        )
                    value = weight * pos.value(outcomes[card], bidder, amount)
                    if bidder == pos.me:
                        totals[j] += value
                    else:
                        for k in range(len(leads)):
                            totals[k] += value
        # Maximize over opening cards *after* averaging over hidden hands.
        # Choosing a different suit in each sample would overvalue bidding.
        return max(legal, key=lambda a: (max(values[a.amount or 0]), -(a.amount or 0)))

    def choose_card_from_observation(self, observation: BotObservation) -> Card:
        legal = get_legal_actions(observation.to_legacy_round_state())
        if len(legal) == 1:
            return next(iter(legal))
        pos = _Position(observation)
        cards = {encode_card(card): card for card in legal}
        if not pos.history:
            winner = pos.winning_lead(list(cards), pos.bid)
            if winner is not None:
                return cards[winner]
        # Jokers have identical strength and point value.
        if 52 in cards:
            cards.pop(53, None)
        values = dict.fromkeys(sorted(cards), 0.0)
        endgame = len(observation.own_hand) == 2
        deals = sample_deals(
            observation,
            self.PLAY_SAMPLES,
            enumerate_limit=self.ENDGAME_LIMIT if endgame else 0,
        )
        for i, hands in enumerate(deals):
            estimates = {
                seat: _estimate(hand + pos.played[seat], pos.low, pos.partners[seat])
                for seat, hand in enumerate(hands)
                if seat != pos.me
            }
            weight = pos.weight(estimates)
            # In small endings average both response styles on every deal,
            # so the enumeration order cannot affect the preferred card.
            if endgame:
                contest = 0.65 if pos.three_solo else 0.2
                styles = ((0, 1.0 - contest), (pos.opponents, contest))
            else:
                contest_now = i % 3 != 0 if pos.three_solo else i % 5 == 0
                styles = ((pos.opponents if contest_now else 0, 1.0),)
            for aggressive, fraction in styles:
                for card in values:
                    points = play_out(
                        hands,
                        pos.units,
                        pos.bidder,
                        pos.history,
                        card,
                        aggressive,
                    )
                    values[card] += fraction * weight * pos.value(points, pos.bidder, pos.bid)
        return cards[max(values, key=values.get)]
