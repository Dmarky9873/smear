"""Shmir's experimental match-aware policy. All inference runs on public views."""

from __future__ import annotations

from random import Random

try:
    from backend.engine import get_legal_actions, get_legal_auction_actions
    from backend.models import AuctionEvent, Card
except ImportError:
    from engine import get_legal_actions, get_legal_auction_actions
    from models import AuctionEvent, Card

from .observation import BotObservation
from .shmir_auction import forecast
from .shmir_bidnet import BidEvidence, MODEL_FILE as BIDS_FILE, contract_probability
from .shmir_bot import ShmirPlayer, _Position, _estimate
from .shmir_doubles import applies, choose_bid, choose_card
from .shmir_endgame import Endgame, informed_weight
from .shmir_equity import MatchEquity
from .shmir_memory import OpponentMemory
from .shmir_neural import MODEL_PATH
from .shmir_rollout import play_out
from .shmir_sampling import encode_card, sample_deals


def _opening_deals(obs, me: int, count: int):
    """Balanced three-player sampling before any card has been played.

    There are sixteen unseen cards. In a batch of eight, each is undealt
    twice and held three times by each rival. Shuffle each 12-card remainder
    independently. Both assignments have identical prior probability.
    """
    own = sorted(map(encode_card, obs.own_hand))
    unseen = [c for c in range(54) if (c >= 52 or c % 13 >= 8) and c not in own]
    if len(own) != 6 or len(unseen) != 16 or obs.hidden_card_count != 4:
        raise ValueError("expected an unopened three-player hand")
    rng = Random(bytearray([8, me, *own, 255]))
    a, b = [seat for seat in range(3) if seat != me]
    for _ in range((count + 7) // 8):
        rng.shuffle(unseen)
        for start in range(0, 16, 4):
            active = unseen[:start] + unseen[start + 4:]
            rng.shuffle(active)
            hands = [[], [], []]
            hands[me] = own
            hands[a], hands[b] = active[:6], active[6:]
            for _ in range(2):
                yield hands.copy()
                count -= 1
                if count == 0:
                    return
                hands[a], hands[b] = hands[b], hands[a]


def _forecast(pos, reads, hands, index, rng):
    """Each later seat has its own probability of the tactical reply model."""
    # A common quantile lets similar seats share a projection. Different reads
    # can still produce different models within the same auction.
    q = ((index + 0.5) * 0.75487766625) % 1.0
    ordinary, tactical = [], []
    for seat in pos.later:
        (tactical if q < reads[seat].informed else ordinary).append(seat)
    estimates = forecast(hands, ordinary, rng, informed=False)
    if tactical:
        estimates.update(forecast(hands, tactical, rng, informed=True))
    return estimates


class _Search:
    """Per-decision cache. No observations survive beyond a match."""

    def __init__(self, pos, reads, blend):
        self.pos = pos
        self.reads = reads
        self.evidence = BidEvidence(pos) if blend and pos.bids and pos.target == 21 else None
        self.blend = blend
        self.biases = []
        high = 0
        for seat, bid in pos.bids:
            if high and seat != pos.me:
                self.biases.append((seat, high, bid))
            high = max(high, bid)
        self.rivals = [i for i in range(pos.n) if i != pos.me]
        self.contest = {
            i: min(0.94, max(0.18, 0.65 + reads[i].contest_bias + reads[i].trump_bias))
            for i in self.rivals
        }

    def weight(self, estimates):
        weight = self.pos.weight(estimates)
        if self.evidence is not None:
            # Both models use the same observed bids. Pool their likelihoods
            # instead of treating correlated estimates as independent evidence.
            blend = self.blend if not self.pos.history else self.blend / 2
            weight *= (self.evidence.weight(estimates) / weight) ** blend
        for seat, high, bid in self.biases:
            weight *= self.reads[seat].bid_weight(high, bid, estimates[seat].strength)
        return weight

    def style(self, index):
        # Use a different sequence from the tactical auction model.
        q = ((index + 0.5) * 0.2360679775) % 1
        return sum(1 << seat for seat in self.rivals if q < self.contest[seat])

    def exact_styles(self):
        # Integrate the two marginal contest probabilities over a shared
        # uniform draw. No weight depends on the enumeration order.
        a, b = sorted(self.rivals, key=self.contest.get)
        return [(mask, p) for mask, p in (
            (0, 1 - self.contest[b]),
            (1 << b, self.contest[b] - self.contest[a]),
            (self.pos.opponents, self.contest[a]),
        ) if p > 0]


def _separated(values, mass: float, margin: float) -> bool:
    """Stop early only for a decisive gap in averaged match values."""
    if len(values) < 2 or mass <= 0:
        return False
    best, second = sorted(values, reverse=True)[:2]
    return best - second > mass * margin


class ShmirV3Player(ShmirPlayer):
    """Fair match search with bounded, reproducible decision budgets."""

    MODEL_FILE_EQUITY = MODEL_PATH
    MODEL_FILE_BIDS = BIDS_FILE
    EQUITY_BLEND = 0.16
    TEAM_EQUITY_BLEND = 0.35
    BID_BLEND = 0.35
    AUCTION_SAMPLES = 144
    PLAY_SAMPLES = 112

    def __init__(self, name: str, cards=None):
        super().__init__(name, cards)
        self.memory = OpponentMemory()

    def reset_match_memory(self) -> None:
        self.memory.reset()

    def observe_completed_round(self, observation: BotObservation) -> None:
        self.memory.record(observation)

    def snapshot_memory(self) -> dict:
        return self.memory.snapshot()

    def restore_memory(self, data: dict) -> None:
        self.memory.restore(data)

    def _equity(self, pos, obs):
        blend = self.EQUITY_BLEND if pos.three_solo else self.TEAM_EQUITY_BLEND
        return MatchEquity(pos, obs.auction.dealer_index, blend)

    def choose_auction_action_from_observation(self, observation: BotObservation) -> AuctionEvent:
        legal = get_legal_auction_actions(observation.auction.to_state())
        if len(legal) == 1:
            return legal[0]
        pos = _Position(observation)
        reads = self.memory.reads(observation)
        evaluate = self._equity(pos, observation)
        if applies(observation):
            count = self.AUCTION_SAMPLES if pos.close or pos.bid >= 3 else min(96, self.AUCTION_SAMPLES)
            return choose_bid(observation, samples=count, reads=reads, value=evaluate)
        if not pos.three_solo:
            return ShmirPlayer(self.name).choose_auction_action_from_observation(observation)

        own = sorted(map(encode_card, observation.own_hand))
        leads = [c for c in own if c < 52]
        if not pos.later:
            legal = [a for a in legal if not a.amount or a.amount == pos.bid + 1]
            if len(legal) == 1 or pos.winning_lead(leads, pos.bid + 1) is not None:
                return next(a for a in legal if a.amount)
        search = _Search(pos, reads, self.BID_BLEND)
        # A trained make rate is conditional on having won that bid. Use it
        # to spend more samples on borderline hands, never as a substitute
        # for the counterfactual rollouts of a pass or a raise.
        prior = None
        if self.BID_BLEND and not pos.close and pos.bid < 4:
            prior = contract_probability(pos, pos.me, _estimate(own, pos.low, 0), max(pos.bid + 1, 3))
        difficult = pos.close or pos.bid >= 4 or (prior is not None and 0.3 < prior < 0.7)
        count = self.AUCTION_SAMPLES if difficult else min(self.AUCTION_SAMPLES, 88)
        values = {a.amount or 0: [0.0] * len(leads) for a in legal}
        rng = Random(bytes(leads))
        end = Endgame(pos, reads) if pos.close else None
        mass = 0.0
        for i, hands in enumerate(_opening_deals(observation, pos.me, count)):
            estimates = {s: _estimate(h, pos.low, 0) for s, h in enumerate(hands) if s != pos.me}
            weight = search.weight(estimates)
            projections = _forecast(pos, reads, hands, i, rng)
            style = search.style(i)
            if end:
                weight *= end.prepare(hands, estimates, projections, style, sample_index=i)
            mass += weight
            outcomes = {}
            for offer, totals in values.items():
                if end:
                    bidder, amount, committed = end.predict(offer)
                else:
                    bidder, amount, committed = pos.predict_three_player(
                        offer, estimates, projections, reads, sample_index=i
                    )
                if bidder == pos.me:
                    choices = leads
                elif end:
                    choices = (end.lead(bidder, committed),)
                else:
                    est = estimates[bidder]
                    choices = (est.opening_lead if committed else est.lead,)
                for j, card in enumerate(choices):
                    if card not in outcomes:
                        outcomes[card] = play_out(hands, pos.units, bidder, [], card, style)
                    value = weight * evaluate(outcomes[card], bidder, amount)
                    if bidder == pos.me:
                        totals[j] += value
                    else:
                        for k in range(len(totals)):
                            totals[k] += value
            if i + 1 in (48, 88) and _separated(
                [max(t) for t in values.values()], mass, 0.13 if pos.close else 0.055
            ):
                break
        return max(legal, key=lambda a: (max(values[a.amount or 0]), -(a.amount or 0)))

    def choose_card_from_observation(self, observation: BotObservation) -> Card:
        allowed = get_legal_actions(observation.to_legacy_round_state())
        if len(allowed) == 1:
            return next(iter(allowed))
        pos = _Position(observation)
        reads = self.memory.reads(observation)
        evaluate = self._equity(pos, observation)
        if applies(observation):
            count = self.PLAY_SAMPLES if pos.close or not pos.history else min(88, self.PLAY_SAMPLES)
            return choose_card(observation, samples=count, reads=reads, value=evaluate)
        if not pos.three_solo:
            return ShmirPlayer(self.name).choose_card_from_observation(observation)
        cards = {encode_card(card): card for card in allowed}
        if not pos.history:
            winner = pos.winning_lead(list(cards), pos.bid)
            if winner is not None:
                return cards[winner]
        if 52 in cards:
            cards.pop(53, None)
        if len(cards) == 1:
            return next(iter(cards.values()))
        search = _Search(pos, reads, self.BID_BLEND)
        ending = len(observation.own_hand) == 2
        exact = search.exact_styles() if ending else None
        totals = dict.fromkeys(sorted(cards), 0.0)
        mass = 0.0
        count = self.PLAY_SAMPLES if pos.close or not pos.history else min(self.PLAY_SAMPLES, 80)
        deals = (
            sample_deals(observation, count, enumerate_limit=self.ENDGAME_LIMIT if ending else 0)
            if pos.history else _opening_deals(observation, pos.me, count)
        )
        for i, hands in enumerate(deals):
            full = [h + pos.played[s] for s, h in enumerate(hands)]
            estimates = {s: _estimate(h, pos.low, 0) for s, h in enumerate(full) if s != pos.me}
            weight = search.weight(estimates) * informed_weight(pos, full, estimates, reads)
            mass += weight
            for style, fraction in exact or ((search.style(i), 1.0),):
                for card in totals:
                    points = play_out(hands, pos.units, pos.bidder, pos.history, card, style)
                    totals[card] += weight * fraction * evaluate(points, pos.bidder, pos.bid)
            if not ending and i + 1 in (40, 80) and _separated(
                list(totals.values()), mass, 0.10 if pos.close else 0.045
            ):
                break
        return cards[max(totals, key=totals.get)]
