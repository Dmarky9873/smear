"""Partnership policy for Shmir. Both pairs can sit in any seat order.

Use a single simulated team score for each contract. A teammate's opening
and their choice to feed (or withhold) a point are public evidence, never
permission to inspect their cards. All candidate actions share the same
sampled deal, player tendencies and willingness to raise.
"""

from __future__ import annotations

from collections.abc import Callable
from random import Random
from typing import TYPE_CHECKING

try:
    from backend.engine import get_legal_actions, get_legal_auction_actions
    from backend.models import AuctionEvent, Card
except ImportError:
    from engine import get_legal_actions, get_legal_auction_actions
    from models import AuctionEvent, Card

from .observation import BotObservation
from .shmir_bot import _Estimate, _Position, _estimate
from .shmir_rollout import GAME, JOKER, POWER, RANK, SUIT, play_out
from .shmir_sampling import encode_card, sample_deals

if TYPE_CHECKING:
    from .shmir_memory import SeatRead

_Value = Callable[[list[int], int, int], float]


def applies(observation: BotObservation) -> bool:
    return len(observation.teams) == 2 and all(len(t) == 2 for t in observation.teams)


def _point(card: int, trump: int) -> bool:
    return SUIT[card] == JOKER or (SUIT[card] == trump and RANK[card] == 11)


class _Partnership(_Position):
    def __init__(self, obs: BotObservation, reads: tuple[SeatRead, ...] | None):
        super().__init__(obs)
        self.reads = reads
        self.partner = next(
            i for i, team in enumerate(self.units) if team == self.us and i != self.me
        )
        self.rivals = [i for i, team in enumerate(self.units) if team != self.us]
        self.contest = {
            i: (
                min(0.95, max(0.05, 0.25 + reads[i].contest_bias + reads[i].trump_bias))
                if reads
                else 0.25
            )
            for i in self.rivals
        }
        self.partner_high = self.bidder == self.partner
        self.uncontested = sum(bool(amount) for _, amount in self.bids) == 1
        # A player who followed a teammate's trump ace with an ordinary
        # trump may have lacked a jack or joker to bank on that trick.
        self.skipped = []
        if self.history:
            trump = SUIT[self.history[0]]
            leader = self.bidder
            for start in range(0, len(self.history), 4):
                trick = self.history[start : start + 4]
                power = POWER[trump][SUIT[trick[0]]]
                winner = leader
                high = 0
                for j, card in enumerate(trick):
                    seat = (leader + j) % 4
                    if (
                        high == 28
                        and seat != self.me
                        and self.units[winner] == self.units[seat]
                        and not _point(card, trump)
                    ):
                        self.skipped.append(seat)
                    if power[card] > high:
                        high, winner = power[card], seat
                leader = winner

    def evidence(self, hands: list[list[int]], estimates: dict[int, _Estimate]) -> float:
        weight = self.weight(estimates)
        if self.reads:
            high = 0
            for seat, bid in self.bids:
                if seat != self.me:
                    weight *= self.reads[seat].bid_weight(high, bid, estimates[seat].strength)
                high = max(high, bid)
        if self.partner_high and self.bid >= 3:
            # An unforced high partnership bid makes hands with trump
            # control more plausible, but leave room for a defensive jump.
            strength = estimates[self.partner].strength
            weight *= min(1.3, max(0.45, 1.0 + 0.3 * (strength - self.bid)))
        for seat in self.skipped:
            if any(_point(c, SUIT[self.history[0]]) for c in hands[seat]):
                weight *= 0.45
        return weight

    def reply(
        self, seat: int, estimate: _Estimate, high: int, bidder: int, reserve: int, quantile: float
    ) -> int:
        if high == 6:
            return 0
        forced = not high and seat == self.later[-1]
        if not high:
            reply = estimate.guaranteed or int(forced or reserve >= 2)
        elif self.units[bidder] == self.units[seat]:
            # A partner needn't compete with our contract. Taking over
            # costs at least one extra point and changes who calls trump.
            reply = high + 1 if reserve >= high + 2 and estimate.strength >= 3 else 0
        elif reserve > high:
            # A strong hand can jump to deny a cheap overcall. Avoid jumps
            # if only a partner or nobody will get to answer.
            later = self.later[self.later.index(seat) + 1 :]
            threatened = any(self.units[s] != self.units[seat] for s in later)
            jump = threatened and reserve >= high + 2 and quantile < 0.35
            reply = high + 1 + int(jump)
        else:
            reply = 0
        if self.reads:
            reply = self.reads[seat].adjust_bid(reply, high, estimate.strength, quantile)
        return max(int(forced), reply)


def choose_bid(
    observation: BotObservation,
    *,
    samples: int = 112,
    reads: tuple[SeatRead, ...] | None = None,
    value: _Value | None = None,
) -> AuctionEvent:
    legal = get_legal_auction_actions(observation.auction.to_state())
    if len(legal) == 1:
        return legal[0]
    pos = _Partnership(observation, reads)
    evaluate = value or pos.value
    leads = sorted(encode_card(c) for c in observation.own_hand if not c.is_joker)
    if not pos.later:
        legal = [a for a in legal if not a.amount or a.amount == pos.bid + 1]
        if len(legal) == 1 or pos.winning_lead(leads, pos.bid + 1) is not None:
            return next(a for a in legal if a.amount)
    rng = Random(bytes(leads))
    totals = {a.amount or 0: [0.0] * len(leads) for a in legal}
    for hands in sample_deals(observation, samples):
        estimates = {i: _estimate(h, pos.low, 1) for i, h in enumerate(hands) if i != pos.me}
        weight = pos.evidence(hands, estimates)
        reserves = {s: pos.reserve(s, estimates[s], rng) for s in pos.later}
        draws = {s: rng.random() for s in pos.later}
        mask = sum(1 << s for s in pos.rivals if rng.random() < pos.contest[s])
        outcomes = {}
        for offer, values in totals.items():
            bidder, amount = (pos.me, offer) if offer else (pos.bidder, pos.bid)
            opening = not offer and pos.uncontested
            for seat in pos.later:
                reply = pos.reply(
                    seat, estimates[seat], amount, bidder, reserves[seat], draws[seat]
                )
                if reply:
                    opening = not amount
                    bidder, amount = seat, reply
            if bidder == pos.me:
                choices = leads
            else:
                est = estimates[bidder]
                # If a low opening stands, model the suit that guaranteed it.
                committed = opening and est.guaranteed == amount and bidder != pos.partner
                choices = (est.opening_lead if committed else est.lead,)
            for i, card in enumerate(choices):
                if card not in outcomes:
                    outcomes[card] = play_out(hands, pos.units, bidder, [], card, mask)
                utility = weight * evaluate(outcomes[card], bidder, amount)
                if bidder == pos.me:
                    values[i] += utility
                else:
                    for j in range(len(values)):
                        values[j] += utility
    # One opening lead must work across all the partner's possible hands.
    return max(legal, key=lambda a: (max(totals[a.amount or 0]), -(a.amount or 0)))


def _transfer_order(
    obs: BotObservation, pos: _Partnership, cards: dict[int, Card]
) -> dict[int, int]:
    """Break equal match values by feeding a secure partner and saving high trump."""
    plays = obs.current_trick.plays
    if not plays:
        return {c: 0 for c in cards}
    trump = SUIT[pos.history[0]]
    trick = pos.history[-len(plays) :]
    power = POWER[trump][SUIT[trick[0]]]
    winner = max(range(len(trick)), key=lambda i: power[trick[i]])
    high = power[trick[winner]]
    partner_ahead = (pos.me - len(plays) + winner) % 4 == pos.partner
    if not partner_ahead:
        return {c: 0 for c in cards}
    if len(plays) < 3:
        # A king, or even a joker, can be safe if every stronger trump
        # is already public or in our hand. An undealt card is still unknown.
        known = set(pos.history)
        known.update(map(encode_card, obs.own_hand))
        if any(
            power[c] > high and c not in known for c in range(54) if c >= 52 or RANK[c] >= pos.low
        ):
            return {c: 0 for c in cards}
    return {c: 100 * int(_point(c, trump)) + GAME[c] - 25 * int(power[c] > high) for c in cards}


def choose_card(
    observation: BotObservation,
    *,
    samples: int = 96,
    reads: tuple[SeatRead, ...] | None = None,
    value: _Value | None = None,
) -> Card:
    legal = get_legal_actions(observation.to_legacy_round_state())
    if len(legal) == 1:
        return next(iter(legal))
    pos = _Partnership(observation, reads)
    evaluate = value or pos.value
    cards = {encode_card(c): c for c in legal}
    if not pos.history:
        winner = pos.winning_lead(sorted(cards), pos.bid)
        if winner is not None:
            return cards[winner]
    if 52 in cards:
        cards.pop(53, None)
    if len(cards) == 1:
        return next(iter(cards.values()))
    totals = dict.fromkeys(sorted(cards), 0.0)
    preference = _transfer_order(observation, pos, cards)
    # After the first play of trick five, at most 630 allocations remain,
    # including the two undealt cards. Exact enumeration then fits a small
    # search budget. Earlier plays use the caller's sample budget.
    ending = len(observation.own_hand) == 2
    limit = 630 if ending and samples >= 96 else 0
    deals = sample_deals(observation, samples, enumerate_limit=limit)
    rng = Random(bytes(pos.history))
    if ending:
        # Integrate a common aggression draw on every legal allocation.
        # Keep seat-specific probabilities even if only one rival contests.
        quiet, bold = sorted(pos.rivals, key=pos.contest.__getitem__)
        styles = ((0, 1 - pos.contest[bold]), (pos.opponents, pos.contest[quiet]))
        difference = pos.contest[bold] - pos.contest[quiet]
        if difference:
            styles += ((1 << bold, difference),)
    for hands in deals:
        estimates = {
            i: _estimate(h + pos.played[i], pos.low, 1) for i, h in enumerate(hands) if i != pos.me
        }
        weight = pos.evidence(hands, estimates)
        if not ending:
            mask = sum(1 << s for s in pos.rivals if rng.random() < pos.contest[s])
            styles = ((mask, 1.0),)
        for mask, fraction in styles:
            for card in totals:
                points = play_out(hands, pos.units, pos.bidder, pos.history, card, mask)
                totals[card] += fraction * weight * evaluate(points, pos.bidder, pos.bid)
    return cards[max(totals, key=lambda c: (totals[c], preference[c]))]
