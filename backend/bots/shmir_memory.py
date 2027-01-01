"""Per-match reads learned only from completed public auctions and tricks.

After trick six, every card anyone held can be reconstructed from the table.
An action counts only if the player had a choice. Persist counts by seat, never
player names, opponent IDs, card identities, or a link across matches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import exp, isfinite, log

try:
    from backend.constants import HAND_SIZE
except ImportError:
    from constants import HAND_SIZE

from . import shmir_auction
from .observation import BotObservation
from .shmir_rollout import JOKER, POWER, SUIT, legal_cards
from .shmir_sampling import encode_card


# Opportunity-dependent reference rates, rounded from historical public
# three-player traces. Raising over a four is rarer than raising over a one.
_EARLY_RAISE = (0.95, 0.70, 0.55, 0.34, 0.20, 0.06)
_LATE_RAISE = (0.95, 0.90, 0.80, 0.70, 0.45, 0.22)
# Chance a search player with ordinary information makes the same response
# as a forecast evaluated retrospectively on the publicly completed deal.
_AGREEMENT = (0.0, 0.32, 0.48, 0.63, 0.75, 0.78)
_PRIOR = 0.25


@dataclass(frozen=True, slots=True)
class SeatRead:
    """Signed changes from the default model and weight of the informed forecast."""

    raise_bias: float = 0.0
    jump_bias: float = 0.0
    contest_bias: float = 0.0
    trump_bias: float = 0.0
    finish_bias: float = 0.0
    informed: float = _PRIOR

    @property
    def informed_bias(self) -> float:
        return self.informed - _PRIOR

    def adjust_bid(self, predicted: int, high: int, strength: float, quantile: float) -> int:
        """Adjust a hypothetical response, using one common draw across offers.

        Never change an opening (possibly forced) or a pass after a six.
        Aggressive seats are most likely to step in with a plausible holding.
        """
        if not high or high >= 6:
            return predicted
        bias = self.raise_bias
        if not predicted:
            support = max(0.15, min(1.0, (strength * 1.65 - high + 0.2) / 2.0))
            return high + 1 if quantile < bias * support else 0
        if quantile < -bias:
            return 0
        if self.jump_bias > 0 and quantile < self.jump_bias and predicted < 6:
            return predicted + 1
        if quantile < -self.jump_bias and predicted > high + 1:
            return predicted - 1
        return predicted

    def bid_weight(self, high: int, bid: int, strength: float) -> float:
        """Tilt the deal likelihood without ever ruling out a legal hand."""
        if not high or high >= 6:
            return 1.0
        bias = self.raise_bias + (self.jump_bias if bid > high + 1 else 0.0)
        # A habitual raiser's bid needs less strength. Passing *despite* a
        # strong hand is less surprising when the player tends to pass.
        edge = max(-1.0, min(1.0, (strength * 1.65 - 1.35 - (bid or high + 1)) / 2))
        return max(0.55, min(1.45, 1.0 - bias * edge))


@dataclass(slots=True)
class _Evidence:
    count: int = 0
    excess: float = 0.0

    def add(self, outcome: bool, baseline: float) -> None:
        self.count += 1
        self.excess += float(outcome) - baseline

    def shift(self, prior: int = 8) -> float:
        # For a constant baseline this is the change in the posterior mean
        # of a beta-binomial model with 'prior' pseudo-observations.
        return self.excess / (self.count + prior)


@dataclass(slots=True)
class _Profile:
    raises: _Evidence = field(default_factory=_Evidence)
    jumps: _Evidence = field(default_factory=_Evidence)
    late: _Evidence = field(default_factory=_Evidence)
    contests: _Evidence = field(default_factory=_Evidence)
    trump: _Evidence = field(default_factory=_Evidence)
    log_likelihood: float = 0.0

    def observe_forecast(self, high: int, agreed: bool) -> None:
        # Allow occasional deviations from the strong model. A mismatch is
        # evidence against that model, never proof of a player's identity.
        ordinary = _AGREEMENT[high]
        ratio = 0.98 / ordinary if agreed else 0.02 / (1.0 - ordinary)
        self.log_likelihood = max(-6.0, min(6.0, self.log_likelihood + log(ratio)))

    def read(self, close: bool) -> SeatRead:
        late = self.late.shift()
        bias = self.raises.shift()
        if close:
            bias = 0.5 * bias + 0.5 * late
        return SeatRead(
            raise_bias=max(-0.35, min(0.35, bias)),
            jump_bias=self.jumps.shift(12),
            contest_bias=0.7 * self.contests.shift(12),
            trump_bias=0.5 * self.trump.shift(12),
            finish_bias=late,
            informed=1.0 / (1.0 + 3.0 * exp(-self.log_likelihood)),
        )


class OpponentMemory:
    """One instance per bot, scoped to a single match with fixed seats."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._profiles: list[_Profile] = []
        self._last_round = 0

    def reads(self, observation: BotObservation) -> tuple[SeatRead, ...]:
        """Return a fixed snapshot for the whole search, independent of sampling order."""
        if (observation.round_number <= self._last_round
                or len(self._profiles) != len(observation.players)):
            return (SeatRead(),) * len(observation.players)
        close = max(observation.match_score_map.values()) >= observation.target_score - 6
        return tuple(
            SeatRead() if player.is_self else profile.read(close)
            for player, profile in zip(observation.players, self._profiles)
        )

    def record(self, observation: BotObservation) -> bool:
        """Learn once, before the controller applies this deal's score changes."""
        obs = observation
        n = len(obs.players)
        if (obs.round_number <= self._last_round or not obs.auction.is_complete
                or len(obs.trick_history) != HAND_SIZE or obs.current_trick.plays
                or any(len(t.plays) != n for t in obs.trick_history) or not obs.trump):
            return False
        seat = {p.name: i for i, p in enumerate(obs.players)}
        me = seat[obs.perspective_player_name]
        unit = {name: j for j, team in enumerate(obs.teams) for name in team}
        units = [unit[p.name] for p in obs.players]
        scores = obs.match_score_map
        seat_scores = [scores[" / ".join(obs.teams[u])] for u in units]
        late = max(seat_scores) >= obs.target_score - 6
        trump = "CDHS".index(obs.trump)
        tricks = [
            [(seat[play.player_name], encode_card(play.card)) for play in t.plays]
            for t in obs.trick_history
        ]
        hands: list[list[int]] = [[] for _ in obs.players]
        for trick in tricks:
            for who, card in trick:
                hands[who].append(card)
        if any(len(hand) != HAND_SIZE for hand in hands):
            return False
        if len(self._profiles) != n:
            self._profiles = [_Profile() for _ in obs.players]

        projections = None
        if n == 3 and len(obs.teams) == 3 and obs.deck_low == "10":
            projections = [shmir_auction.project(hands, i) for i in range(n)]
        high, bidder = 0, -1
        for index, event in enumerate(obs.auction.bid_history):
            who = seat[event.bidder_name]
            bid = event.amount or 0
            forced = high == 6 or (not high and index == n - 1)
            partner = high and units[bidder] == units[who]
            if who != me and not forced and not partner:
                profile = self._profiles[who]
                baseline = (_LATE_RAISE if late else _EARLY_RAISE)[high]
                profile.raises.add(bool(bid), baseline)
                if late and high:
                    profile.late.add(bool(bid), baseline)
                if bid and high <= 4 and index != n - 1:
                    profile.jumps.add(bid > high + 1, 0.45 if high else 0.25)
                if high and projections is not None:
                    reply = shmir_auction.choose(
                        [projections], who, seat_scores, obs.target_score,
                        high, bidder, last=index == n - 1,
                    )
                    profile.observe_forecast(high, reply == bid)
            if bid:
                high, bidder = bid, who

        # Replay each public hand in trick order. A forced trump, protecting
        # a partner, or playing the last card reveals no appetite for risk.
        for trick in tricks:
            lead = SUIT[trick[0][1]]
            power = POWER[trump][lead]
            best, winner = 0, trick[0][0]
            for offset, (who, card) in enumerate(trick):
                hand = hands[who]
                if offset and who != me and len(hand) > 1 and units[who] != units[winner]:
                    legal = legal_cards(hand, trump, lead)
                    if len(legal) > 1:
                        profile = self._profiles[who]
                        if min(map(power.__getitem__, legal)) <= best < max(map(power.__getitem__, legal)):
                            profile.contests.add(power[card] > best, 0.6)
                        if lead != trump and len({SUIT[c] in (trump, JOKER) for c in legal}) == 2:
                            profile.trump.add(SUIT[card] in (trump, JOKER), 0.45)
                hand.remove(card)
                if power[card] > best:
                    best, winner = power[card], who
        self._last_round = obs.round_number
        return True

    def snapshot(self) -> dict:
        """JSON-safe, anonymous sufficient statistics, bounded by seat count."""
        return {"round": self._last_round, "seats": [asdict(p) for p in self._profiles]}

    def restore(self, data: dict) -> None:
        """Restore an optional within-match checkpoint without retaining references."""
        number = data["round"]
        values = data["seats"]
        if type(number) is not int or number < 0 or not isinstance(values, list) or len(values) > 8:
            raise ValueError("Invalid opponent memory header")
        profiles = []
        for row in values:
            profile = _Profile(log_likelihood=float(row["log_likelihood"]))
            if not -6 <= profile.log_likelihood <= 6:
                raise ValueError("Invalid opponent forecast likelihood")
            for key in ("raises", "jumps", "late", "contests", "trump"):
                count, excess = row[key]["count"], float(row[key]["excess"])
                if (type(count) is not int or not 0 <= count <= HAND_SIZE * number
                        or not isfinite(excess) or abs(excess) > count):
                    raise ValueError("Invalid opponent evidence")
                setattr(profile, key, _Evidence(count, excess))
            profiles.append(profile)
        self._last_round, self._profiles = number, profiles
