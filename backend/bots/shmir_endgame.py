"""Three-seat endgame forecasts built from public evidence and hypothetical deals."""

from __future__ import annotations

from . import shmir_auction
from .shmir_bot import _Estimate, _Position
from .shmir_memory import SeatRead
from .shmir_rollout import play_out

_Reads = tuple[SeatRead, ...] | None


def informed_weight(
    pos: _Position,
    hands: list[list[int]],
    estimates: dict[int, _Estimate],
    reads: _Reads = None,
) -> float:
    """How consistent are the observed overcalls with this possible deal?

    During play the caller adds *publicly played* cards back to each sampled
    hand. An ordinary bidder's strength is already considered by pos.weight.
    Here we test the extra evidence from bidders who repeatedly anticipate
    where the missing cards are. Keep a floor for unexpected replies.
    """
    if not pos.three_solo or len(pos.bids) < 2 or not reads:
        return 1.0
    # Reuse the same projected round for both observed replies. If the
    # middle seat has not acted, no projection is needed at all.
    projection = None
    high, bidder = 0, -1
    weight = 1.0
    for index, (seat, amount) in enumerate(pos.bids):
        if high == 6:
            break
        if high and seat != pos.me and seat in estimates:
            p = reads[seat].informed
            # Reserve this expensive extra signal for seats whose observed
            # replies favor the tactical model over the ordinary one.
            if p > 0.5:
                if projection is None:
                    projection = [shmir_auction.project(hands, k) for k in range(3)]
                reply = shmir_auction.choose(
                    [projection], seat, pos.seat_scores, pos.target, high, bidder,
                    last=index == 2,
                )
                if reply != amount:
                    weight *= 1.0 - 0.94 * p
        if amount:
            high, bidder = amount, seat
    return weight


class Endgame:
    """Reuse one consistent set of opponent responses across competing bids.

    An informed rival can choose a different opening suit on each hypothetical
    deal. For ordinary rivals the opening stays a function of their six cards.
    Shmir's own opening is always chosen *after* averaging over all samples.
    """

    def __init__(self, pos: _Position, reads: _Reads = None):
        self.pos = pos
        self.reads = reads

    def prepare(
        self,
        hands: list[list[int]],
        estimates: dict[int, _Estimate],
        forecasts: shmir_auction.Forecasts,
        aggressive: int,
        sample_index: int = 0,
    ) -> float:
        self.hands = hands
        self.estimates = estimates
        self.forecasts = forecasts
        self.aggressive = aggressive
        self.sample_index = sample_index
        self.leads: dict[int, int] = {}
        return informed_weight(self.pos, hands, estimates, self.reads)

    def predict(self, offer: int) -> tuple[int, int, bool]:
        return self.pos.predict_three_player(
            offer, self.estimates, self.forecasts, self.reads, self.sample_index
        )

    def lead(self, bidder: int, committed: bool) -> int:
        est = self.estimates[bidder]
        if committed:
            return est.opening_lead
        if bidder in self.leads:
            return self.leads[bidder]

        if bidder in self.forecasts:
            # The tactical forecast consists of the single sampled world.
            informed = len(self.forecasts[bidder]) == 1
        else:
            # Earlier bidders have no forecast. Use their public track record.
            p = self.reads[bidder].informed if self.reads else 0.25
            informed = ((self.sample_index + 0.5) * 0.75487766625) % 1 < p

        card = est.lead
        if informed:
            # Search legal leads for the hypothetical opponent. Their goal
            # is to make the contract. Keep the ordinary lead on ties.
            unit = self.pos.units[bidder]
            best = -1
            for candidate in (card, *self.hands[bidder]):
                if candidate >= 52 or (candidate == est.lead and best >= 0):
                    continue
                points = play_out(
                    self.hands, self.pos.units, bidder, [], candidate, self.aggressive
                )[unit]
                if points > best:
                    best, card = points, candidate
                if best == 6:
                    break
        self.leads[bidder] = card
        return card
