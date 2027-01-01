"""Small auction models fitted to completed three-player matches.

At a live table the hand features come only from the acting player's cards
or a simulated hand. The model never receives a game session or bot identity.
"""

from __future__ import annotations

from functools import lru_cache
import json
from math import exp, tanh
from pathlib import Path
from typing import TYPE_CHECKING

from .shmir_rollout import RANK, SUIT

if TYPE_CHECKING:
    from .shmir_bot import _Estimate, _Position

try:
    from math import sumprod
except ImportError:  # Python 3.10 and 3.11
    def sumprod(a, b):
        return sum(x * y for x, y in zip(a, b))


MODEL_FILE = Path(__file__).with_name("models") / "shmir_bids.json"
SCHEMA = "smear.shmir-bids.v1"


def _hand(est: _Estimate) -> tuple[float, ...]:
    suited = est.suits[SUIT[est.lead]]
    best = est.lead - RANK[est.lead] + 2
    return (
        est.strength - 3.0,
        float(est.guaranteed == 0),
        float(est.guaranteed == 2),
        len(est.suits[4]),
        len(suited) - 2,
        float(best + 12 in suited),  # ace
        float(best + 11 in suited),  # king
        float(best + 9 in suited),   # jack
        float(best + 8 in suited),   # deck low
        sum(s * 13 + 12 in est.suits[s] for s in range(4)),
        sum(s * 13 + 8 in est.suits[s] for s in range(4)),
        sum(bool(cards) for cards in est.suits[:4]) - 3,
    )


def _race(scores, seat: int) -> tuple[float, ...]:
    own = scores[seat]
    other = max(scores[(seat + 1) % 3], scores[(seat + 2) % 3])
    return (
        min(6, 21 - own) / 6,
        min(6, 21 - other) / 6,
        max(-1.0, min(1.0, (own - other) / 12)),
    )


def _auction(scores, seat, index, high, bidder) -> tuple[float, ...]:
    return (
        *_race(scores, seat),
        float(index == 0),
        float(index == 2),
        float(high == 0),
        float(high == 1),
        float(high == 2),
        float(high == 3),
        float(high == 4),
        float(high == 5),
        float(high > 0 and scores[bidder] >= 15),
    )


def _contract(scores, seat, amount) -> tuple[float, ...]:
    return (*_race(scores, seat), amount - 4.0)


def _legal(index, high):
    bids = tuple(range(high + 1, 7))
    return bids if not high and index == 2 else (0, *bids)


@lru_cache(maxsize=1)
def _networks():
    payload = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported Shmir bidding model")
    return payload["networks"]


def _logits(network, x):
    w1, b1, w2, b2 = network
    h = [tanh(sumprod(row, x) + b) for row, b in zip(w1, b1)]
    return [sumprod(row, h) + b for row, b in zip(w2, b2)]


def _probability(network, features, legal, bid):
    logits = _logits(network, features)
    # Compute just the observed action's probability, masking illegal bids.
    return 1.0 / sum(exp(logits[j] - logits[bid]) for j in legal)


class BidEvidence:
    """Build once per decision, then score each imagined deal.

    A bid that is common even without seeing the hand gives little evidence.
    Divide by its probability given the public context, then limit the effect
    of unusual players and small samples. A forced pass carries no evidence.
    """

    def __init__(self, pos: _Position):
        self._events = []
        if not (pos.three_solo and pos.target == 21):
            return
        high, bidder = 0, -1
        for index, (seat, bid) in enumerate(pos.bids):
            if seat != pos.me and high < 6:
                legal = _legal(index, high)
                x = _auction(pos.seat_scores, seat, index, high, bidder)
                base = _probability(_networks()["public"], x, legal, bid)
                self._events.append((seat, bid, x, legal, base))
            if bid:
                high, bidder = bid, seat

    def weight(self, estimates: dict[int, _Estimate]) -> float:
        if not self._events:
            return 1.0
        network = _networks()["bid"]
        ratio = 1.0
        for seat, bid, x, legal, base in self._events:
            p = _probability(network, x + _hand(estimates[seat]), legal, bid)
            ratio *= (p + 0.015) / (base + 0.015)
        return min(3.0, max(0.25, ratio))


def contract_probability(
    pos: _Position, seat: int, estimate: _Estimate, amount: int
) -> float | None:
    """Estimated chance of making an observed winning bid.

    The training label exists only for the actual winner. This is an empirical
    prior for comparable contracts, not a causal estimate for every legal bid.
    """
    if not (pos.three_solo and pos.target == 21 and 1 <= amount <= 6):
        return None
    x = _contract(pos.seat_scores, seat, amount) + _hand(estimate)
    logit, = _logits(_networks()["contract"], x)
    return 1.0 / (1.0 + exp(-logit))
