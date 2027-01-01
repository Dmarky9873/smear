"""Evaluate completed deals, including the risk of waiting for another auction."""
from __future__ import annotations

from functools import lru_cache

from .shmir_bot import _Position
from .shmir_neural import continuation

# Rounded frequencies from completed *development* hands starting with a
# leader at 15+. Jointly model the value of a made/missed contract and who
# gets the next chance. The second bidder and dealer take most late auctions.
# Approximate the two defenders' points symmetrically. Each entry is
# (bidder score delta, points for one defender, points for the other, weight).
_LATE = (
    (-6, 1, 2, 11), (-5, 1, 1, 20), (-4, 1, 2, 12), (-3, 2, 2, 4),
    (3, 1, 2, 7), (4, 1, 1, 14), (5, 1, 0, 22), (6, 0, 0, 10),
)
# Coordinates in auction order, independent of how the engine orders teams.
def _scenarios():
    for winner, pct in enumerate((14, 46, 40)):
        for change, first, second, frequency in _LATE:
            for a, b in {(first, second), (second, first)}:
                delta = [0, 0, 0]
                delta[winner] = change
                delta[(winner + 1) % 3] = a
                delta[(winner + 2) % 3] = b
                yield winner, tuple(delta), pct * frequency / (10000 if a == b else 20000)


_FUTURES = tuple(_scenarios())


@lru_cache(maxsize=32768)
def _future(scores: tuple[int, int, int], us: int, depth: int) -> float:
    """Two further auctions, rotating the deal each time. Use the net at leaves."""
    if depth == 0:
        return continuation(scores, (0, 1, 2), us, 2)
    result = 0.0
    for bidder, delta, probability in _FUTURES:
        if scores[bidder] + delta[bidder] >= 21:
            result += probability * (bidder == us)
        else:
            # Even a defender taking every point cannot win without a bid.
            rotated = (min(20, scores[1] + delta[1]), min(20, scores[2] + delta[2]),
                       min(20, scores[0] + delta[0]))
            result += probability * _future(rotated, (us - 1) % 3, depth - 1)
    return result


class MatchEquity:
    """Blend learned continuation odds with the established score heuristic.

    Never discount a certain win or soften an immediate loss. Cache by point
    split within a search, since hundreds of deals produce the same outcome.
    """
    def __init__(self, pos: _Position, dealer: int, blend: float):
        self.pos = pos
        self.units = tuple(pos.units)
        self.dealer = (dealer + 1) % pos.n
        self.order = tuple(self.units[(self.dealer + 1 + i) % pos.n] for i in range(pos.n))
        self.us = self.order.index(pos.us)
        self.blend = blend if pos.target == 21 and (
            pos.three_solo or (pos.n == 4 and len(pos.scores) == 2 and pos.units.count(0) == 2)
        ) else 0.0
        self.cache = {}

    def __call__(self, points: list[int], bidder: int, bid: int) -> float:
        pos = self.pos
        if not self.blend:
            return pos.value(points, bidder, bid)
        unit = self.units[bidder]
        made = points[unit] >= bid
        if made and pos.scores[unit] + points[unit] >= pos.target:
            return float(pos.us == unit)
        key = (tuple(points), unit, bid if not made else 0)
        if key not in self.cache:
            scores = tuple(
                score - bid if i == unit and not made else min(20, score + points[i])
                for i, score in enumerate(pos.scores)
            )
            learned = continuation(scores, self.units, pos.us, self.dealer)
            if pos.three_solo and max(scores) >= 15:
                ordered = tuple(scores[i] for i in self.order)
                learned = 0.5 * learned + 0.5 * _future(ordered, self.us, 2)
            self.cache[key] = self.blend * learned + (1.0 - self.blend) * pos.value(points, bidder, bid)
        return self.cache[key]
