"""Forecast how a three-player auction will respond to different offers.

Each possible bidder estimates the cards from its own point of view. The
only hands supplied to this module are hypothetical deals sampled by Shmir.
The bidder's estimate uses the search bots' greedy rollout, not the richer
card policies that Shmir uses to value winning a contract.
"""

from random import Random

from .shmir_rollout import JOKER, POWER, RANK, SUIT, play_out

_DECK = tuple(c for c in range(54) if c >= 52 or RANK[c] >= 10)
_Projection = list[list[int]]  # [hypothetical bidder][seat] -> points
Forecasts = dict[int, list[_Projection]]  # later seat -> one or more projections

# The rollout counts aces, jacks and jokers regardless of trump. Ties go
# to the preferred suit, then highest rank, then card code.
_VALUE = tuple(int(r in (11, 14, 0)) for r in RANK)
_TIE = tuple(
    tuple(
        (s == t) * 100 + (90 + c - 52 if s == JOKER else 5 * r + s)
        for c, (s, r) in enumerate(zip(SUIT, RANK))
    )
    for t in range(4)
)
_LEAD = tuple(tuple(200 * v + tie for v, tie in zip(_VALUE, row)) for row in _TIE)


def _response_keys(t: int, power: tuple[int, ...], high: int, valuable: int) -> tuple[int, ...]:
    # The primary score has stride 200, larger than every tie breaker.
    # A winning play outranks a discard unless both have value zero
    # and the trick is empty of points. Then apply the same tie breaker.
    return tuple(
        200 * (v + valuable if p > high else -v) + tie
        for v, p, tie in zip(_VALUE, power, _TIE[t])
    )


_RESPONSE = tuple(
    tuple(
        tuple(tuple(_response_keys(t, power, high, v) for v in (0, 1)) for high in range(29))
        for power in row
    )
    for t, row in enumerate(POWER)
)


def _opening(hand: list[int]) -> int:
    # In the 10-through-A deck, every hand has game strength and joker
    # bonus is constant across suits. A suit has control iff it has J or up.
    masks = [0] * 5
    for c in hand:
        masks[SUIT[c]] |= 1 << RANK[c]
    best = ()
    for suit in (2, 1, 0, 3):  # preferred tie order H, D, C, S
        mask = masks[suit]
        if mask:
            top = mask.bit_length() - 1
            strength = (top == 14) + (top >= 11) + ((mask >> 10) & 1)
            key = (strength, top, mask.bit_count(), _SUM[mask >> 10])
            if key > best:
                preferred, best = suit, key
    ranks = _LEAD[preferred]
    return max((c for c in hand if c < 52), key=ranks.__getitem__)


_SUM = tuple(sum(10 + i for i in range(5) if mask & (1 << i)) for mask in range(32))


def _greedy(legal: list[int], trump: int, lead: int, high: int, valuable: int) -> int:
    ranks = _RESPONSE[trump][lead][high][bool(valuable)] if high else _LEAD[trump]
    return max(legal, key=ranks.__getitem__)


def project(hands: list[list[int]], seat: int) -> list[int]:
    """Score the three sampled hands under the auction's greedy play model."""
    return play_out(hands, [0, 1, 2], seat, [], _opening(hands[seat]), bid_policy=_greedy)


def _projections(hands: list[list[int]]) -> _Projection:
    return [project(hands, seat) for seat in range(3)]


def forecast(
    hands: list[list[int]], later: list[int], rng: Random, *, informed: bool
) -> Forecasts:
    """Estimate later players' beliefs once and reuse them across all offers.

    The informed model sees the sampled deal. For an ordinary player we
    retain only their hypothetical six cards and reshuffle *everything*
    else, including Shmir's hand and the four undealt cards.
    """
    if not later:
        return {}
    if informed:
        shared = [_projections(hands)]
        return {seat: shared for seat in later}

    projections = {}
    for seat in later:
        worlds = []
        view = [[], [], []]
        view[seat] = hands[seat]
        pool = [card for card in _DECK if card not in hands[seat]]
        for _ in range(5):
            rng.shuffle(pool)
            view[(seat - 1) % 3], view[(seat - 2) % 3] = pool[:6], pool[6:12]
            worlds.append(_projections(view))
        projections[seat] = worlds
    return projections


def choose(
    points_by_world: list[_Projection],
    seat: int,
    scores: list[int],
    target: int,
    high: int,
    bidder: int,
    last: bool,
) -> int:
    """Return the predicted bid after the guaranteed opening rule, or zero.

    At a given winner, raising the contract beyond the minimum only risks
    a larger penalty. The adversarial last seat therefore either passes
    or takes the cheapest available contract. Middle bidders can still jump.
    """
    if high >= 6:
        return 0
    if last and not high:
        return 1
    cap = target - 1
    after = (seat + 1) % 3
    before = (seat + 2) % 3

    def self_value(points: list[int], amount: int) -> int:
        score = scores[seat]
        score += points[seat] if points[seat] >= amount else -amount
        opponent = min(cap, max(scores[after] + points[after], scores[before] + points[before]))
        return score - opponent + (target if score >= target else 0)

    def rival_value(points: list[int], who: int, amount: int) -> int:
        other = 3 - seat - who
        score = scores[who]
        score += points[who] if points[who] >= amount else -amount
        rival = max(score, min(cap, scores[other] + points[other]))
        return (
            min(cap, scores[seat] + points[seat]) - rival - (target if score >= target else 0)
        )

    if last:
        edge = sum(
            self_value(w[seat], high + 1) - rival_value(w[bidder], bidder, high)
            for w in points_by_world
        )
        return high + 1 if edge > 0 else 0

    totals = [0] * 7
    # For each offer the middle bidder expects the last seat to make
    # whichever legal reply hurts it more. Use the worst case per deal
    # before averaging, exactly as in the opponent's search.
    for w in points_by_world:
        passing = rival_value(w[after], after, high + 1)
        if high:
            passing = min(passing, rival_value(w[bidder], bidder, high))
        totals[0] += passing
        for amount in range(high + 1, 6):
            totals[amount] += min(
                self_value(w[seat], amount), rival_value(w[after], after, amount + 1)
            )
        totals[6] += self_value(w[seat], 6)
    best = 0
    for amount in range(high + 1, 7):
        if totals[amount] > totals[best]:
            best = amount
    return best
