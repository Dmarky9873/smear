"""Small full-round simulator for Shmir's sampled deals.

Cards use shmir_sampling's dense indices. A hand has at most six cards, so
scanning it directly is cheaper than cloning an engine state per legal move.
Each policy sees only its hand and the table. Scoring sees all *played* cards.
"""

from __future__ import annotations

from collections.abc import Callable

try:
    from backend.constants import GAME_VALUES, HAND_SIZE, RANKS
except ImportError:
    from constants import GAME_VALUES, HAND_SIZE, RANKS

from .search_eval import calculate_functional_deck_low

_DECK_LOW = {n: RANKS.index(calculate_functional_deck_low(n)) + 2 for n in range(3, 9)}
SUIT = tuple(c // 13 for c in range(54))
RANK = tuple(c % 13 + 2 for c in range(52)) + (0, 0)
GAME = tuple(GAME_VALUES[r] for r in RANKS) * 4 + (0, 0)
JOKER = 4
# A strictly greater strength takes the lead. Equal jokers leave the first
# joker in front. Zero denotes an ordinary off-suit discard.
POWER = tuple(
    tuple(
        tuple(
            15 if suit == JOKER else 14 + rank if suit == trump else rank if suit == lead else 0
            for suit, rank in zip(SUIT, RANK)
        )
        for lead in range(5)
    )
    for trump in range(4)
)


def legal_cards(hand: list[int], trump: int, lead: int) -> list[int]:
    if lead == JOKER:
        return hand
    power = POWER[trump][lead]
    if lead == trump:
        return [c for c in hand if power[c]] or hand
    if any(SUIT[c] == lead for c in hand):
        return [c for c in hand if power[c]]
    return hand


# A common search policy resolves ties by taking the trick, playing trump,
# then spending game value. A ten can beat an ace in this ordering when
# either would win the trick. The more conservative policy below instead
# tries to save trump. The two forecasts share legality and scoring.
_PRIORITY = tuple(
    tuple(
        (
            SUIT[c] in (trump, JOKER),
            5 if c >= 52 else GAME[c],
            15 if c >= 52 else RANK[c],
            SUIT[c],
        )
        for c in range(54)
    )
    for trump in range(4)
)


def _contest(legal: list[int], trump: int, lead: int, high: int) -> int:
    rank = _PRIORITY[trump]
    if not high:
        return max(legal, key=rank.__getitem__)
    power = POWER[trump][lead]
    return max(legal, key=lambda c: (power[c] > high, rank[c]))


def _lead(hand: list[int], trump: int, outstanding: int) -> int:
    # Draw trump with a known winner. Otherwise try to force opponents to
    # spend trump on a side ace, leaving vulnerable point cards protected.
    best = -100
    top = outstanding.bit_length() - 1
    for c in hand:
        rank = RANK[c]
        if SUIT[c] == trump:
            value = 40 if rank == top else (-25 if rank == 11 else rank - 10)
        elif SUIT[c] == JOKER:
            value = -20 if outstanding else 35
        else:
            value = 25 if rank == 14 else rank - GAME[c]
        if value > best:
            best, card = value, c
    return card


def _respond(
    hand: list[int],
    trump: int,
    lead: int,
    high: int,
    friendly: bool,
    last: bool,
    outstanding: int,
    prizes: int,
    game: int,
    aggressive: bool,
) -> int:
    legal = legal_cards(hand, trump, lead)
    if len(legal) == 1:
        return legal[0]
    power = POWER[trump][lead]
    top = outstanding.bit_length() - 1
    protected = last or (high >= 15 and high > 14 + top)
    best = -1000
    for c in legal:
        strength = power[c]
        is_trump = SUIT[c] == trump
        point = SUIT[c] == JOKER or (is_trump and RANK[c] == 11)
        takes = strength > high
        # Spend the cheapest winner when closing a trick. In front of live
        # opponents, cover points with high trump and avoid exposing a joker.
        safe = last or (strength >= 15 and strength >= 14 + top)
        cost = (12 + RANK[c]) if is_trump else RANK[c] * 0.35
        if lead != trump and not aggressive:
            # Overtrumping an empty trick can cost the jack or a joker
            # later. Prefer to save the stopper for an actual point.
            if is_trump:
                cost += 14
            elif SUIT[c] == JOKER:
                cost += 10
        if aggressive and not friendly:
            # Some opponents contest even empty tricks and take points early.
            value = (40 + strength + 20 * point) if takes else -25 * point - cost
        elif friendly and protected:
            value = 55 * point + 3 * GAME[c] - cost
        elif takes:
            value = 10 + 39 * prizes + 1.4 * game + GAME[c] - cost
            if safe:
                value += 38 * point + 7
            else:
                value += strength * 0.60 - 25 * point
            if friendly:
                value -= 13
        else:
            value = -45 * point - GAME[c] - cost
            if friendly:
                value += 23 * point + 1.5 * GAME[c]
        if value > best:
            best, card = value, c
    return card


def play_out(
    hands: list[list[int]],
    units: list[int],
    bidder: int,
    history: list[int],
    action: int,
    aggressive: int = 0,
    *,
    bid_policy: Callable[[list[int], int, int, int, int], int] | None = None,
) -> list[int]:
    """Replay public cards, force one action, then play to the sixth trick.

    `hands` contains only remaining cards, including the proposed action.
    The bit mask selects a second response policy for uncertain opponents.
    bid_policy models how a bidder estimates the hand during the auction.
    It receives legal options and public trick information only.
    """
    hands = [h.copy() for h in hands]
    n = len(hands)
    points = [0] * (max(units) + 1)
    totals = points.copy()
    trump = SUIT[history[0] if history else action]
    # Track highest unplayed trump from public plays only. The missing high
    # card could still be undealt, so this is deliberately conservative.
    outstanding = (1 << 15) - (1 << _DECK_LOW[n])
    high, low = 0, 15
    leader = bidder
    index = 0
    for _ in range(HAND_SIZE):
        best = prizes = game = valuable = 0
        lead = JOKER  # unrestricted until the first play sets the lead suit
        winner = leader
        for offset in range(n):
            seat = (leader + offset) % n
            if index < len(history):
                card = history[index]
            else:
                hand = hands[seat]
                if index == len(history):
                    card = action
                elif len(hand) == 1:
                    card = hand[0]
                elif bid_policy is not None or (
                    n == 3 and len(points) == 3 and aggressive & (1 << seat)
                ):
                    legal = legal_cards(hand, trump, lead) if offset else hand
                    if bid_policy is not None:
                        card = bid_policy(legal, trump, lead, best, valuable)
                    else:
                        card = _contest(legal, trump, lead, best)
                elif offset == 0:
                    card = _lead(hand, trump, outstanding)
                else:
                    card = _respond(
                        hand,
                        trump,
                        lead,
                        best,
                        units[winner] == units[seat],
                        offset == n - 1,
                        outstanding,
                        prizes,
                        game,
                        bool(aggressive & (1 << seat)),
                    )
                hand.remove(card)
            index += 1
            suit = SUIT[card]
            if offset == 0:
                lead = suit
                power = POWER[trump][lead]
            strength = power[card]
            if strength > best:
                best, winner = strength, seat
            game += GAME[card]
            if bid_policy is not None and RANK[card] in (0, 11, 14):
                valuable += 1
            if suit == JOKER:
                prizes += 1
            elif suit == trump:
                rank = RANK[card]
                outstanding &= ~(1 << rank)
                prizes += rank == 11
                if rank < low:
                    low, low_owner = rank, units[seat]
                if rank > high:
                    high, high_owner = rank, units[seat]
        points[units[winner]] += prizes
        totals[units[winner]] += game
        leader = winner

    # The highest trump cannot lose a trick. Low stays with its original
    # owner even if another team captured that trick (and its game value).
    points[low_owner] += 1
    points[high_owner] += 1
    most = max(totals)
    if most and totals.count(most) == 1:
        points[totals.index(most)] += 1
    return points
