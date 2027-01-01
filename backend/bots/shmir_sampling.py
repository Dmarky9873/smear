"""Sample remaining hands uniformly, conditional on the public rules of play."""

from __future__ import annotations

from itertools import combinations
from math import comb
from random import Random

try:
    from backend.constants import RANK_ORDER
    from backend.models import Card
except ImportError:
    from constants import RANK_ORDER
    from models import Card

from .observation import BotObservation


def encode_card(card: Card) -> int:
    """Thirteen consecutive ranks per suit (CDHS), then jokers 52 and 53."""
    if card.is_joker:
        return 52 if card.code == "J1" else 53
    return "CDHS".index(card.suit) * 13 + RANK_ORDER[card.rank] - 2


# A branch gives its weight, the card group to draw from and the remaining
# group sizes. Their sum fixes the slot index, so sizes alone are a cache key.
_Sizes = tuple[int, ...]
_Branch = tuple[int, int, _Sizes]
_DrawTable = dict[_Sizes, tuple[int, list[_Branch]]]


def _count_deals(
    sizes: _Sizes,
    allowed: list[tuple[int, ...]],
    table: _DrawTable,
    slot: int = 0,
) -> int:
    """Count legal ways to fill just the constrained slots, with distinct cards."""
    if slot == len(allowed):
        # Every completion has the same number of unrestricted permutations.
        return 1
    if sizes in table:
        return table[sizes][0]

    branches = []
    total = 0
    for group in allowed[slot]:
        n = sizes[group]
        if n:
            rest = sizes[:group] + (n - 1,) + sizes[group + 1 :]
            weight = n * _count_deals(rest, allowed, table, slot + 1)
            if weight:
                branches.append((weight, group, rest))
                total += weight
    table[sizes] = total, branches
    return total


def _small_deals(
    unseen: list[int],
    blocked: list[int],
    opponents: dict[int, int],
    hands: list[list[int]],
    limit: int,
) -> list[list[list[int]]] | None:
    """Enumerate unordered hands only when even the unconstrained tree is small."""
    remaining = len(unseen)
    bound = 1
    for size in opponents.values():
        bound *= comb(remaining, size)
        if bound > limit:
            return None
        remaining -= size

    seats = list(opponents)
    deals = []

    def assign(index: int, pool: list[int]) -> None:
        if index == len(seats):
            deals.append([hand.copy() for hand in hands])
            return
        seat = seats[index]
        eligible = (c for c in pool if not blocked[c // 13] & (1 << seat))
        for hand in combinations(eligible, opponents[seat]):
            hands[seat] = list(hand)
            assign(index + 1, [c for c in pool if c not in hand])

    assign(0, unseen)
    if not deals:
        raise ValueError("no deal is consistent with the observed voids")
    return deals


def sample_deals(
    observation: BotObservation,
    count: int,
    *,
    enumerate_limit: int = 0,
) -> list[list[list[int]]]:
    """Return mutable hands in seat order, omitting undealt cards.

    Return count independent samples unless the whole allocation space fits
    within enumerate_limit, in which case return each legal allocation once.
    Only hard constraints enter the sampling distribution. In particular,
    trumping a side suit never proves a void. A non-trump discard on a trump
    lead rules out both trump and jokers. A joker lead imposes no restrictions.
    """
    if count < 0:
        raise ValueError("sample count cannot be negative")

    seats = {p.name: i for i, p in enumerate(observation.players)}
    me = seats[observation.perspective_player_name]
    own = sorted(map(encode_card, observation.own_hand))
    low = RANK_ORDER[observation.deck_low] - 2
    known = set(own)
    # Keep common random draws across hypothetical bids, independent of player
    # names, Python hash order, global RNG state and the actual shuffled deck.
    seed = bytearray([low, me, *own, 255])
    blocked = [0] * 5  # one seat bit mask per suit, plus one for jokers
    for trick in (*observation.trick_history, observation.current_trick):
        if not trick.plays:
            continue
        lead = trick.plays[0].card.suit
        for play in trick.plays:
            seat = seats[play.player_name]
            card = encode_card(play.card)
            known.add(card)
            seed.extend((seat, card))
            suit = play.card.suit
            if lead and suit and suit != lead and suit != observation.trump:
                blocked["CDHS".index(lead)] |= 1 << seat
                if lead == observation.trump:
                    blocked[4] |= 1 << seat

    unseen = [
        card for card in range(54) if card not in known and (card >= 52 or card % 13 >= low)
    ]
    opponents = {
        i: p.hand_size for i, p in enumerate(observation.players) if i != me and p.hand_size
    }
    if len(own) != observation.players[me].hand_size or sum(
        opponents.values()
    ) + observation.hidden_card_count != len(unseen):
        raise ValueError("public card counts do not match the functional deck")

    if enumerate_limit:
        hands = [[] for _ in seats]
        hands[me] = own
        exact = _small_deals(unseen, blocked, opponents, hands, enumerate_limit)
        if exact is not None:
            return exact

    # Suits with the same exclusions are interchangeable for counting. There
    # are at most four groups since trump and jokers share all exclusions.
    groups: dict[int, list[int]] = {}
    for card in unseen:
        groups.setdefault(blocked[card // 13], []).append(card)
    sizes = tuple(map(len, groups.values()))
    slots = []
    allowed = []
    free = []
    for seat, size in opponents.items():
        choices = tuple(i for i, mask in enumerate(groups) if not mask & (1 << seat))
        if len(choices) == len(groups):
            free.append((seat, size))
        else:
            slots.extend([seat] * size)
            allowed.extend([choices] * size)
    table: _DrawTable = {}
    if slots and not _count_deals(sizes, allowed, table):
        raise ValueError("no deal is consistent with the observed voids")

    rng = Random(seed)
    deals = []
    for _ in range(count):
        hands = [[] for _ in seats]
        hands[me] = own.copy()
        if slots:
            pools = [cards.copy() for cards in groups.values()]
            state = sizes
            for seat in slots:
                total, branches = table[state]
                draw = rng.randrange(total)
                for weight, group, rest in branches:
                    if draw < weight:
                        # Each card has equally many completions in its group.
                        hands[seat].append(pools[group].pop(draw % state[group]))
                        state = rest
                        break
                    draw -= weight
            unseen = [card for pool in pools for card in pool]

        rng.shuffle(unseen)
        cursor = 0
        for seat, size in free:
            hands[seat] = unseen[cursor : cursor + size]
            cursor += size
        # The unused suffix is exactly the hidden pile.
        deals.append(hands)
    return deals
