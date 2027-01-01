"""Match equity after a hypothetical deal. Inference uses only public inputs.

The same small neural network scores each scoring unit. Its inputs describe
the scoreboard and upcoming auction order. The score weights and readout are
nonnegative, so a scoring unit can never be penalized for gaining points.
"""

from __future__ import annotations

from functools import lru_cache
import json
from math import exp, isfinite, tanh
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("models") / "shmir_v3.json"
FORMAT = "shmir-equity-1"
FEATURES = 7


def order_masks(units: tuple[int, ...], dealer: int) -> tuple[int, ...]:
    """A bit for each seat of this unit, from first bidder to dealer."""
    count = len(set(units))
    if (len(units), count) not in ((3, 3), (4, 2)) or any(
        units.count(i) != len(units) // count for i in range(count)
    ):
        raise ValueError("expected three solo players or two pairs")
    if not 0 <= dealer < len(units):
        raise ValueError("invalid dealer")
    masks = [0] * count
    for offset in range(len(units)):
        masks[units[(dealer + 1 + offset) % len(units)]] |= 1 << offset
    return tuple(masks)


def features(score: int, order: int) -> tuple[float, ...]:
    """Only scores before a live deal, never hidden cards or bot identities."""
    return (
        (max(-20, score) - 10) / 10,
        max(0, score - 14) / 6,
        float(order.bit_count() == 2),
        *(float(bool(order & (1 << seat))) for seat in range(4)),
    )


# One row per hidden unit, including the hidden bias and readout weight.
Weights = tuple[tuple[float, ...], ...]


def parse_weights(model: dict) -> Weights:
    if model.get("format") != FORMAT:
        raise ValueError("unsupported Shmir equity format")
    rows = tuple(tuple(map(float, row)) for row in model["network"])
    if not rows or any(
        len(row) != FEATURES + 2 or not all(map(isfinite, row))
        or min(row[0], row[1], row[-1]) < 0
        for row in rows
    ):
        raise ValueError("invalid Shmir equity weights")
    return rows


@lru_cache(maxsize=1)
def _weights() -> Weights:
    return parse_weights(json.loads(MODEL_PATH.read_text(encoding="utf-8")))


def logit(score: int, order: int, weights: Weights) -> float:
    x = features(score, order)
    return sum(row[-1] * tanh(row[-2] + sum(w * v for w, v in zip(row, x)))
               for row in weights)


@lru_cache(maxsize=512)
def _unit_weight(score: int, mask: int) -> float:
    return exp(logit(score, mask, _weights()))


@lru_cache(maxsize=64)
def _order(units: tuple[int, ...], dealer: int) -> tuple[int, ...]:
    return order_masks(units, dealer)


@lru_cache(maxsize=32768)
def continuation(
    scores: tuple[int, ...], units: tuple[int, ...], us: int, dealer: int
) -> float:
    """Estimate the probability of winning a race to 21 from the next deal.

    Pass scores *after* penalties and the non-bidder cap. The dealer is the
    seat dealing the NEXT hand. Teams use compact 0-based scoring indices.
    Already won games always receive an exact terminal value.
    """
    masks = _order(units, dealer)
    if len(scores) != len(masks) or not 0 <= us < len(masks):
        raise ValueError("inconsistent scoreboard")
    if max(scores) >= 21:
        return float(scores[us] >= 21)
    weights = [_unit_weight(score, mask) for score, mask in zip(scores, masks)]
    return weights[us] / sum(weights)
