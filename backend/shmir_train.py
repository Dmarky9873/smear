"""Train Shmir's score-based evaluator with independent, seeded matches.

The shipped checkpoint used Python 3.13 and NumPy 2.4.4. To reproduce it:

    python -m backend.shmir_train --output /tmp/shmir_candidate.json --workers 2

To iterate from the installed V3, use --policy v3 --seed 378104001 with a
fresh output path. This uses full V3 search against copies of itself, V2
and fast Greedy. Compare the candidate on fresh match seeds in a separate
checkout before promoting it. No training runs during normal game play.

Examples contain a scoreboard, the next dealer and the eventual winning unit.
Never split individual hands of a match between training and validation.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .bot_benchmark import _PairedController
from .bots.greedy_bot import GreedyPlayer
from .bots.shmir_bot import ShmirPlayer


@dataclass(frozen=True)
class Game:
    units: tuple[int, ...]
    # The training label is the winner of the entire match, never the hand.
    winner: int
    states: tuple[tuple[tuple[int, ...], int], ...]


SOLO = (0, 1, 2)
ADJACENT = (0, 0, 1, 1)
OPPOSITE = (0, 1, 0, 1)
LAYOUTS = (SOLO, ADJACENT, OPPOSITE)


def engine_game(
    seed: int,
    units: tuple[int, ...],
    opponent: str,
    samples: int,
    policy: str = "v2",
) -> Game:
    """Play a full match. The sample budget applies to frozen V2 only."""
    if units not in LAYOUTS or policy not in {"v2", "v3"}:
        raise ValueError("unknown layout or policy")
    if opponent not in {"v2", "v3", "greedy"} or samples < 1:
        raise ValueError("unknown opponent or invalid sample budget")
    n = len(units)
    names = [f"Player {i + 1}" for i in range(n)]
    teams = [
        tuple(name for name, unit in zip(names, units) if unit == index)
        for index in range(len(set(units)))
    ]
    candidate = (seed // 9) % len(teams)
    previous = random.getstate()
    try:
        # Bind V2 by class so changing the website default won't change training.
        bots = {}
        for name, unit in zip(names, units):
            strategy = policy if unit == candidate else opponent
            if strategy == "v2":
                bot = ShmirPlayer(name)
                bot.AUCTION_SAMPLES = bot.PLAY_SAMPLES = samples
                bot.ENDGAME_LIMIT = 0
            elif strategy == "v3":
                from .bots.shmir_v3 import ShmirV3Player

                bot = ShmirV3Player(name)
            else:
                bot = GreedyPlayer(name, use_rollout_auction=False)
            bots[name] = bot
        random.seed(seed)
        runner = _PairedController.create(n, names, teams, bots=bots)
        runner.decision_state = random.Random(f"choices:{seed}").getstate()
        session = runner.session
        team_keys = list(session.match_scores)
        history = []
        for _ in range(100):
            history.append((tuple(session.match_scores.values()), session.dealer_index))
            runner.run_bot_turns()
            if session.is_match_complete:
                winner = team_keys.index(session.match_winner_names[0])
                return Game(units, winner, tuple(history))
            runner.next_round()
        return Game(units, -1, tuple(history))
    finally:
        random.setstate(previous)


def engine_set(
    seed: int,
    blocks: int,
    samples: int,
    policy: str = "v2",
    workers: int = 1,
) -> list[Game]:
    """One block per three independent seeds, always emitted in seed order."""
    jobs = [
        (seed + block * 3 + layout, units, ("greedy", "v2", policy)[block % 3], samples, policy)
        for block in range(blocks)
        for layout, units in enumerate(LAYOUTS)
    ]
    if workers == 1:
        return [engine_game(*args) for args in jobs]
    from multiprocessing import get_context

    with get_context("spawn").Pool(workers) as pool:
        return pool.starmap(engine_game, jobs, chunksize=1)


def _examples(games: list[Game]):
    # A third empty column in doubles is masked before softmax.
    import numpy as np

    from .bots.shmir_neural import FEATURES, features, order_masks

    rows, winners, sizes = [], [], []
    for game in games:
        if game.winner < 0:
            continue
        for scores, dealer in game.states[1:]:
            masks = order_masks(game.units, dealer)
            row = [features(s, mask) for s, mask in zip(scores, masks)]
            if len(row) == 2:
                row.append((0.0,) * FEATURES)
            rows.append(row)
            winners.append(game.winner)
            sizes.append(len(scores))
    if not rows:
        raise ValueError("need completed matches with at least two rounds")
    return np.array(rows), np.eye(3)[winners], np.array(sizes)


def fit(games: list[Game], seed: int, epochs: int = 45) -> dict:
    """Fit one shared monotone tanh network with categorical cross entropy."""
    import numpy as np

    from .bots.shmir_neural import FEATURES, FORMAT

    x, y, sizes = _examples(games)
    rng = np.random.default_rng(seed)
    # Hidden weights, hidden bias and one scalar readout per hidden unit.
    params = rng.normal(0, 0.10, size=(8, FEATURES + 2))
    params[:, 0] = 0.60
    params[:, 1] = 0.10
    params[:, -1] = 0.27
    params[:, -2] = np.linspace(-0.6, 0.6, len(params))
    moment, variance, steps = 0, 0, 0
    for _ in range(epochs):
        batches = rng.permutation(len(x))
        for start in range(0, len(x), 512):
            ids = batches[start:start + 512]
            xx = x[ids].reshape(-1, FEATURES)
            hidden = np.tanh(xx @ params[:, :FEATURES].T + params[:, -2])
            logits = (hidden @ params[:, -1]).reshape(-1, 3)
            logits[sizes[ids] == 2, 2] = -np.inf
            weights = np.exp(logits)
            error = (weights / weights.sum(axis=1, keepdims=True) - y[ids]).ravel() / len(ids)
            back = error[:, None] * params[:, -1] * (1.0 - hidden**2)
            grad = np.column_stack((back.T @ xx, back.sum(axis=0), hidden.T @ error))
            grad += 0.001 * params
            steps += 1
            moment = 0.9 * moment + 0.1 * grad
            variance = 0.999 * variance + 0.001 * grad**2
            params -= 0.01 * (moment / (1.0 - 0.9**steps)) / (
                np.sqrt(variance / (1.0 - 0.999**steps)) + 1e-8
            )
            # Monotonicity is preserved for every player and layout.
            cols = [0, 1, FEATURES + 1]
            params[:, cols] = np.maximum(0.0, params[:, cols])
    return {"format": FORMAT, "network": params.round(10).tolist()}


def evaluate(games: list[Game], model: dict) -> dict:
    """Held-out eventual-winner log loss and multiclass Brier score.

    V2's 2x self preference is action utility, not a win distribution. Use
    its normalized score heuristic without this preference as the baseline.
    """
    import math

    from .bots.shmir_neural import logit, order_masks, parse_weights

    network = parse_weights(model)
    results = {}
    for layout, name in zip(LAYOUTS, ("solo", "adjacent", "opposite")):
        losses = {"network": [], "heuristic": []}
        selected = [g for g in games if g.units == layout and g.winner >= 0]
        for game in selected:
            for scores, dealer in game.states[1:]:
                masks = order_masks(layout, dealer)
                scale = 8.0 if layout == SOLO else 4.5 + 0.13 * min(21, 21 - max(scores))
                for key, logits in (
                    ("network", [logit(s, m, network) for s, m in zip(scores, masks)]),
                    ("heuristic", [s / scale for s in scores]),
                ):
                    weights = [math.exp(value) for value in logits]
                    probs = [w / sum(weights) for w in weights]
                    loss = -math.log(probs[game.winner])
                    brier = sum((p - (i == game.winner))**2 for i, p in enumerate(probs))
                    losses[key].append((loss, brier))
        if selected:
            row = {"matches": len(selected), "states": len(losses["network"])}
            for key, records in losses.items():
                row[key] = {
                    metric: sum(values) / len(values)
                    for metric, values in zip(("log_loss", "brier"), zip(*records))
                }
            results[name] = row
    return results


def train(games: list[Game], blocks: int, seed: int, samples: int, policy: str, epochs: int):
    split = len(LAYOUTS) * blocks
    training, held_out = games[:split], games[split:]
    if not training or not held_out:
        raise ValueError("both training and validation need matches")
    model = fit(training, seed, epochs)
    model["training"] = {
        "seed": seed,
        "policy": policy,
        "v2_samples": samples,
        "epochs": epochs,
        "matches": len(training),
        "draws_excluded": sum(g.winner < 0 for g in training),
        "states": sum(len(g.states) - 1 for g in training if g.winner >= 0),
    }
    metrics = evaluate(held_out, model)
    states = sum(row["states"] for row in metrics.values())
    if not states:
        raise ValueError("validation needs at least one completed match")
    pooled = {
        method: {
            key: sum(row["states"] * row[method][key] for row in metrics.values()) / states
            for key in ("log_loss", "brier")
        }
        for method in ("network", "heuristic")
    }
    report = {
        "training": model["training"],
        "validation_seed": seed + split,
        "validation_matches": len(held_out),
        "validation_draws_excluded": sum(g.winner < 0 for g in held_out),
        "validation_states": states,
        "metrics": metrics,
        "per_state": pooled,
    }
    return model, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=377104001)
    parser.add_argument("--blocks", type=int, default=432)
    parser.add_argument("--validation-blocks", type=int, default=108)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=3, help="V2 rollouts per decision")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--policy", choices=("v2", "v3"), default="v2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.blocks, args.validation_blocks, args.workers, args.samples, args.epochs) < 1:
        parser.error("blocks, workers, samples and epochs must be positive")
    if args.output.exists():
        parser.error("choose a fresh checkpoint path")
    games = engine_set(
        args.seed, args.blocks + args.validation_blocks, args.samples, args.policy, args.workers,
    )
    model, report = train(
        games, args.blocks, args.seed, args.samples, args.policy, args.epochs,
    )
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(model, output, indent=2)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
