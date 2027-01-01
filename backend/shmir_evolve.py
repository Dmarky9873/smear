"""Local, fixed-topology evolution of Shmir's neural match evaluator.

Example: python -m backend.shmir_evolve --out /tmp/new-evolution --workers 2
Use --random-start to evolve from scratch, with no trained models in play.
Output includes a reloadable checkpoint per generation and all game outcomes.
The installed weights and the bot registry are never edited.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from functools import partial
from math import exp, isfinite
from multiprocessing import get_context
from pathlib import Path
import random
from statistics import mean

from .bot_benchmark import _PairedController
from .bots.shmir_bot import ShmirPlayer
from .bots.shmir_neural import (
    FEATURES, FORMAT, MODEL_PATH, Weights, logit, order_masks, parse_weights,
)
from .bots.shmir_v3 import ShmirV3Player
from .shmir_train import LAYOUTS


# Training protocol 3. Keep the small mirrored pair for local refinements.
EXPLORATION_SIGMA = 0.25
MAX_TEAM_LOSS = 2


def initial(rng: random.Random, path: Path | None) -> Weights:
    if path is not None:
        return parse_weights(json.loads(path.read_text(encoding="utf-8")))
    return tuple(tuple(
        round(rng.uniform(0, 0.65) if i in (0, 1, FEATURES + 1)
              else rng.uniform(-0.35, 0.35), 10)
        for i in range(FEATURES + 2)
    ) for _ in range(8))


def population(parent: Weights, pairs: int, sigma: float, rng: random.Random, *, focus=False):
    """Elitism and mirrored noise. Preserve positive score slopes and readout."""
    yield parent
    for pair in range(pairs):
        scale = EXPLORATION_SIGMA if focus and pair == 1 else sigma
        noise = [[rng.gauss(0, scale) for _ in row] for row in parent]
        for sign in (-1, 1):
            yield tuple(tuple(
                round(max(0 if i in (0, 1, FEATURES + 1) else -4,
                          min(4, w + sign * d)), 10)
                for i, (w, d) in enumerate(zip(row, shift))
            ) for row, shift in zip(parent, noise))


class _Critic:
    """Per-player evaluator, so competitors never use one another's weights.

    Screening uses the neural evaluator directly for unfinished matches.
    The full Shmir policy blends this estimate with its multi-deal forecast.
    """
    def __init__(self, weights):
        self.weights = weights
        self.cache = {}

    def score(self, score, order):
        key = (score, order)
        if key not in self.cache:
            self.cache[key] = exp(logit(score, order, self.weights))
        return self.cache[key]


class _Contestant(ShmirV3Player):
    floor_guard = False
    focus = False

    def __init__(self, name, weights, budget, scratch):
        super().__init__(name)
        self.critic = _Critic(weights)
        self.AUCTION_SAMPLES = self.PLAY_SAMPLES = budget
        self.ENDGAME_LIMIT = 0
        if scratch:
            self.BID_BLEND = 0.0

    def _equity(self, pos, obs):
        # When even +6 cannot clear the network's -20 feature floor,
        # bidding another six appears costless. Only then use the original
        # smooth score gradient and exact terminal win condition in doubles.
        if self.floor_guard and len(pos.scores) == 2 and pos.scores[pos.us] + 6 <= -20:
            return pos.value
        order = order_masks(tuple(pos.units), (obs.auction.dealer_index + 1) % pos.n)
        scores = [{d: self.critic.score(min(pos.target - 1, score + d), mask)
                   for d in range(-6, 7)} for score, mask in zip(pos.scores, order)]

        def value(points, bidder, bid):
            unit = pos.units[bidder]
            made = points[unit] >= bid
            if made and pos.scores[unit] + points[unit] >= pos.target:
                return float(unit == pos.us)
            weights = [lookup[p] for lookup, p in zip(scores, points)]
            if not made:
                weights[unit] = scores[unit][-bid]
            return weights[pos.us] / sum(weights)
        if self.focus and pos.three_solo:
            # Match the full policy's neural weight. The screen omits its
            # expensive two-auction lookahead and exhaustive endgame search.
            blend = self.EQUITY_BLEND

            def mixed(points, bidder, bid):
                return blend * value(points, bidder, bid) + (1 - blend) * pos.value(points, bidder, bid)
            return mixed
        return value


@dataclass(frozen=True)
class Game:
    seed: int
    layout: int
    seat: int
    rival: str
    genome: int


def schedule(first_seed, blocks, rivals, genomes, *, focus=False):
    for block in range(blocks):
        for layout, units in enumerate(LAYOUTS):
            rival = "v2" if focus and layout == 0 else rivals[(block + layout) % len(rivals)]
            for seat in range(len(set(units))):
                for genome in range(genomes):
                    yield Game(first_seed + 3 * block + layout, layout, seat, rival, genome)


def _play(job, *, floor_guard=False, focus=False):
    game, weights, rival_weights, budget, scratch = job
    if focus and game.layout == 0:
        budget *= 2
    units = LAYOUTS[game.layout]
    n = len(units)
    names = [f"Seat {i}" for i in range(n)]
    teams = [tuple(name for name, u in zip(names, units) if u == unit)
             for unit in range(len(set(units)))]
    bots = {}
    for name, unit in zip(names, units):
        if unit == game.seat:
            bot = _Contestant(name, weights, budget, scratch)
        elif game.rival == "v2":
            bot = ShmirPlayer(name)
            bot.AUCTION_SAMPLES = bot.PLAY_SAMPLES = budget
            bot.ENDGAME_LIMIT = 0
        else:
            bot = _Contestant(name, rival_weights, budget, scratch)
        if isinstance(bot, _Contestant):
            bot.floor_guard = floor_guard
            bot.focus = focus
        bots[name] = bot
    saved = random.getstate()
    try:
        random.seed(game.seed)
        runner = _PairedController.create(n, names, teams, bots=bots)
        runner.decision_state = random.Random(f"choices:{game.seed}").getstate()
        runner.round_trace = []
        result = runner.run_match(100)
    finally:
        random.setstate(saved)
    # Only completed public scores enter the replay. No card data or identities.
    order = runner.session.score_unit_names
    winner = None if result.is_draw else order.index(result.winner_names[0])
    return dict(asdict(game), win=int(winner == game.seat), draw=int(result.is_draw),
                rounds=result.rounds_played, winner=winner,
                scores=[result.final_scores[name] for name in order],
                hands=[[hand["scores"][name] for name in order] for hand in runner.round_trace])


def _summary(rows, index):
    records = [r for r in rows if r["genome"] == index]
    by_layout = [
        mean(r["win"] for r in records if r["layout"] == layout)
        for layout in range(len(LAYOUTS))
    ]
    return dict(matches=len(records), wins=sum(r["win"] for r in records),
                draws=sum(r["draw"] for r in records), by_layout=by_layout,
                fitness=mean(by_layout))


def select(scores, *, focus=False):
    """In the solo screen, require a positive matched gain and protect doubles."""
    if not focus:
        return max(range(len(scores)), key=lambda i: scores[i]["fitness"])

    def counts(i):
        solo = round(scores[i]["by_layout"][0] * 18)
        return solo, scores[i]["wins"] - solo

    solo, team = counts(0)
    candidates = [i for i in range(1, len(scores))
                  if counts(i)[0] > solo and counts(i)[1] >= team - MAX_TEAM_LOSS]
    return max(candidates, key=counts, default=0)


def evaluate(mapper, output, tag, population, rivals, seed, blocks, samples, scratch, *,
             floor_guard=False, focus=False):
    games = list(schedule(seed, blocks, tuple(rivals), len(population), focus=focus))
    jobs = [(g, population[g.genome], rivals[g.rival], samples, scratch) for g in games]
    records = list(mapper(partial(_play, floor_guard=floor_guard, focus=focus), jobs))
    with (output / f"{tag}.jsonl").open("x") as f:
        for record in records:
            print(json.dumps(record), file=f)
    return [_summary(records, i) for i in range(len(population))]


def _save(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def run(args):
    """Select solely on training deals. The final evaluation is never used for selection."""
    out = args.out
    rng = random.Random(args.seed)
    base = initial(rng, None if args.random_start else args.start)
    scratch = args.random_start or args.no_bidnet
    if not scratch:
        old = json.loads(args.start.read_text(encoding="utf-8"))
        scratch = old.get("bidnet") is False or old.get("evolution", {}).get("random_start", False)
    out.mkdir(parents=True, exist_ok=False)
    champion = base
    _save(out / "start.json", dict(format=FORMAT, network=base, bidnet=not scratch))
    config = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    _save(out / "settings.json", config)
    results = []
    with (get_context("spawn").Pool(args.workers) if args.workers > 1 else nullcontext()) as pool:
        mapper = pool.imap if pool else map
        for gen in range(args.generations):
            tag = f"generation-{gen + 1:02d}"
            sigma = args.sigma * (0.85 ** gen)
            genomes = list(population(champion, args.pairs, sigma, rng))
            rivals = {"founder": base, "incumbent": champion, "v2": None}
            scores = evaluate(mapper, out, tag, genomes, rivals,
                              args.seed + 3 * gen * args.blocks, args.blocks,
                              args.samples, scratch)
            # Stable ties retain the incumbent. No win credit for a draw.
            winner = max(range(len(scores)), key=lambda i: scores[i]["fitness"])
            champion = genomes[winner]
            data = dict(generation=gen + 1, sigma=sigma, selected=winner, scores=scores)
            results.append(data)
            _save(out / f"{tag}.json", dict(format=FORMAT, network=champion, bidnet=not scratch, evolution=data))
            print(tag, "selected", winner, "wins", [s["wins"] for s in scores], flush=True)
        _save(out / "candidate.json", dict(format=FORMAT, network=champion, bidnet=not scratch, evolution=config))
        test_seed = args.evaluation_seed
        held = evaluate(mapper, out, "evaluation", [base, champion],
                        {"founder": base, "v2": None}, test_seed,
                        args.evaluation_blocks, args.eval_samples, scratch)
    report = dict(settings=config, generations=results, evaluation_seed=test_seed,
                  evaluation={"founder": held[0], "candidate": held[1]})
    _save(out / "results.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--start", type=Path, default=MODEL_PATH)
    source.add_argument("--random-start", action="store_true")
    parser.add_argument("--no-bidnet", action="store_true",
                        help="disable pretrained bid inference, also automatic for random starts")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--evaluation-blocks", type=int, default=12)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=46010000)
    parser.add_argument("--evaluation-seed", type=int, default=47110000,
                        help="first independent test seed, reserved across selection runs")
    args = parser.parse_args(argv)
    if not isfinite(args.sigma) or args.sigma <= 0 or min(
        args.workers, args.generations, args.pairs, args.blocks,
        args.evaluation_blocks, args.samples, args.eval_samples
    ) <= 0:
        parser.error("budgets, counts and mutation scale must all be positive and finite")
    training_end = args.seed + 3 * args.generations * args.blocks
    evaluation_end = args.evaluation_seed + 3 * args.evaluation_blocks
    if min(args.seed, args.evaluation_seed) < 0 or (
        args.seed < evaluation_end and args.evaluation_seed < training_end
    ):
        parser.error("use non-negative, disjoint selection and evaluation deal seeds")
    if args.out.exists():
        parser.error("choose a fresh output directory")
    print(json.dumps(run(args)["evaluation"], indent=2))


if __name__ == "__main__":
    main()
