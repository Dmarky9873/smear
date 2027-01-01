"""Archive training games and exact competing networks for the tournament viewer.

The tracker records each new generation before replacing its parent checkpoint.
For a one-time replay of missing historical generations, use
python -m backend.shmir_heats --data results --workers 4 on a full data checkout.
No V2 test-panel outcomes participate in reconstructing or selecting a winner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from . import shmir_evolve as evolve, shmir_track as track
from .bots import shmir_neural as neural
from .simulator import TARGET_SCORE

_INITIAL = 6
_ORIGINAL_SEED = 46010000
_RIVALS = ("founder", "incumbent", "v2")


def _path(data, generation):
    return data / "heats" / str(generation // 1000) / f"{generation}.json.gz"


def _population(generation, parent, original_rng, *, focus=False):
    # The first batch used a continuous mutation stream and decaying noise.
    # Subsequent generations can be restarted independently from their parent.
    if generation <= _INITIAL:
        seed = _ORIGINAL_SEED + (generation - 1) * 3 * track.BLOCKS
        sigma = 0.2 * 0.85 ** (generation - 1)
        rng = original_rng
    else:
        seed, sigma = track._seed(generation), track.SIGMA
        rng = random.Random(seed)
    return seed, sigma, list(evolve.population(parent, track.PAIRS, sigma, rng, focus=focus))


def _check_game(row, game):
    if any(row[k] != v for k, v in asdict(game).items()):
        raise ValueError("unexpected training game or replay order")
    size = len(set(evolve.LAYOUTS[game.layout]))
    scores, rounds, winner = row["scores"], row["rounds"], row["winner"]

    def valid(score):
        return isinstance(score, list) and len(score) == size and all(type(n) is int for n in score)

    if not valid(scores) or type(rounds) is not int or not 1 <= rounds <= 100:
        raise ValueError("invalid scores or round count")
    winners = [i for i, score in enumerate(scores) if score >= TARGET_SCORE]
    if (winners != ([] if winner is None else [winner])
            or (winner is None and rounds != 100)
            or row["win"] != int(winner == game.seat)
            or row["draw"] != int(winner is None)):
        raise ValueError("winner disagrees with the game result")
    if "hands" in row:
        hands = row["hands"]
        if (len(hands) != rounds or hands[-1] != scores
                or not all(valid(s) and max(s) < TARGET_SCORE for s in hands[:-1])):
            raise ValueError("invalid hand history")


def _publish(data, row, population, games, checkpoint):
    generation = row["generation"]
    seed, sigma, genomes = population
    focus = row.get("screen") == 3
    scheduled = evolve.schedule(seed, track.BLOCKS, _RIVALS, len(genomes), focus=focus)
    for result, game in zip(games, scheduled, strict=True):
        _check_game(result, game)
    scores = [evolve._summary(games, i) for i in range(len(genomes))]
    selected = evolve.select(scores, focus=focus)
    if selected != row["selected"] or len(games) != row["trainingMatches"]:
        raise ValueError(f"generation {generation} does not reproduce the recorded selection")
    if checkpoint is not None:
        expected = dict(generation=generation, selected=selected, sigma=sigma, scores=scores)
        if generation > _INITIAL:
            expected["seed"] = seed
        if checkpoint["evolution"] != expected or track.model_hash(checkpoint) != row["model"]:
            raise ValueError(f"generation {generation} disagrees with checkpoint results")
    if track.model_hash(dict(format=neural.FORMAT, network=genomes[selected])) != row["model"]:
        raise ValueError(f"generation {generation} does not reproduce the selected weights")

    heat = dict(version=1, screen=row.get("screen", 1), generation=generation, seed=seed, sigma=sigma, selected=selected,
                competitors=[dict(network=w, **score) for w, score in zip(genomes, scores)],
                games=games)
    if focus:
        heat["wideSigma"] = evolve.EXPLORATION_SIGMA
    content = json.dumps(heat, separators=(",", ":"), allow_nan=False).encode()
    dest = _path(data, generation)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "heat.gz"
        staged.write_bytes(gzip.compress(content, mtime=0))
        # Publish a complete file and never overwrite an existing generation.
        dest.hardlink_to(staged)
    return dest


def record(data: Path, history: dict, candidate: dict, records: list[dict]) -> Path:
    """Save the completed training batch using only its on-disk parent."""
    previous, row = history["generations"][-2:]
    generation = row["generation"]
    if generation <= _INITIAL or generation != previous["generation"] + 1:
        raise ValueError("expected a scheduled generation following its parent")
    parent = json.loads((data / "checkpoint.json").read_bytes())
    if track.model_hash(parent) != previous["model"]:
        raise ValueError("on-disk parent changed during training")
    population = _population(generation, neural.parse_weights(parent), None, focus=row.get("screen") == 3)
    return _publish(data, row, population, records, candidate)


def backfill(data: Path, workers: int) -> None:
    """Replay missing training logs, checking each saved selection and checkpoint."""
    history = json.loads((data / "history.json").read_bytes())
    latest = json.loads((data / "checkpoint.json").read_bytes())
    track.validate(history, latest)
    rows = history["generations"]
    initial = [s["checkpoint"] for s in json.loads((data / "initial.json").read_bytes())]
    if len(initial) != _INITIAL + 1 or len(rows) < len(initial):
        raise ValueError("expected the founder and six initial generations")
    for i, cp in enumerate(initial):
        if track.model_hash(cp) != rows[i]["model"]:
            raise ValueError(f"generation {i} disagrees with initial weights")
    original_rng = random.Random(_ORIGINAL_SEED)
    founder = parent = neural.parse_weights(initial[0])
    for row in rows[1:]:
        generation = row["generation"]
        population = _population(generation, parent, original_rng, focus=row.get("screen") == 3)
        seed, _, genomes = population
        selected = genomes[row["selected"]]
        if track.model_hash(dict(format=neural.FORMAT, network=selected)) != row["model"]:
            raise ValueError(f"incorrect historical weights at generation {generation}")
        if not _path(data, generation).exists():
            print(f"Replaying generation {generation}", flush=True)
            rivals = dict(zip(_RIVALS, (founder, parent, None)))
            with TemporaryDirectory() as tmp, get_context("spawn").Pool(workers) as pool:
                evolve.evaluate(pool.imap, Path(tmp), "training", genomes, rivals, seed,
                                track.BLOCKS, track.SAMPLES, False, floor_guard=row.get("screen", 1) >= 2,
                                focus=row.get("screen") == 3)
                games = [json.loads(line) for line in (Path(tmp) / "training.jsonl").read_bytes().splitlines()]
            checkpoint = initial[generation] if generation <= _INITIAL else None
            if generation == len(rows) - 1:
                checkpoint = latest
            _publish(data, row, population, games, checkpoint)
        parent = selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    backfill(args.data, args.workers)


if __name__ == "__main__":
    main()
