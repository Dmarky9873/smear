"""Advance one generation and measure the selected policy against Shmir V2.

Run with python -m backend.shmir_track --data PATH --workers 2 in a fresh
checkout of the code, with PATH pointing at a separate tracking checkout.
A new heat, checkpoint and summary history are recorded in PATH. Publish all
three files in one commit on success. Full-budget test results never
influence training or selection.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic

from . import bot_benchmark, shmir_evolve
from .bots import shmir_neural
from .bots.registry import get_ready_bot_rating_fingerprint

FIXED_SEED, FIXED_BLOCKS, FRESH_BLOCKS = 8700000, 16, 8
PAIRS, SIGMA, BLOCKS, SAMPLES = 2, 0.10, 6, 8
CANDIDATE, OPPONENT = "shmir-v3", "shmir"
TRAINING_GAMES = BLOCKS * (1 + 2 * PAIRS) * sum(len(set(u)) for u in shmir_evolve.LAYOUTS)
TOTAL_GAMES = TRAINING_GAMES + 3 * (FIXED_BLOCKS + FRESH_BLOCKS)
Progress = Callable[[int], None]

# Only these training changes preserve the same full-budget test.
ORIGINAL_SCREEN = "3feda316a14e4f2fdeef5fcaf2cf86ea5124f7929dae23e1c836f1a8490ab8be"
GUARDED_SCREEN = "e0093d47724661e7c998cf39699e11c7035a68afe8a3fa122b6a9e410b8748f0"
SOLO_SCREEN = "84f7271682fafe02f49b2f0a8b72fb006e2c243c315bde33532a0b8454a24bf4"


def policy_hash() -> str:
    """Pin game rules, factory implementations, trained models and protocol."""
    config = (FIXED_SEED, FIXED_BLOCKS, FRESH_BLOCKS, PAIRS, SIGMA, BLOCKS,
              SAMPLES, shmir_evolve.LAYOUTS, bot_benchmark.TARGET_SCORE)
    digest = sha256(json.dumps(config).encode())
    for key in (CANDIDATE, OPPONENT):
        digest.update(get_ready_bot_rating_fingerprint(key).encode())
    for name in ("gameplay.py", "card_utils.py", "bot_benchmark.py", "shmir_evolve.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def model_hash(checkpoint: dict) -> str:
    """Only the network determines identity, irrespective of run metadata."""
    weights = shmir_neural.parse_weights(checkpoint)
    if checkpoint.get("bidnet", True) is not True or any(
        abs(value) > 4 for row in weights for value in row
    ):
        raise ValueError("expected a bounded, bidnet-enabled checkpoint")
    return sha256(json.dumps(weights, separators=(",", ":")).encode()).hexdigest()


def _counts(rows, first: int, blocks: int) -> dict:
    missing = {(seed, seat) for seed in range(first, first + blocks) for seat in range(3)}
    wins_by_seed = [0] * blocks
    wins = draws = 0
    for row in rows:
        if row["event"] != "match" or row["opponent"] != OPPONENT:
            continue
        if not first <= row["seed"] < first + blocks:
            continue
        key = row["seed"], row["candidate_team"]
        if key not in missing or row["outcome"] not in ("win", "draw", "loss"):
            raise ValueError(f"duplicate, timed out or invalid match {key}")
        missing.remove(key)
        wins_by_seed[row["seed"] - first] += row["outcome"] == "win"
        wins += row["outcome"] == "win"
        draws += row["outcome"] == "draw"
    if missing:
        raise ValueError(f"missing {len(missing)} matches")
    counts = dict(wins=wins, draws=draws, matches=blocks * 3)
    # Retain one digit per three-seat rotation. A draw changes its denominator.
    if not draws:
        counts["winsBySeed"] = "".join(map(str, wins_by_seed))
    return counts


def fixed_counts(rows) -> dict:
    """Import the fixed three-seat panel from one bot_benchmark JSONL stream."""
    return _counts(rows, FIXED_SEED, FIXED_BLOCKS)


def _setup_worker(path: Path) -> None:
    # A new spawned interpreter for this checkpoint only. No cached forecasts
    # or module globals are shared with the trainer or the next generation.
    shmir_neural.MODEL_PATH = path


def _play(match: bot_benchmark.Match) -> dict:
    return bot_benchmark._play(match)[0]


def _seed(generation: int) -> int:
    # Reserve a separate range per generation. The 18 training seeds start at
    # offset zero and the eight fresh Shmir V2 seeds start at offset 50.
    if type(generation) is not int or generation < 0:
        raise ValueError("expected a non-negative generation number")
    return 56000000 + 100 * generation


def _completed(records, progress: Progress | None):
    """Report results received in schedule order, never tasks submitted to the pool."""
    for count, record in enumerate(records, 1):
        if record.get("outcome") == "timeout":
            raise ValueError("timed out during Shmir V2 benchmark")
        if progress is not None:
            progress(count)
        yield record


def benchmark(checkpoint: Path, workers: int, fresh_generation: int | None = None,
              *, progress: Progress | None = None):
    """Play full search against two copies of the original, non-neural Shmir V2 on fixed and optional fresh deals."""
    model_hash(json.loads(checkpoint.read_text(encoding="utf-8")))
    seeds = list(range(FIXED_SEED, FIXED_SEED + FIXED_BLOCKS))
    if fresh_generation is not None:
        first = _seed(fresh_generation) + 50
        seeds.extend(range(first, first + FRESH_BLOCKS))
    matches = [
        bot_benchmark.Match(CANDIDATE, OPPONENT, seed, seat, 3, 1, False, 100, 360)
        for seed in seeds for seat in range(3)
    ]
    with get_context("spawn").Pool(workers, _setup_worker, (checkpoint.resolve(),)) as pool:
        rows = list(_completed(pool.imap(_play, matches, chunksize=1), progress))
    fresh = None if fresh_generation is None else _counts(rows, first, FRESH_BLOCKS)
    return fixed_counts(rows), fresh


def _check_counts(counts: dict, blocks: int) -> None:
    if not isinstance(counts, dict) or any(
        type(counts.get(k)) is not int or counts[k] < 0 for k in ("wins", "draws", "matches")
    ) or counts["matches"] != 3 * blocks or counts["wins"] + counts["draws"] > counts["matches"]:
        raise ValueError("invalid Shmir V2 panel counts")
    if "winsBySeed" in counts:
        groups = counts["winsBySeed"]
        if (counts["draws"] or not isinstance(groups, str) or len(groups) != blocks
                or set(groups) - set("0123") or sum(map(int, groups)) != counts["wins"]):
            raise ValueError("invalid wins per deal sequence")


def _check_date(value: str) -> None:
    if not isinstance(value, str) or datetime.fromisoformat(value).tzinfo is None:
        raise ValueError("expected a timestamp with a timezone")


def validate(history: dict, checkpoint: dict) -> None:
    """Reject partial histories and mismatched restarts before doing expensive work."""
    current = policy_hash()
    policy = history.get("policy")
    known = (ORIGINAL_SCREEN, GUARDED_SCREEN, SOLO_SCREEN)
    upgrade = current in known and policy in known and known.index(policy) < known.index(current)
    if history.get("version") != 2 or (history.get("policy") != current and not upgrade):
        raise ValueError("history schema or policy changed, start a new comparison series")
    _check_date(history["updated"])
    if history.get("opponent") != OPPONENT or history.get("copies") != 2:
        raise ValueError("expected two Shmir V2 opponents")
    rows = history["generations"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("an initial generation is required")
    founder = json.loads(shmir_neural.MODEL_PATH.read_text(encoding="utf-8"))
    previous = model_hash(founder)
    last_screen = 1
    allowed = known.index(policy) + 1 if policy in known else 3
    for i, row in enumerate(rows):
        guarded = row.get("screen", 1)
        if type(guarded) is not int or not last_screen <= guarded <= allowed:
            raise ValueError("inconsistent training protocol")
        last_screen = guarded
        _check_date(row["date"])
        _check_counts(row["fixed"], FIXED_BLOCKS)
        # The initial six offline generations predate the fresh panel.
        if row["fresh"] is not None or i > 6:
            _check_counts(row["fresh"], FRESH_BLOCKS)
        if (
            type(row["generation"]) is not int or row["generation"] != i
            or type(row["selected"]) is not int or not 0 <= row["selected"] <= 2 * PAIRS
            or (i == 0 and row["selected"] != 0)
            or row["trainingMatches"] != (TRAINING_GAMES if i else 0)
            or not isinstance(row["model"], str) or len(row["model"]) != 64
            or any(c not in "0123456789abcdef" for c in row["model"])
            or (row["selected"] == 0 and row["model"] != previous)
        ):
            raise ValueError(f"invalid generation {i}")
        previous = row["model"]
    if model_hash(checkpoint) != previous or len(checkpoint["network"]) != len(founder["network"]):
        raise ValueError("checkpoint does not match the current champion")


def _evolve(parent: dict, generation: int, workers: int, output: Path,
            *, progress: Progress | None = None) -> dict:
    seed = _seed(generation)
    champion = shmir_neural.parse_weights(parent)
    rng = random.Random(seed)
    founder = shmir_evolve.initial(rng, shmir_neural.MODEL_PATH)
    population = list(shmir_evolve.population(champion, PAIRS, SIGMA, rng, focus=True))
    rivals = {"founder": founder, "incumbent": champion, "v2": None}
    with get_context("spawn").Pool(workers) as pool:
        def collect(play, jobs):
            return _completed(pool.imap(play, jobs), progress)

        scores = shmir_evolve.evaluate(collect, output, "training", population, rivals,
                                       seed, BLOCKS, SAMPLES, False, floor_guard=True, focus=True)
    selected = shmir_evolve.select(scores, focus=True)
    details = dict(generation=generation, seed=seed, sigma=SIGMA, selected=selected, scores=scores)
    return dict(format=shmir_neural.FORMAT, bidnet=True, network=population[selected], evolution=details)


def bootstrap(data: Path, workers: int) -> None:
    """Measure the six offline generations once. Never import training wins as test wins."""
    history_path = data / "history.json"
    checkpoint_path = data / "checkpoint.json"
    if history_path.exists() or checkpoint_path.exists():
        raise FileExistsError("refusing to replace existing results")
    seeds = json.loads((data / "initial.json").read_text(encoding="utf-8"))
    if len(seeds) != 7:
        raise ValueError("expected founder and six offline generations")
    founder = json.loads(shmir_neural.MODEL_PATH.read_text(encoding="utf-8"))
    if model_hash(seeds[0]["checkpoint"]) != model_hash(founder):
        raise ValueError("unexpected founder")
    history = dict(version=2, policy=policy_hash(), opponent=OPPONENT, copies=2, generations=[])
    measured = {}
    with TemporaryDirectory(dir=data) as staging:
        temp = Path(staging)
        for i, seed in enumerate(seeds):
            checkpoint = seed["checkpoint"]
            key = model_hash(checkpoint)
            details = checkpoint.get("evolution", {})
            if i and details.get("generation") != i:
                raise ValueError("unordered checkpoint series")
            if key not in measured:
                path = temp / f"model-{i}.json"
                shmir_evolve._save(path, checkpoint)
                measured[key], _ = benchmark(path, workers)
            row = dict(generation=i, date=seed["date"], selected=details.get("selected", 0),
                       trainingMatches=sum(score["matches"] for score in details.get("scores", [])),
                       fixed=measured[key], fresh=None, model=key)
            history["generations"].append(row)
            print(f"Generation {i}: {measured[key]}", flush=True)
        history["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        validate(history, checkpoint)
        shmir_evolve._save(temp / "checkpoint.json", checkpoint)
        shmir_evolve._save(temp / "history.json", history)
        (temp / "checkpoint.json").replace(checkpoint_path)
        try:
            (temp / "history.json").replace(history_path)
        except OSError:
            checkpoint_path.unlink()
            raise


def _archive(data: Path, history: dict, candidate: dict, training: Path) -> Path:
    from .shmir_heats import record
    games = [json.loads(line) for line in training.read_bytes().splitlines()]
    return record(data, history, candidate, games)


def advance(data: Path, workers: int, runner: str = "local",
            *, progress: Progress | None = None) -> dict:
    """Collect comparable compute timings and stage all outputs before publication."""
    if runner not in {"local", "mac", "github"} or type(workers) is not int or workers < 1:
        raise ValueError("invalid runner or worker count")
    history_path = data / "history.json"
    checkpoint_path = data / "checkpoint.json"
    original_history = history_path.read_bytes()
    original_checkpoint = checkpoint_path.read_bytes()
    history = json.loads(original_history)
    checkpoint = json.loads(original_checkpoint)
    validate(history, checkpoint)

    generation = len(history["generations"])
    with TemporaryDirectory(dir=data) as staging:
        temp = Path(staging)
        start = monotonic()
        candidate = _evolve(checkpoint, generation, workers, temp, progress=progress)
        trained = monotonic()
        details = candidate["evolution"]
        shmir_evolve._save(temp / "checkpoint.json", candidate)
        testing = None if progress is None else lambda count: progress(TRAINING_GAMES + count)
        fixed, fresh = benchmark(temp / "checkpoint.json", workers, generation, progress=testing)
        tested = monotonic()
        _check_counts(fresh, FRESH_BLOCKS)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        current = dict(generation=generation, date=now, selected=details["selected"],
                       trainingMatches=sum(s["matches"] for s in details["scores"]),
                       fixed=fixed, fresh=fresh, model=model_hash(candidate),
                       screen=3, runner=runner, workers=workers, trainingSeconds=round(trained-start, 3),
                       testSeconds=round(tested-trained, 3))
        history["policy"] = policy_hash()
        history["updated"] = now
        history["generations"].append(current)
        validate(history, candidate)
        shmir_evolve._save(temp / "history.json", history)
        if (original_history != history_path.read_bytes()
                or original_checkpoint != checkpoint_path.read_bytes()):
            raise RuntimeError("tracking data changed during the benchmark")
        archived = _archive(data, history, candidate, temp / "training.jsonl")
        try:
            (temp / "checkpoint.json").replace(checkpoint_path)
            (temp / "history.json").replace(history_path)
        except OSError:
            archived.unlink()
            (temp / "previous.json").write_bytes(original_checkpoint)
            (temp / "previous.json").replace(checkpoint_path)
            raise
    return current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not (args.data / "history.json").exists():
        bootstrap(args.data, args.workers)
    print(json.dumps(advance(args.data, args.workers), indent=2))


if __name__ == "__main__":
    main()
