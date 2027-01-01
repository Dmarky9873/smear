"""Seat-balanced full matches against repeated copies of each registered rival.

Example: python -m backend.bot_benchmark --candidate greedy --opponents random
         stupid --players 3 --blocks 10 --seed 123 --workers 4 > matches.jsonl

Each line of stdout is JSON. A manifest is followed by one result per match as
it finishes and a summary for each opponent. Match order is worker-dependent.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from multiprocessing import Pool
import random
import signal
import time

from .bots.registry import get_ready_bot_rating_fingerprint, get_ready_bot_spec
from .gameplay import MatchController
from .simulator import MAX_PLAYERS, MIN_PLAYERS, TARGET_SCORE, _decision_timing_summary


class _PairedController(MatchController):
    """Keep choices and nested bot rollouts from advancing the deal RNG."""

    decision_state: object
    round_trace: list[dict] | None = None

    def run_bot_turns(self, max_steps: int = 512) -> None:
        deal_state = random.getstate()
        random.setstate(self.decision_state)
        try:
            super().run_bot_turns(max_steps)
        finally:
            self.decision_state = random.getstate()
            random.setstate(deal_state)
        if self.round_trace is not None and self.session.phase in {
            "round_complete",
            "match_complete",
        }:
            # Read the completed round only. No bot receives this log.
            session = self.session
            self.round_trace.append(
                {
                    "bids": [
                        [event.bidder_name, event.amount or 0]
                        for event in session.auction.state.bid_history
                    ],
                    "tricks": [
                        [trick.leader.name, [play.card.code for play in trick.plays]]
                        for trick in session.game.round_state.trick_history
                    ],
                    "points": {
                        row["name"]: row["total_points"]
                        for row in session.last_round_score["results"]
                    },
                    "scores": dict(session.match_scores),
                }
            )


@dataclass(frozen=True)
class Match:
    candidate: str
    opponent: str
    seed: int
    candidate_team: int
    players: int
    team_size: int
    alternating: bool
    max_rounds: int
    timeout: float
    trace_rounds: bool = False

    def controller(self) -> _PairedController:
        names = [f"Player {i + 1}" for i in range(self.players)]
        if self.alternating:
            count = self.players // self.team_size
            teams = [tuple(names[i::count]) for i in range(count)]
        else:
            teams = [
                tuple(names[i : i + self.team_size])
                for i in range(0, self.players, self.team_size)
            ]
        ids = [
            self.candidate if name in teams[self.candidate_team] else self.opponent
            for name in names
        ]
        random.seed(self.seed)
        controller = _PairedController.create(
            self.players,
            names,
            teams,
            player_bot_ids=ids,
            target_score=TARGET_SCORE,
        )
        controller.decision_state = random.Random(f"choices:{self.seed}").getstate()
        if self.trace_rounds:
            controller.round_trace = []
        return controller


class _MatchTimeout(Exception):
    pass


def _timeout(signum, frame):
    raise _MatchTimeout()


def _play(match: Match) -> tuple[dict, list[float], list[float]]:
    """Return raw decision durations to the parent for exact pooled quantiles."""
    row = {
        "event": "match",
        "opponent": match.opponent,
        "seed": match.seed,
        "candidate_team": match.candidate_team,
    }
    own: list[float] = []
    other: list[float] = []
    previous = random.getstate()
    started = time.perf_counter()
    if match.timeout:
        handler = signal.signal(signal.SIGALRM, _timeout)
    try:
        if match.timeout:
            signal.setitimer(signal.ITIMER_REAL, match.timeout)
        controller = match.controller()
        result = controller.run_match(match.max_rounds)
    except _MatchTimeout:
        row["outcome"] = "timeout"
    finally:
        if match.timeout:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
        random.setstate(previous)
    row["seconds"] = time.perf_counter() - started
    if "outcome" not in row:
        members = controller.session.teams[match.candidate_team]
        won = " / ".join(members) in result.winner_names
        row.update(
            outcome="draw" if result.is_draw else ("win" if won else "loss"),
            rounds=result.rounds_played,
            scores=result.final_scores,
        )
        if match.trace_rounds:
            row["round_trace"] = controller.round_trace
        for decisions in (result.auction_decision_timings, result.play_decision_timings):
            for name, seconds in decisions:
                (own if name in members else other).append(seconds)
    return row, own, other


def _summary(opponent: str, rows: list[dict], own: list[float], other: list[float]) -> dict:
    counts = Counter(row["outcome"] for row in rows)
    # A timeout invalidates the entire paired seed for rate reporting. Keep
    # every raw win/loss and count the unpaired outcomes explicitly as well.
    incomplete = {row["seed"] for row in rows if row["outcome"] == "timeout"}
    paired = [row for row in rows if row["seed"] not in incomplete]
    paired_wins = sum(row["outcome"] == "win" for row in paired)
    return {
        "event": "summary",
        "opponent": opponent,
        "information_class": get_ready_bot_spec(opponent).information_class,
        "wins": counts["win"],
        "losses": counts["loss"],
        "draws": counts["draw"],
        "timeouts": counts["timeout"],
        "complete_blocks": len({row["seed"] for row in paired}),
        "balanced_games": len(paired),
        "balanced_wins": paired_wins,
        "win_rate": paired_wins / len(paired) if paired else None,
        "candidate_latency": _decision_timing_summary(own),
        "opponent_latency": _decision_timing_summary(other),
    }


def _emit(row: dict) -> None:
    print(json.dumps(row), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--opponents", nargs="+", required=True)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--team-size", type=int, default=1)
    parser.add_argument("--alternating", action="store_true", help="Seat teammates apart.")
    parser.add_argument("--seed", type=int, default=0, help="First deal seed.")
    parser.add_argument("--blocks", type=int, default=1, help="Seeds per opponent.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--trace-rounds",
        action="store_true",
        help="Include completed rounds' public bids, tricks, points and scores in match rows.",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=100, help="Draw after this many rounds."
    )
    parser.add_argument(
        "--timeout", type=float, default=0, help="Seconds per match (Unix), 0 disables."
    )
    args = parser.parse_args(argv)
    if not MIN_PLAYERS <= args.players <= MAX_PLAYERS:
        parser.error(f"players must be between {MIN_PLAYERS} and {MAX_PLAYERS}")
    if not 0 < args.team_size < args.players or args.players % args.team_size:
        parser.error("team size must divide the player count into at least two teams")
    if min(args.blocks, args.workers, args.max_rounds) < 1:
        parser.error("blocks, workers and max-rounds must be positive")
    if not math.isfinite(args.timeout) or args.timeout < 0:
        parser.error("timeout must be finite and nonnegative")
    if args.timeout and not hasattr(signal, "setitimer"):
        parser.error("timeout requires Unix interval timers")
    if len(set(args.opponents)) != len(args.opponents):
        parser.error("specify each opponent once")

    models = {}
    for key in dict.fromkeys([args.candidate, *args.opponents]):
        try:
            spec = get_ready_bot_spec(key)
        except ValueError as exc:
            parser.error(str(exc))
        models[key] = {
            "information_class": spec.information_class,
            "fingerprint": get_ready_bot_rating_fingerprint(key),
        }
    teams = args.players // args.team_size
    _emit(
        {
            "event": "manifest",
            "schema": "smear.bot-benchmark.v1",
            **vars(args),
            "target_score": TARGET_SCORE,
            "models": models,
            "games_per_opponent": args.blocks * teams,
        }
    )
    matches = (
        Match(
            args.candidate,
            opponent,
            seed,
            seat,
            args.players,
            args.team_size,
            args.alternating,
            args.max_rounds,
            args.timeout,
            args.trace_rounds,
        )
        for seed in range(args.seed, args.seed + args.blocks)
        for opponent in args.opponents
        for seat in range(teams)
    )
    records = defaultdict(list)
    own_times = defaultdict(list)
    other_times = defaultdict(list)
    with Pool(args.workers) as pool:
        for row, own, other in pool.imap_unordered(_play, matches):
            _emit(row)
            key = row["opponent"]
            records[key].append(row)
            own_times[key].extend(own)
            other_times[key].extend(other)
            if len(records[key]) == args.blocks * teams:
                _emit(
                    _summary(
                        key,
                        records.pop(key),
                        own_times.pop(key),
                        other_times.pop(key),
                    )
                )


if __name__ == "__main__":
    main()
