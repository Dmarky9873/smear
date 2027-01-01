from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Direct script execution must use the same package as the bots. Mixing
# models.AuctionEvent with backend.models.AuctionEvent rejects legal bids
# when the repository is also on PYTHONPATH.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "backend"

try:
    from .bots.base import BotPlayer
    from .bots.human_information_minimax_n_trick_bot import (
        HumanInformationMinimaxNTrickPlayer,
    )
    from .bots.human_information_minimax_one_trick_bot import (
        HumanInformationMinimaxOneTrickPlayer,
    )
    from .bots.omniscient_minimax_n_trick_bot import OmniscientMinimaxNTrickPlayer
    from .bots.omniscient_minimax_one_trick_bot import OmniscientMinimaxOneTrickPlayer
    from .bots.registry import (
        build_ready_bot,
        get_ready_bot_rating_fingerprint,
        get_ready_bot_spec,
    )
    from .gameplay import MatchController, MatchResult
except ImportError:
    from bots.base import BotPlayer
    from bots.human_information_minimax_n_trick_bot import (
        HumanInformationMinimaxNTrickPlayer,
    )
    from bots.human_information_minimax_one_trick_bot import (
        HumanInformationMinimaxOneTrickPlayer,
    )
    from bots.omniscient_minimax_n_trick_bot import OmniscientMinimaxNTrickPlayer
    from bots.omniscient_minimax_one_trick_bot import OmniscientMinimaxOneTrickPlayer
    from bots.registry import (
        build_ready_bot,
        get_ready_bot_rating_fingerprint,
        get_ready_bot_spec,
    )
    from gameplay import MatchController, MatchResult


TARGET_SCORE = 21
MAX_PLAYERS = 8
MIN_PLAYERS = 3
BENCHMARK_REPORT_SCHEMA = "smear.benchmark.v3"
BotFactory = Callable[[str], BotPlayer]
PlayerModelArg = str | type[BotPlayer] | BotFactory | BotPlayer


@dataclass(frozen=True)
class ResolvedModelSpec:
    key: str
    label: str
    factory: BotFactory
    artifact_fingerprint: str | None = None


def _ready_bot_artifact_fingerprint(bot_id: str) -> str | None:
    """Return a registered artifact identity without restricting custom depths."""
    try:
        return get_ready_bot_rating_fingerprint(bot_id)
    except ValueError:
        return None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = percentile * (len(ordered) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return (
        ordered[lower_index]
        + ((ordered[upper_index] - ordered[lower_index]) * fraction)
    )


def _decision_timing_summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "total_seconds": sum(values),
        "average_seconds": (sum(values) / len(values)) if values else None,
        "p50_seconds": _percentile(values, 0.50),
        "p95_seconds": _percentile(values, 0.95),
        "max_seconds": max(values) if values else None,
    }


def _parse_minimax_bot_id(bot_id: str) -> tuple[str, int] | None:
    if bot_id == "one-trick-minmax":
        return ("human", 1)
    if bot_id == "o-one-trick-minmax":
        return ("omniscient", 1)

    omniscient = bot_id.startswith("o-")
    normalized_id = bot_id[2:] if omniscient else bot_id
    suffix = "-trick-minmax"
    if not normalized_id.endswith(suffix):
        return None

    depth_token = normalized_id[: -len(suffix)]
    if not depth_token.isdigit():
        return None

    family = "omniscient" if omniscient else "human"
    return family, int(depth_token)


def _build_minimax_resolved_spec(family: str, depth: int) -> ResolvedModelSpec:
    if depth <= 0:
        raise ValueError("depth must be positive")

    if family == "human":
        if depth == 1:
            return ResolvedModelSpec(
                key="one-trick-minmax",
                label="L-1 Minmax",
                factory=lambda player_name: HumanInformationMinimaxOneTrickPlayer(
                    player_name
                ),
                artifact_fingerprint=_ready_bot_artifact_fingerprint(
                    "one-trick-minmax"
                ),
            )
        return ResolvedModelSpec(
            key=f"{depth}-trick-minmax",
            label=f"L-{depth} Minmax",
            factory=lambda player_name, depth=depth: HumanInformationMinimaxNTrickPlayer(
                player_name,
                depth=depth,
            ),
            artifact_fingerprint=_ready_bot_artifact_fingerprint(
                f"{depth}-trick-minmax"
            ),
        )

    if family == "omniscient":
        if depth == 1:
            return ResolvedModelSpec(
                key="o-one-trick-minmax",
                label="Omniscient L-1 Minmax",
                factory=lambda player_name: OmniscientMinimaxOneTrickPlayer(
                    player_name
                ),
                artifact_fingerprint=_ready_bot_artifact_fingerprint(
                    "o-one-trick-minmax"
                ),
            )
        return ResolvedModelSpec(
            key=f"o-{depth}-trick-minmax",
            label=f"Omniscient L-{depth} Minmax",
            factory=lambda player_name, depth=depth: OmniscientMinimaxNTrickPlayer(
                player_name,
                depth=depth,
            ),
            artifact_fingerprint=_ready_bot_artifact_fingerprint(
                f"o-{depth}-trick-minmax"
            ),
        )

    raise ValueError(f"unsupported minimax family: {family}")


def _resolve_model_spec(
    model: PlayerModelArg,
    *,
    depth: int | None = None,
) -> ResolvedModelSpec:
    if isinstance(model, str):
        minimax_spec = _parse_minimax_bot_id(model)
        if minimax_spec is not None and depth is not None:
            family, _ = minimax_spec
            return _build_minimax_resolved_spec(family, depth)

        spec = get_ready_bot_spec(model)
        return ResolvedModelSpec(
            key=spec.id,
            label=spec.label,
            factory=lambda player_name, bot_id=spec.id: build_ready_bot(
                bot_id,
                player_name,
            ),
            artifact_fingerprint=get_ready_bot_rating_fingerprint(spec.id),
        )

    if isinstance(model, BotPlayer):
        model_class = type(model)
        return ResolvedModelSpec(
            key=model_class.__name__,
            label=model_class.__name__,
            factory=lambda player_name, cls=model_class: cls(player_name),
        )

    if inspect.isclass(model) and issubclass(model, BotPlayer):
        return ResolvedModelSpec(
            key=model.__name__,
            label=model.__name__,
            factory=lambda player_name, cls=model: cls(player_name),
        )

    if callable(model):
        label = getattr(model, "__name__", model.__class__.__name__)

        def _factory(player_name: str, fn: BotFactory = model) -> BotPlayer:
            controller = fn(player_name)
            if not isinstance(controller, BotPlayer):
                raise TypeError(
                    f"model factory '{label}' must return a BotPlayer instance"
                )
            return controller

        artifact_fingerprint = getattr(model, "artifact_fingerprint", None)
        if artifact_fingerprint is not None and not isinstance(
            artifact_fingerprint,
            str,
        ):
            raise TypeError(
                f"model factory '{label}' artifact_fingerprint must be a string"
            )
        return ResolvedModelSpec(
            key=label,
            label=label,
            factory=_factory,
            artifact_fingerprint=artifact_fingerprint,
        )

    raise TypeError(f"unsupported model type: {type(model)!r}")


def _resolve_model_specs(
    model1: PlayerModelArg,
    model2: PlayerModelArg,
    model3: PlayerModelArg | None = None,
    model4: PlayerModelArg | None = None,
    model5: PlayerModelArg | None = None,
    model6: PlayerModelArg | None = None,
    model7: PlayerModelArg | None = None,
    model8: PlayerModelArg | None = None,
    *,
    depth: int | None = None,
) -> list[ResolvedModelSpec]:
    provided_models = [
        model
        for model in [model1, model2, model3, model4, model5, model6, model7, model8]
        if model is not None
    ]

    if len(provided_models) < 2:
        raise ValueError("at least two models must be provided")
    if len(provided_models) > MAX_PLAYERS:
        raise ValueError(f"no more than {MAX_PLAYERS} models may be provided")

    return [_resolve_model_spec(model, depth=depth) for model in provided_models]


def _build_simulation_roster(
    base_model_specs: list[ResolvedModelSpec],
    team_size: int,
    *,
    three_player: bool = False,
) -> tuple[list[str], list[ResolvedModelSpec], list[tuple[str, ...]]]:
    if team_size <= 0:
        raise ValueError("team_size must be positive")
    if three_player and team_size != 1:
        raise ValueError("three-player mode requires team_size 1")
    if three_player and len(base_model_specs) > MIN_PLAYERS:
        raise ValueError("three-player mode accepts at most three models")

    requested_players = len(base_model_specs) * team_size
    if requested_players > MAX_PLAYERS:
        raise ValueError(
            f"team_size {team_size} with {len(base_model_specs)} models exceeds "
            f"the {MAX_PLAYERS}-player limit"
        )

    player_names: list[str] = []
    seat_model_specs: list[ResolvedModelSpec] = []
    teams: list[tuple[str, ...]] = []
    next_player_number = 1

    for model_spec in base_model_specs:
        team_members: list[str] = []
        for _ in range(team_size):
            player_name = f"Player {next_player_number}"
            next_player_number += 1
            player_names.append(player_name)
            seat_model_specs.append(model_spec)
            team_members.append(player_name)
        teams.append(tuple(team_members))

    filler_model = _resolve_model_spec("random")
    while len(seat_model_specs) < MIN_PLAYERS:
        player_name = f"Player {next_player_number}"
        next_player_number += 1
        player_names.append(player_name)
        seat_model_specs.append(filler_model)
        teams.append((player_name,))

    return player_names, seat_model_specs, teams


def _render_progress_bar(
    completed: int,
    total: int,
    width: int = 30,
    label: str = "Simulating games",
) -> None:
    if total <= 0:
        return
    ratio = completed / total
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    sys.stderr.write(
        f"\r{label}: [{bar}] {completed}/{total} ({ratio * 100:5.1f}%)"
    )
    if completed == total:
        sys.stderr.write("\n")
    sys.stderr.flush()


class Simulator:
    def __init__(self, controller: MatchController):
        self._controller = controller

    def run_match(self, alpha: int) -> MatchResult:
        return self._controller.run_match(alpha)


def _build_team_model_specs(
    player_names: list[str],
    model_specs: list[ResolvedModelSpec],
    teams: list[tuple[str, ...]],
) -> list[ResolvedModelSpec]:
    spec_by_player = {
        player_name: model_spec
        for player_name, model_spec in zip(player_names, model_specs)
    }
    team_model_specs: list[ResolvedModelSpec] = []

    for team in teams:
        first_spec = spec_by_player[team[0]]
        if any(spec_by_player[player_name].key != first_spec.key for player_name in team):
            raise ValueError(
                "each simulated team must use a single model in fair mode")
        team_model_specs.append(first_spec)

    return team_model_specs


def _build_fair_team_assignments(
    team_model_specs: list[ResolvedModelSpec],
) -> list[tuple[ResolvedModelSpec, ...]]:
    if not team_model_specs:
        return []

    assignments: list[tuple[ResolvedModelSpec, ...]] = []
    seen_assignment_keys: set[tuple[str, ...]] = set()
    candidate_orders = [team_model_specs, list(reversed(team_model_specs))]

    for candidate_order in candidate_orders:
        for rotation in range(len(candidate_order)):
            rotated_specs = tuple(
                candidate_order[rotation:] + candidate_order[:rotation]
            )
            assignment_key = tuple(spec.key for spec in rotated_specs)
            if assignment_key in seen_assignment_keys:
                continue
            seen_assignment_keys.add(assignment_key)
            assignments.append(rotated_specs)

    return assignments


def _build_assignment_summary(
    player_names: list[str],
    teams: list[tuple[str, ...]],
    team_assignment: tuple[ResolvedModelSpec, ...],
) -> tuple[dict[str, str], list[dict], list[dict]]:
    if len(teams) != len(team_assignment):
        raise ValueError("team assignment count must match simulated teams")

    model_key_by_player: dict[str, str] = {}
    model_label_by_player: dict[str, str] = {}
    for team, model_spec in zip(teams, team_assignment):
        for player_name in team:
            model_key_by_player[player_name] = model_spec.key
            model_label_by_player[player_name] = model_spec.label

    seat_models = [
        {
            "player_name": player_name,
            "model_key": model_key_by_player[player_name],
            "model_label": model_label_by_player[player_name],
        }
        for player_name in player_names
    ]
    team_summaries = [
        {
            "team_name": " / ".join(team),
            "player_names": list(team),
            "model_keys": [model_key_by_player[player_name] for player_name in team],
            "model_labels": [model_label_by_player[player_name] for player_name in team],
        }
        for team in teams
    ]
    return model_key_by_player, seat_models, team_summaries


def _instantiate_assignment_bots(
    teams: list[tuple[str, ...]],
    team_assignment: tuple[ResolvedModelSpec, ...],
) -> dict[str, BotPlayer]:
    controllers: dict[str, BotPlayer] = {}
    for team, model_spec in zip(teams, team_assignment):
        for player_name in team:
            controllers[player_name] = model_spec.factory(player_name)
    return controllers


def benchmark_models(
    n: int,
    alpha: int,
    model1: PlayerModelArg,
    model2: PlayerModelArg,
    model3: PlayerModelArg | None = None,
    model4: PlayerModelArg | None = None,
    model5: PlayerModelArg | None = None,
    model6: PlayerModelArg | None = None,
    model7: PlayerModelArg | None = None,
    model8: PlayerModelArg | None = None,
    show_progress: bool = True,
    team_size: int = 1,
    depth: int | None = None,
    fair: bool = False,
    seed: int | None = None,
    three_player: bool = False,
    progress_label: str = "Simulating games",
) -> dict:
    if n <= 0:
        raise ValueError("n must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if depth is not None and depth <= 0:
        raise ValueError("depth must be positive")

    base_model_specs = _resolve_model_specs(
        model1,
        model2,
        model3,
        model4,
        model5,
        model6,
        model7,
        model8,
        depth=depth,
    )
    player_names, model_specs, teams = _build_simulation_roster(
        base_model_specs,
        team_size,
        three_player=three_player,
    )
    team_members_by_name = {" / ".join(team): team for team in teams}
    model_label_by_key = {
        model_spec.key: model_spec.label for model_spec in model_specs}
    model_artifact_fingerprints: dict[str, str | None] = {}
    for model_spec in model_specs:
        previous_fingerprint = model_artifact_fingerprints.get(model_spec.key)
        if (
            model_spec.key in model_artifact_fingerprints
            and previous_fingerprint != model_spec.artifact_fingerprint
        ):
            raise ValueError(
                f"model key '{model_spec.key}' resolved to multiple artifacts"
            )
        model_artifact_fingerprints[model_spec.key] = (
            model_spec.artifact_fingerprint
        )
    seat_counts: dict[str, int] = {}
    for model_spec in model_specs:
        seat_counts[model_spec.key] = seat_counts.get(model_spec.key, 0) + 1

    model_results = {
        model_key: {
            "label": model_label_by_key[model_key],
            "seat_count": seat_counts[model_key],
            "games_won": 0.0,
            "win_percentage": 0.0,
        }
        for model_key in seat_counts
    }

    draws = 0
    total_rounds = 0
    auction_decision_seconds: list[float] = []
    play_decision_seconds: list[float] = []
    auction_decision_seconds_by_model: dict[str, list[float]] = {
        model_key: []
        for model_key in model_results
    }
    play_decision_seconds_by_model: dict[str, list[float]] = {
        model_key: []
        for model_key in model_results
    }
    team_model_specs = _build_team_model_specs(
        player_names, model_specs, teams)

    if fair:
        fair_assignments = _build_fair_team_assignments(team_model_specs)
        effective_seed = 0 if seed is None else seed
    else:
        fair_assignments = [tuple(team_model_specs)]
        effective_seed = seed

    fair_seed_blocks: list[dict] | None = None
    if fair:
        assignment_count = len(fair_assignments)
        fair_seed_blocks = []
        for block_index, block_start in enumerate(range(0, n, assignment_count)):
            games_scheduled = min(assignment_count, n - block_start)
            fair_seed_blocks.append(
                {
                    "seed": effective_seed + block_index,
                    "games_played": games_scheduled,
                    "assignment_count": assignment_count,
                    "complete": games_scheduled == assignment_count,
                    "assignment_indices": [],
                    "draws": 0,
                    "models": {
                        model_key: {
                            "label": model_label_by_key[model_key],
                            "games_won": 0.0,
                            "win_percentage": 0.0,
                        }
                        for model_key in model_results
                    },
                }
            )

    assignment_game_counts = [0 for _ in fair_assignments]
    for simulation_index in range(n):
        assignment_game_counts[simulation_index % len(fair_assignments)] += 1

    assignment_summaries = []
    for assignment_index, team_assignment in enumerate(fair_assignments, start=1):
        _, assignment_seat_models, assignment_teams = _build_assignment_summary(
            player_names,
            teams,
            team_assignment,
        )
        assignment_summaries.append(
            {
                "assignment_index": assignment_index,
                "games_scheduled": assignment_game_counts[assignment_index - 1],
                "seat_models": assignment_seat_models,
                "teams": assignment_teams,
            }
        )

    _, canonical_seat_models, canonical_teams = _build_assignment_summary(
        player_names,
        teams,
        fair_assignments[0],
    )

    if show_progress:
        _render_progress_bar(0, n, label=progress_label)

    started_at = time.perf_counter()

    for simulation_index in range(n):
        assignment_index = simulation_index % len(fair_assignments)
        team_assignment = fair_assignments[assignment_index]
        if effective_seed is not None:
            if fair:
                game_seed = effective_seed + \
                    (simulation_index // len(fair_assignments))
            else:
                game_seed = effective_seed + simulation_index
            random.seed(game_seed)

        controllers = _instantiate_assignment_bots(teams, team_assignment)
        current_model_key_by_player, _, _ = _build_assignment_summary(
            player_names,
            teams,
            team_assignment,
        )
        controller = MatchController.create(
            num_players=len(model_specs),
            player_names=player_names,
            teams=teams,
            bots=controllers,
            target_score=TARGET_SCORE,
        )
        simulator = Simulator(controller)
        match_result = simulator.run_match(alpha)
        fair_seed_block = (
            fair_seed_blocks[simulation_index // len(fair_assignments)]
            if fair_seed_blocks is not None
            else None
        )
        if fair_seed_block is not None:
            fair_seed_block["assignment_indices"].append(assignment_index + 1)
        total_rounds += match_result.rounds_played
        auction_decision_seconds.extend(match_result.auction_decision_seconds)
        play_decision_seconds.extend(match_result.play_decision_seconds)
        for player_name, decision_seconds in match_result.auction_decision_timings:
            model_key = current_model_key_by_player[player_name]
            auction_decision_seconds_by_model[model_key].append(
                decision_seconds
            )
        for player_name, decision_seconds in match_result.play_decision_timings:
            model_key = current_model_key_by_player[player_name]
            play_decision_seconds_by_model[model_key].append(
                decision_seconds
            )

        if match_result.is_draw:
            draws += 1
            if fair_seed_block is not None:
                fair_seed_block["draws"] += 1
        else:
            try:
                winning_player_names = {
                    player_name
                    for team_name in match_result.winner_names
                    for player_name in team_members_by_name[team_name]
                }
            except KeyError as exc:
                raise ValueError(
                    f"simulation returned an unknown winning team: {exc.args[0]}"
                ) from exc

            winning_model_keys = sorted(
                {
                    current_model_key_by_player[player_name]
                    for player_name in winning_player_names
                }
            )
            win_share = 1.0 / len(winning_model_keys)
            for model_key in winning_model_keys:
                model_results[model_key]["games_won"] += win_share
                if fair_seed_block is not None:
                    fair_seed_block["models"][model_key]["games_won"] += win_share

        if show_progress:
            _render_progress_bar(simulation_index + 1, n, label=progress_label)

    elapsed_seconds = time.perf_counter() - started_at
    games_per_second = n / elapsed_seconds if elapsed_seconds > 0 else None
    rounds_per_second = (
        total_rounds / elapsed_seconds if elapsed_seconds > 0 else None
    )

    for model_key, stats in model_results.items():
        stats["win_percentage"] = (stats["games_won"] / n) * 100
    if fair_seed_blocks is not None:
        for block in fair_seed_blocks:
            block_games = block["games_played"]
            for stats in block["models"].values():
                stats["win_percentage"] = (
                    (stats["games_won"] / block_games) * 100
                )

    all_decision_seconds = [
        *auction_decision_seconds,
        *play_decision_seconds,
    ]
    fair_schedule_summary = (
        {
            "strategy": "rotations_and_reversals",
            "assignment_count": len(fair_assignments),
            "fully_balanced": n % len(fair_assignments) == 0,
            "assignments": assignment_summaries,
        }
        if fair
        else None
    )
    evaluation_provenance = {
        "report_schema": BENCHMARK_REPORT_SCHEMA,
        "rules": {
            "alpha": alpha,
            "target_score": TARGET_SCORE,
        },
        "players": {
            "count": len(model_specs),
            "names": list(player_names),
            "team_size": team_size,
            "three_player": three_player,
        },
        "comparison_mode": "fair" if fair else "standard",
        "root_seed": effective_seed,
        "model_keys": sorted(model_results),
        "model_artifact_fingerprints": {
            model_key: model_artifact_fingerprints[model_key]
            for model_key in sorted(model_results)
        },
        "fair_schedule": (
            {
                "strategy": fair_schedule_summary["strategy"],
                "assignment_count": fair_schedule_summary[
                    "assignment_count"
                ],
                "assignments": [
                    {
                        "assignment_index": assignment["assignment_index"],
                        "seat_models": [
                            {
                                "player_name": seat["player_name"],
                                "model_key": seat["model_key"],
                            }
                            for seat in assignment["seat_models"]
                        ],
                        "teams": [
                            {
                                "player_names": list(team["player_names"]),
                                "model_keys": list(team["model_keys"]),
                            }
                            for team in assignment["teams"]
                        ],
                    }
                    for assignment in fair_schedule_summary["assignments"]
                ],
            }
            if fair_schedule_summary is not None
            else None
        ),
    }
    return {
        "games_played": n,
        "alpha": alpha,
        "team_size": team_size,
        "minimax_depth": depth,
        "three_player": three_player,
        "comparison_mode": "fair" if fair else "standard",
        "seed": effective_seed,
        "players_per_game": len(model_specs),
        "elapsed_seconds": elapsed_seconds,
        "average_seconds_per_game": elapsed_seconds / n,
        "average_seconds_per_round": (
            elapsed_seconds / total_rounds if total_rounds > 0 else None
        ),
        "games_per_second": games_per_second,
        "rounds_per_second": rounds_per_second,
        "bot_decision_timing": {
            "all": _decision_timing_summary(all_decision_seconds),
            "auction": _decision_timing_summary(auction_decision_seconds),
            "play": _decision_timing_summary(play_decision_seconds),
        },
        "bot_decision_timing_by_model": {
            model_key: {
                "label": model_label_by_key[model_key],
                "all": _decision_timing_summary(
                    [
                        *auction_decision_seconds_by_model[model_key],
                        *play_decision_seconds_by_model[model_key],
                    ]
                ),
                "auction": _decision_timing_summary(
                    auction_decision_seconds_by_model[model_key]
                ),
                "play": _decision_timing_summary(
                    play_decision_seconds_by_model[model_key]
                ),
            }
            for model_key in model_results
        },
        "seat_models": canonical_seat_models,
        "teams": canonical_teams,
        "fair_schedule": fair_schedule_summary,
        "fair_seed_blocks": fair_seed_blocks,
        "evaluation_provenance": evaluation_provenance,
        "draws": draws,
        "draw_percentage": (draws / n) * 100,
        "average_rounds_played": total_rounds / n,
        "models": model_results,
    }


def compare_models_objectively(
    n: int,
    alpha: int,
    model1: PlayerModelArg,
    model2: PlayerModelArg,
    model3: PlayerModelArg | None = None,
    model4: PlayerModelArg | None = None,
    model5: PlayerModelArg | None = None,
    model6: PlayerModelArg | None = None,
    model7: PlayerModelArg | None = None,
    model8: PlayerModelArg | None = None,
    *,
    show_progress: bool = True,
    team_size: int = 1,
    depth: int | None = None,
    seed: int | None = 0,
    three_player: bool = False,
    progress_label: str = "Simulating games",
) -> dict:
    return benchmark_models(
        n,
        alpha,
        model1,
        model2,
        model3,
        model4,
        model5,
        model6,
        model7,
        model8,
        show_progress=show_progress,
        team_size=team_size,
        depth=depth,
        fair=True,
        seed=seed,
        three_player=three_player,
        progress_label=progress_label,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run repeated all-bot Smear matches and summarize win rates.",
    )
    parser.add_argument("n", type=int, help="number of games to simulate")
    parser.add_argument(
        "alpha",
        type=int,
        help="maximum number of rounds before a draw is declared",
    )
    parser.add_argument(
        "--three-player",
        action="store_true",
        help=(
            "force an exactly three-player simulation; if only two models are "
            "supplied, the third seat is filled with random"
        ),
    )
    parser.add_argument(
        "--team-size",
        type=int,
        default=1,
        help=(
            "number of same-model seats to create per supplied model; "
            "for example, --team-size 2 with two models simulates a 2v2 match"
        ),
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help=(
            "override minimax bot search depth for minimax model ids; "
            "for example, --depth 3 with one-trick-minmax uses the 3-trick variant"
        ),
    )
    parser.add_argument(
        "--fair",
        action="store_true",
        help=(
            "reduce seat-order variance by rotating and reversing seat assignments; "
            "when combined with --seed, each seat assignment in a batch shares the same deal seed"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "optional RNG seed for reproducible simulations; "
            "in --fair mode, identical batch seeds are paired across seat assignments"
        ),
    )
    parser.add_argument("model1", help="first ready bot id")
    parser.add_argument("model2", help="second ready bot id")
    parser.add_argument(
        "models",
        nargs="*",
        help="optional additional ready bot ids (up to six total extras)",
    )
    args = parser.parse_args()

    if len(args.models) > 6:
        raise SystemExit("no more than eight total models may be provided")

    result = benchmark_models(
        args.n,
        args.alpha,
        args.model1,
        args.model2,
        *args.models,
        team_size=args.team_size,
        depth=args.depth,
        fair=args.fair,
        seed=args.seed,
        three_player=args.three_player,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
"""python simulator.py --fair --seed 0 60 50 3-trick-minmax greedy"""
