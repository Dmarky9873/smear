from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from backend.bots.random_bot import RandomPlayer
from backend.bots.stupid_bot import StupidBot
from backend.models import Card, Deck, Player, RoundState, Team, TrickState


def _round_state_with_hand(card_codes: set[str]) -> RoundState:
    player = Player("A", {Card(code) for code in card_codes})
    return RoundState(
        players=[player],
        current_player=player,
        trump=None,
        current_trick=TrickState(
            leader=player,
            plays=[],
            players=[player],
            trump=None,
        ),
        hidden_cards=set(),
        trick_history=[],
        teams=[Team([player], set())],
        deck=Deck("10"),
    )


def test_random_bot_samples_from_a_canonical_card_order() -> None:
    round_state = _round_state_with_hand({"AH", "10C", "QS"})
    with patch(
        "backend.bots.random_bot.choice",
        side_effect=lambda cards: cards[0],
    ) as mocked_choice:
        chosen_card = RandomPlayer("A").choose_card(round_state)

    population = mocked_choice.call_args.args[0]
    assert [card.code for card in population] == ["10C", "AH", "QS"]
    assert chosen_card.code == "10C"


def test_stupid_bot_breaks_random_ties_from_a_canonical_card_order() -> None:
    round_state = _round_state_with_hand({"AH", "AS"})
    with patch(
        "backend.bots.stupid_bot.choice",
        side_effect=lambda cards: cards[0],
    ) as mocked_choice:
        StupidBot("A").choose_card(round_state)

    population = mocked_choice.call_args.args[0]
    assert [card.code for card in population] == sorted(
        card.code for card in population
    )


def test_seeded_match_outcomes_are_stable_across_python_hash_seeds() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = """
import json
from backend.simulator import benchmark_models

report = benchmark_models(
    6,
    10,
    "random",
    "stupid",
    "greedy",
    show_progress=False,
    fair=True,
    seed=314159,
)
print(json.dumps({
    "draws": report["draws"],
    "average_rounds_played": report["average_rounds_played"],
    "wins": {
        model_id: stats["games_won"]
        for model_id, stats in report["models"].items()
    },
}, sort_keys=True))
"""

    outputs: list[str] = []
    for hash_seed in ("1", "777"):
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(completed.stdout)

    assert outputs[0] == outputs[1]
