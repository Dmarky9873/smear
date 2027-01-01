from __future__ import annotations
from enum import Enum
from threading import Lock

try:
    from backend.models import AuctionEvent, AuctionState, Card, Player, RoundState
    from .observation import BotObservation
except ImportError:
    from models import AuctionEvent, AuctionState, Card, Player, RoundState
    from bots.observation import BotObservation


class BotInformationAccess(str, Enum):
    FAIR_INFORMATION = "fair-information"
    OMNISCIENT = "omniscient"


class BotPlayer(Player):
    """Abstract base bot class"""

    information_access = BotInformationAccess.FAIR_INFORMATION

    def __init__(self, name: str, cards: set[Card] = None):
        super().__init__(name, cards)
        self._progress_lock = Lock()
        self._progress_active = False
        self._progress_label: str | None = None
        self._progress_detail: str | None = None
        self._progress_completed_units = 0
        self._progress_total_units = 0

    def choose_card(self, round_state: RoundState) -> Card:
        raise NotImplementedError

    def choose_auction_action(self, auction_state: AuctionState) -> AuctionEvent:
        raise NotImplementedError

    def choose_card_from_observation(
        self,
        observation: BotObservation,
    ) -> Card:
        """Compatibility entrypoint for fair-information play decisions."""

        return self.choose_card(observation.to_legacy_round_state())

    def choose_auction_action_from_observation(
        self,
        observation: BotObservation,
    ) -> AuctionEvent:
        """Compatibility entrypoint for fair-information auction decisions."""

        return self.choose_auction_action(observation.auction.to_state())

    def set_match_observation(
        self,
        observation: BotObservation,
    ) -> None:
        """Populate legacy public match context from one observation.

        The controller invokes this method for fair-information bots instead
        of passing its live state objects. Bots can override it as they migrate
        away from ``set_match_context``.
        """

        legacy_context_setter = getattr(self, "set_match_context", None)
        if legacy_context_setter is None:
            return
        legacy_context_setter(
            player_names=list(observation.player_names),
            teams=[tuple(team) for team in observation.teams],
            match_scores=observation.match_score_map,
            target_score=observation.target_score,
            auction_state=observation.auction.to_state(),
            round_state=None,
        )

    def begin_progress(
        self,
        *,
        label: str,
        total_units: int,
        detail: str | None = None,
    ) -> None:
        with self._progress_lock:
            self._progress_active = True
            self._progress_label = label
            self._progress_detail = detail
            self._progress_completed_units = 0
            self._progress_total_units = max(total_units, 0)

    def update_progress(
        self,
        *,
        completed_units: int,
        detail: str | None = None,
    ) -> None:
        with self._progress_lock:
            if not self._progress_active:
                return
            self._progress_completed_units = max(completed_units, 0)
            if detail is not None:
                self._progress_detail = detail

    def clear_progress(self) -> None:
        with self._progress_lock:
            self._progress_active = False
            self._progress_label = None
            self._progress_detail = None
            self._progress_completed_units = 0
            self._progress_total_units = 0

    def get_progress_snapshot(self) -> dict | None:
        with self._progress_lock:
            if not self._progress_active:
                return None

            total_units = self._progress_total_units
            completed_units = min(self._progress_completed_units, total_units)
            percent_complete = (
                (completed_units / total_units) * 100 if total_units > 0 else 0.0
            )
            return {
                "label": self._progress_label,
                "detail": self._progress_detail,
                "completed_units": completed_units,
                "total_units": total_units,
                "percent_complete": percent_complete,
            }


def dispatch_bot_card_decision(
    bot: BotPlayer,
    *,
    observation: BotObservation,
    full_round_state: RoundState,
) -> Card:
    """Route a play decision according to the bot's declared information access."""

    if bot.information_access == BotInformationAccess.OMNISCIENT:
        return bot.choose_card(full_round_state)
    if bot.information_access == BotInformationAccess.FAIR_INFORMATION:
        return bot.choose_card_from_observation(observation)
    raise ValueError(
        f"unsupported information access for {bot.__class__.__name__}: "
        f"{bot.information_access!r}"
    )


def dispatch_bot_auction_decision(
    bot: BotPlayer,
    *,
    observation: BotObservation,
    full_auction_state: AuctionState,
) -> AuctionEvent:
    """Route an auction decision according to declared information access."""

    if bot.information_access == BotInformationAccess.OMNISCIENT:
        return bot.choose_auction_action(full_auction_state)
    if bot.information_access == BotInformationAccess.FAIR_INFORMATION:
        return bot.choose_auction_action_from_observation(observation)
    raise ValueError(
        f"unsupported information access for {bot.__class__.__name__}: "
        f"{bot.information_access!r}"
    )
