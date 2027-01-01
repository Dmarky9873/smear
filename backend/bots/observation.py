from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

try:
    from backend.models import (
        AuctionEvent,
        AuctionState,
        Card,
        Deck,
        Play,
        Player,
        RoundState,
        Team,
        TrickState,
    )
except ImportError:
    from models import (
        AuctionEvent,
        AuctionState,
        Card,
        Deck,
        Play,
        Player,
        RoundState,
        Team,
        TrickState,
    )


class HiddenInformationError(RuntimeError):
    """Raised when compatibility code tries to inspect a redacted hand."""


class RedactedCardCollection:
    """A count-only card collection used by the legacy RoundState adapter.

    Fair-information bots historically accepted ``RoundState``, whose player
    objects expose every hand.  The adapter preserves the small part of that
    interface needed by existing bots (notably ``len(player.cards)``) without
    manufacturing card identities or allowing iteration and membership tests.
    """

    __slots__ = ("_count",)

    def __init__(self, count: int):
        if count < 0:
            raise ValueError("redacted card count cannot be negative")
        self._count = count

    def __len__(self) -> int:
        return self._count

    def __bool__(self) -> bool:
        return self._count > 0

    def __iter__(self) -> Iterator[Card]:
        if self._count == 0:
            return iter(())
        raise HiddenInformationError(
            "card identities are redacted; only the collection size is public"
        )

    def __contains__(self, _card: object) -> bool:
        if self._count == 0:
            return False
        raise HiddenInformationError(
            "membership would reveal a redacted card identity"
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RedactedCardCollection):
            return self._count == other._count
        if isinstance(other, (set, frozenset)) and not other:
            return self._count == 0
        return False

    def __repr__(self) -> str:
        return f"<redacted cards: count={self._count}>"

    def __deepcopy__(self, _memo: dict) -> RedactedCardCollection:
        return RedactedCardCollection(self._count)


@dataclass(frozen=True, slots=True)
class PlayerObservation:
    name: str
    hand_size: int
    is_self: bool


@dataclass(frozen=True, slots=True)
class PlayObservation:
    player_name: str
    card: Card


@dataclass(frozen=True, slots=True)
class TrickObservation:
    leader_name: str
    plays: tuple[PlayObservation, ...]
    trump: str | None


@dataclass(frozen=True, slots=True)
class AuctionEventObservation:
    bidder_name: str
    action: str
    amount: int | None = None

    @classmethod
    def from_event(cls, event: AuctionEvent) -> AuctionEventObservation:
        return cls(
            bidder_name=event.bidder_name,
            action=event.action,
            amount=event.amount,
        )

    def to_event(self) -> AuctionEvent:
        return AuctionEvent(
            bidder_name=self.bidder_name,
            action=self.action,
            amount=self.amount,
        )


@dataclass(frozen=True, slots=True)
class AuctionObservation:
    dealer_index: int
    current_bidder_index: int
    player_names: tuple[str, ...]
    highest_bid: int | None
    highest_bidder_name: str | None
    passed_player_names: frozenset[str]
    bid_history: tuple[AuctionEventObservation, ...]
    is_complete: bool

    @classmethod
    def from_state(cls, state: AuctionState) -> AuctionObservation:
        return cls(
            dealer_index=state.dealer_index,
            current_bidder_index=state.current_bidder_index,
            player_names=tuple(state.player_names),
            highest_bid=state.highest_bid,
            highest_bidder_name=state.highest_bidder_name,
            passed_player_names=frozenset(state.passed_player_names),
            bid_history=tuple(
                AuctionEventObservation.from_event(event)
                for event in state.bid_history
            ),
            is_complete=state.is_complete,
        )

    @property
    def dealer_name(self) -> str:
        return self.player_names[self.dealer_index]

    @property
    def current_bidder_name(self) -> str:
        return self.player_names[self.current_bidder_index]

    def to_state(self) -> AuctionState:
        return AuctionState(
            dealer_index=self.dealer_index,
            current_bidder_index=self.current_bidder_index,
            player_names=list(self.player_names),
            highest_bid=self.highest_bid,
            highest_bidder_name=self.highest_bidder_name,
            passed_player_names=set(self.passed_player_names),
            bid_history=[event.to_event() for event in self.bid_history],
            is_complete=self.is_complete,
        )


@dataclass(frozen=True, slots=True)
class BotObservation:
    """Immutable information available to one bot at a decision boundary."""

    perspective_player_name: str
    players: tuple[PlayerObservation, ...]
    teams: tuple[tuple[str, ...], ...]
    own_hand: frozenset[Card]
    current_player_name: str
    trump: str | None
    current_trick: TrickObservation
    trick_history: tuple[TrickObservation, ...]
    hidden_card_count: int
    deck_low: str
    auction: AuctionObservation
    match_scores: tuple[tuple[str, int], ...]
    target_score: int
    round_number: int

    @classmethod
    def from_state(
        cls,
        *,
        perspective_player_name: str,
        round_state: RoundState,
        auction_state: AuctionState,
        teams: list[tuple[str, ...]],
        match_scores: dict[str, int],
        target_score: int,
        round_number: int,
    ) -> BotObservation:
        player_by_name = {
            player.name: player
            for player in round_state.players
        }
        try:
            perspective_player = player_by_name[perspective_player_name]
        except KeyError as exc:
            raise ValueError(
                f"unknown observation perspective: {perspective_player_name}"
            ) from exc

        def observe_trick(trick: TrickState) -> TrickObservation:
            return TrickObservation(
                leader_name=trick.leader.name,
                plays=tuple(
                    PlayObservation(
                        player_name=play.player.name,
                        card=play.card,
                    )
                    for play in trick.plays
                ),
                trump=trick.trump,
            )

        return cls(
            perspective_player_name=perspective_player_name,
            players=tuple(
                PlayerObservation(
                    name=player.name,
                    hand_size=len(player.cards),
                    is_self=player.name == perspective_player_name,
                )
                for player in round_state.players
            ),
            teams=tuple(tuple(team) for team in teams),
            own_hand=frozenset(perspective_player.cards),
            current_player_name=round_state.current_player.name,
            trump=round_state.trump,
            current_trick=observe_trick(round_state.current_trick),
            trick_history=tuple(
                observe_trick(trick)
                for trick in round_state.trick_history
            ),
            hidden_card_count=len(round_state.hidden_cards),
            deck_low=round_state.deck.low,
            auction=AuctionObservation.from_state(auction_state),
            match_scores=tuple(match_scores.items()),
            target_score=target_score,
            round_number=round_number,
        )

    @property
    def player_names(self) -> tuple[str, ...]:
        return tuple(player.name for player in self.players)

    @property
    def opponent_hand_sizes(self) -> dict[str, int]:
        return {
            player.name: player.hand_size
            for player in self.players
            if not player.is_self
        }

    @property
    def match_score_map(self) -> dict[str, int]:
        return dict(self.match_scores)

    @property
    def public_cards(self) -> frozenset[Card]:
        return frozenset(
            play.card
            for trick in (*self.trick_history, self.current_trick)
            for play in trick.plays
        )

    def to_legacy_round_state(self) -> RoundState:
        """Build a redacted RoundState for unported fair-information bots."""

        players_by_name: dict[str, Player] = {}
        for player in self.players:
            cards: set[Card] | RedactedCardCollection
            if player.is_self:
                cards = set(self.own_hand)
            else:
                cards = RedactedCardCollection(player.hand_size)
            players_by_name[player.name] = Player(player.name, cards)  # type: ignore[arg-type]

        players = [
            players_by_name[player.name]
            for player in self.players
        ]

        def materialize_trick(trick: TrickObservation) -> TrickState:
            return TrickState(
                leader=players_by_name[trick.leader_name],
                plays=[
                    Play(
                        players_by_name[play.player_name],
                        play.card,
                    )
                    for play in trick.plays
                ],
                players=players,
                trump=trick.trump,
            )

        trick_history = [
            materialize_trick(trick)
            for trick in self.trick_history
        ]
        current_trick = materialize_trick(self.current_trick)
        teams = [
            Team(
                constituents=[
                    players_by_name[player_name]
                    for player_name in team
                ],
                captured_cards=set(),
            )
            for team in self.teams
        ]

        # Captures are public and are needed by feature encoding and search
        # evaluation. Import locally to avoid coupling the observation model to
        # engine initialization.
        try:
            from backend.engine import get_trick_winner
        except ImportError:
            from engine import get_trick_winner
        for trick in trick_history:
            winner = get_trick_winner(trick)
            for play in trick.plays:
                winner.capture(play)

        state = RoundState(
            players=players,
            current_player=players_by_name[self.current_player_name],
            trump=self.trump,
            current_trick=current_trick,
            hidden_cards=RedactedCardCollection(self.hidden_card_count),  # type: ignore[arg-type]
            trick_history=trick_history,
            teams=teams,
            deck=Deck(self.deck_low),
        )
        # A small marker lets migrated bots avoid exact calculations that
        # require unavailable hidden-card identities.
        state._information_redacted = True
        state._hidden_card_count = self.hidden_card_count
        return state
