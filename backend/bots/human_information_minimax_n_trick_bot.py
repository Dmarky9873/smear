from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from random import Random

try:
    from backend.engine import (
        apply_trick_action_for_search,
        get_legal_actions,
        undo_trick_action_for_search,
    )
    from backend.models import Card, Play, RoundState, Team, TrickState
    from .base import BotInformationAccess
    from .omniscient_minimax_n_trick_bot import (
        OmniscientMinimaxNTrickPlayer,
    )
    from .search_eval import (
        choose_rollout_card,
        ensure_captured_plays_synchronized,
    )
except ImportError:
    from engine import (
        apply_trick_action_for_search,
        get_legal_actions,
        undo_trick_action_for_search,
    )
    from models import Card, Play, RoundState, Team, TrickState
    from .base import BotInformationAccess
    from .omniscient_minimax_n_trick_bot import (
        OmniscientMinimaxNTrickPlayer,
    )
    from .search_eval import (
        choose_rollout_card,
        ensure_captured_plays_synchronized,
    )


@dataclass
class _InformationSetSearchContext:
    node_budget: int
    nodes: int = 0
    world_visits: int = 0
    cache_hits: int = 0
    budget_cutoffs: int = 0
    exact_cache: dict[tuple, float] = field(default_factory=dict)


class HumanInformationMinimaxNTrickPlayer(OmniscientMinimaxNTrickPlayer):
    """Bounded root-information-set search over sampled hidden-card worlds."""

    information_access = BotInformationAccess.FAIR_INFORMATION
    DETERMINIZATION_SAMPLES = 12
    MIN_DETERMINIZATION_SAMPLES = 2
    AUCTION_DETERMINIZATION_SAMPLES = 6
    THREE_PLAYER_AUCTION_DETERMINIZATION_SAMPLES = 7
    INFORMATION_SET_NODE_BUDGET_PER_ROOT_ACTION = 4096
    _HIDDEN_SLOT = "__hidden__"

    def _public_visible_cards(
        self,
        round_state: RoundState,
        known_hand: set[Card],
    ) -> set[Card]:
        return (
            set(known_hand)
            | {
                play.card
                for trick in round_state.trick_history
                for play in trick.plays
            }
            | {play.card for play in round_state.current_trick.plays}
        )

    def _determinization_seed_payload(
        self,
        round_state: RoundState,
        known_hand: set[Card],
    ) -> str:
        completed_tricks = ";".join(
            ",".join(f"{play.player.name}:{play.card.code}" for play in trick.plays)
            for trick in round_state.trick_history
        )
        current_trick = ",".join(
            f"{play.player.name}:{play.card.code}"
            for play in round_state.current_trick.plays
        )
        remaining_counts = ",".join(
            f"{player.name}:{len(player.cards)}" for player in round_state.players
        )
        team_signature = ";".join(
            ",".join(player.name for player in team.constituents)
            for team in round_state.teams
        )
        return "|".join(
            [
                self.name,
                ",".join(sorted(card.code for card in known_hand)),
                round_state.current_player.name,
                round_state.current_trick.leader.name,
                str(round_state.trump),
                remaining_counts,
                team_signature,
                completed_tricks,
                current_trick,
            ]
        )

    def _clone_trick(
        self,
        trick: TrickState,
        cloned_players_by_name: dict[str, object],
    ) -> TrickState:
        return TrickState(
            leader=cloned_players_by_name[trick.leader.name],
            plays=[
                Play(cloned_players_by_name[play.player.name], play.card)
                for play in trick.plays
            ],
            players=[
                cloned_players_by_name[player.name] for player in trick.players
            ],
            trump=trick.trump,
        )

    def _infer_void_constraints(
        self,
        round_state: RoundState,
    ) -> tuple[dict[str, set[str]], set[str]]:
        suit_voids = {
            player.name: set()
            for player in round_state.players
            if player.name != self.name
        }
        players_without_joker: set[str] = set()

        for trick in [*round_state.trick_history, round_state.current_trick]:
            if len(trick.plays) < 2:
                continue

            prior_plays: list[Play] = []
            for play in trick.plays:
                if not prior_plays:
                    prior_plays.append(play)
                    continue

                player_name = play.player.name
                if player_name == self.name:
                    prior_plays.append(play)
                    continue

                lead_card = prior_plays[0].card
                if (
                    not lead_card.is_joker
                    and not play.card.is_joker
                    and play.card.suit != lead_card.suit
                    and play.card.suit != trick.trump
                ):
                    suit_voids[player_name].add(lead_card.suit)
                    if lead_card.suit == trick.trump:
                        players_without_joker.add(player_name)

                prior_plays.append(play)

        return suit_voids, players_without_joker

    def _card_allowed_for_player(
        self,
        card: Card,
        player_name: str,
        *,
        suit_voids: dict[str, set[str]],
        players_without_joker: set[str],
    ) -> bool:
        if card.is_joker:
            return player_name not in players_without_joker
        return card.suit not in suit_voids.get(player_name, set())

    def _sample_constrained_unseen_cards(
        self,
        *,
        unseen_cards: list[Card],
        player_hand_sizes: dict[str, int],
        hidden_count: int,
        suit_voids: dict[str, set[str]],
        players_without_joker: set[str],
        rng: Random,
    ) -> tuple[dict[str, set[Card]], set[Card]]:
        recipient_capacities = {
            player_name: hand_size
            for player_name, hand_size in player_hand_sizes.items()
            if hand_size > 0
        }
        if hidden_count > 0:
            recipient_capacities[self._HIDDEN_SLOT] = hidden_count

        base_eligibility: dict[Card, tuple[str, ...]] = {}
        for card in unseen_cards:
            eligible_recipients = [
                recipient
                for recipient in recipient_capacities
                if recipient == self._HIDDEN_SLOT
                or self._card_allowed_for_player(
                    card,
                    recipient,
                    suit_voids=suit_voids,
                    players_without_joker=players_without_joker,
                )
            ]
            if not eligible_recipients:
                raise ValueError(
                    "no legal determinization assignment exists for unseen cards"
                )
            base_eligibility[card] = tuple(eligible_recipients)

        ordered_cards = list(unseen_cards)
        rng.shuffle(ordered_cards)
        ordered_cards.sort(
            key=lambda card: (len(base_eligibility[card]), card.code),
        )

        remaining_capacities = dict(recipient_capacities)
        assignments = {
            recipient: []
            for recipient in recipient_capacities
        }

        def is_feasible(start_index: int) -> bool:
            for recipient, remaining_capacity in remaining_capacities.items():
                if remaining_capacity <= 0:
                    continue
                eligible_remaining = sum(
                    1
                    for card in ordered_cards[start_index:]
                    if recipient in base_eligibility[card]
                )
                if eligible_remaining < remaining_capacity:
                    return False
            return True

        def backtrack(card_index: int) -> bool:
            if card_index == len(ordered_cards):
                return True
            if not is_feasible(card_index):
                return False

            card = ordered_cards[card_index]
            candidate_recipients = [
                recipient
                for recipient in base_eligibility[card]
                if remaining_capacities[recipient] > 0
            ]
            rng.shuffle(candidate_recipients)

            for recipient in candidate_recipients:
                remaining_capacities[recipient] -= 1
                assignments[recipient].append(card)
                if backtrack(card_index + 1):
                    return True
                assignments[recipient].pop()
                remaining_capacities[recipient] += 1

            return False

        if not backtrack(0):
            raise ValueError(
                "could not build a determinized world consistent with public constraints"
            )

        return (
            {
                player_name: set(assignments.get(player_name, []))
                for player_name in player_hand_sizes
            },
            set(assignments.get(self._HIDDEN_SLOT, [])),
        )

    def _build_determinized_states(
        self,
        round_state: RoundState,
        known_hand: set[Card],
    ) -> list[RoundState]:
        deck_cards = round_state.deck.get_copy()
        visible_cards = self._public_visible_cards(round_state, known_hand)
        unseen_cards = [card for card in deck_cards if card not in visible_cards]
        unseen_count = sum(
            len(player.cards)
            for player in round_state.players
            if player.name != self.name
        )
        hidden_count = len(unseen_cards) - unseen_count
        if hidden_count < 0:
            raise ValueError(
                "public state is inconsistent with the deck and remaining card counts"
            )

        suit_voids, players_without_joker = self._infer_void_constraints(round_state)
        seed_bytes = sha256(
            self._determinization_seed_payload(round_state, known_hand).encode("utf-8")
        ).digest()
        base_seed = int.from_bytes(seed_bytes[:8], "big")
        determinizations: list[RoundState] = []
        sample_count = self._determinization_sample_count(
            player_count=len(round_state.players),
        )
        opponent_hand_sizes = {
            player.name: len(player.cards)
            for player in round_state.players
            if player.name != self.name
        }

        for sample_index in range(sample_count):
            rng = Random(base_seed + sample_index)
            sampled_hands, sampled_hidden_cards = self._sample_constrained_unseen_cards(
                unseen_cards=unseen_cards,
                player_hand_sizes=opponent_hand_sizes,
                hidden_count=hidden_count,
                suit_voids=suit_voids,
                players_without_joker=players_without_joker,
                rng=rng,
            )
            cloned_players_by_name = {}

            for player in round_state.players:
                if player.name == self.name:
                    hand = set(known_hand)
                else:
                    hand = sampled_hands[player.name]
                cloned_players_by_name[player.name] = player.__class__(
                    player.name,
                    hand,
                )

            cloned_players = [
                cloned_players_by_name[player.name] for player in round_state.players
            ]
            cloned_current_trick = self._clone_trick(
                round_state.current_trick,
                cloned_players_by_name,
            )
            cloned_trick_history = [
                self._clone_trick(trick, cloned_players_by_name)
                for trick in round_state.trick_history
            ]
            cloned_teams = [
                Team(
                    [
                        cloned_players_by_name[player.name]
                        for player in team.constituents
                    ],
                    set(),
                )
                for team in round_state.teams
            ]

            determinized_state = RoundState(
                players=cloned_players,
                current_player=cloned_players_by_name[
                    round_state.current_player.name
                ],
                trump=round_state.trump,
                current_trick=cloned_current_trick,
                hidden_cards=sampled_hidden_cards,
                trick_history=cloned_trick_history,
                teams=cloned_teams,
                deck=round_state.deck,
            )
            ensure_captured_plays_synchronized(determinized_state)
            determinizations.append(determinized_state)

        return determinizations

    def _determinization_sample_count(self, *, player_count: int | None = None) -> int:
        if player_count == 3:
            if self.depth <= 2:
                return self.DETERMINIZATION_SAMPLES
            if self.depth == 3:
                return max(
                    self.MIN_DETERMINIZATION_SAMPLES,
                    (self.DETERMINIZATION_SAMPLES * 7) // 12,
                )
            if self.depth == 4:
                return max(
                    self.MIN_DETERMINIZATION_SAMPLES,
                    self.DETERMINIZATION_SAMPLES // 3,
                )
            return max(
                self.MIN_DETERMINIZATION_SAMPLES,
                self.DETERMINIZATION_SAMPLES // 5,
            )

        if self.depth <= 2:
            return self.DETERMINIZATION_SAMPLES
        if self.depth == 3:
            return max(
                self.MIN_DETERMINIZATION_SAMPLES,
                self.DETERMINIZATION_SAMPLES // 2,
            )
        if self.depth == 4:
            return max(
                self.MIN_DETERMINIZATION_SAMPLES,
                self.DETERMINIZATION_SAMPLES // 4,
            )
        return self.MIN_DETERMINIZATION_SAMPLES

    def _build_auction_worlds(self, auction_state):
        return self._build_sampled_auction_worlds(
            auction_state,
            sample_count=self._auction_determinization_sample_count(auction_state),
        )

    def _auction_determinization_sample_count(self, auction_state) -> int:
        if len(auction_state.player_names) == 3:
            return self.THREE_PLAYER_AUCTION_DETERMINIZATION_SAMPLES
        return self.AUCTION_DETERMINIZATION_SAMPLES

    def _root_observation_key(self, round_state: RoundState) -> tuple:
        """Return exactly the state facts observable by this bot.

        Determinized opponent hands and hidden-card identities are intentionally
        absent. Worlds with the same key must therefore share one future action
        whenever this bot is the player to act.
        """

        perspective_player = next(
            player
            for player in round_state.players
            if player.name == self.name
        )
        completed_tricks = tuple(
            (
                trick.leader.name,
                tuple(
                    (play.player.name, play.card.code)
                    for play in trick.plays
                ),
            )
            for trick in round_state.trick_history
        )
        current_trick = (
            round_state.current_trick.leader.name,
            tuple(
                (play.player.name, play.card.code)
                for play in round_state.current_trick.plays
            ),
        )
        return (
            round_state.current_player.name,
            round_state.trump or "",
            tuple(player.name for player in round_state.players),
            tuple(
                (player.name, len(player.cards))
                for player in round_state.players
            ),
            tuple(sorted(card.code for card in perspective_player.cards)),
            tuple(
                tuple(player.name for player in team.constituents)
                for team in round_state.teams
            ),
            len(round_state.hidden_cards),
            round_state.deck.low,
            completed_tricks,
            current_trick,
        )

    def _information_set_cache_key(
        self,
        worlds: list[RoundState],
        remaining_tricks: int,
    ) -> tuple:
        return (
            remaining_tricks,
            tuple(
                self._transposition_key(world, remaining_tricks)
                for world in worlds
            ),
        )

    def _average_leaf_utility(
        self,
        worlds: list[RoundState],
        auction_state,
    ) -> float:
        return sum(
            self._leaf_state_utility(world, auction_state)
            for world in worlds
        ) / len(worlds)

    def _allocate_sibling_search_contexts(
        self,
        context: _InformationSetSearchContext,
        sibling_count: int,
    ) -> list[_InformationSetSearchContext]:
        """Give every sibling an identical, isolated share of the node budget.

        Sharing one mutable counter makes an otherwise equivalent branch
        shallower merely because it is visited later. Equal, isolated quotas
        make capped values independent of action and information-set traversal
        order. Any remainder is intentionally left unused rather than assigned
        to an arbitrary sibling.
        """

        if sibling_count <= 0:
            raise ValueError("sibling_count must be positive")
        remaining_budget = max(context.node_budget - context.nodes, 0)
        child_budget = remaining_budget // sibling_count
        cache_snapshot = dict(context.exact_cache)
        return [
            _InformationSetSearchContext(
                node_budget=child_budget,
                exact_cache=dict(cache_snapshot),
            )
            for _ in range(sibling_count)
        ]

    def _merge_sibling_search_contexts(
        self,
        context: _InformationSetSearchContext,
        child_contexts: list[_InformationSetSearchContext],
    ) -> None:
        for child_context in child_contexts:
            context.nodes += child_context.nodes
            context.world_visits += child_context.world_visits
            context.cache_hits += child_context.cache_hits
            context.budget_cutoffs += child_context.budget_cutoffs
            context.exact_cache.update(child_context.exact_cache)

    def _continue_information_set_search(
        self,
        worlds: list[RoundState],
        trick_completed: list[bool],
        remaining_tricks: int,
        auction_state,
        context: _InformationSetSearchContext,
    ) -> tuple[float, bool]:
        completion_groups: dict[bool, list[RoundState]] = {}
        for world, completed in zip(worlds, trick_completed):
            completion_groups.setdefault(completed, []).append(world)

        total_value = 0.0
        exact = True
        ordered_completions = sorted(completion_groups)
        child_contexts = self._allocate_sibling_search_contexts(
            context,
            len(ordered_completions),
        )
        for completed, child_context in zip(
            ordered_completions,
            child_contexts,
        ):
            group = completion_groups[completed]
            group_value, group_exact = self._search_information_set_value(
                group,
                remaining_tricks - 1 if completed else remaining_tricks,
                auction_state,
                child_context,
            )
            total_value += group_value * len(group)
            exact = exact and group_exact
        self._merge_sibling_search_contexts(context, child_contexts)
        return total_value / len(worlds), exact

    def _search_information_set_group(
        self,
        worlds: list[RoundState],
        remaining_tricks: int,
        auction_state,
        context: _InformationSetSearchContext,
    ) -> tuple[float, bool]:
        current_player_name = worlds[0].current_player.name

        if current_player_name == self.name:
            legal_actions = self._ordered_legal_actions(
                worlds[0],
                maximizing=True,
            )
            if not legal_actions:
                return self._average_leaf_utility(worlds, auction_state), True

            best_value = float("-inf")
            all_actions_exact = True
            child_contexts = self._allocate_sibling_search_contexts(
                context,
                len(legal_actions),
            )
            for card, child_context in zip(legal_actions, child_contexts):
                undos = []
                trick_completed = []
                try:
                    for world in worlds:
                        trick_count_before = len(world.trick_history)
                        undos.append(
                            apply_trick_action_for_search(
                                world,
                                Play(world.current_player, card),
                                validate_legal=False,
                            )
                        )
                        trick_completed.append(
                            len(world.trick_history) > trick_count_before
                        )
                    child_value, child_exact = (
                        self._continue_information_set_search(
                            worlds,
                            trick_completed,
                            remaining_tricks,
                            auction_state,
                            child_context,
                        )
                    )
                    best_value = max(best_value, child_value)
                    all_actions_exact = all_actions_exact and child_exact
                finally:
                    for world, undo in reversed(list(zip(worlds, undos))):
                        undo_trick_action_for_search(world, undo)

            self._merge_sibling_search_contexts(context, child_contexts)
            return best_value, all_actions_exact

        undos = []
        trick_completed = []
        try:
            for world in worlds:
                legal_actions = list(get_legal_actions(world))
                if not legal_actions:
                    return self._average_leaf_utility(worlds, auction_state), True
                card = choose_rollout_card(world, legal_actions)
                trick_count_before = len(world.trick_history)
                undos.append(
                    apply_trick_action_for_search(
                        world,
                        Play(world.current_player, card),
                        validate_legal=False,
                    )
                )
                trick_completed.append(
                    len(world.trick_history) > trick_count_before
                )

            return self._continue_information_set_search(
                worlds,
                trick_completed,
                remaining_tricks,
                auction_state,
                context,
            )
        finally:
            for world, undo in reversed(list(zip(worlds, undos))):
                undo_trick_action_for_search(world, undo)

    def _search_information_set_value(
        self,
        worlds: list[RoundState],
        remaining_tricks: int,
        auction_state,
        context: _InformationSetSearchContext,
    ) -> tuple[float, bool]:
        if not worlds:
            raise ValueError("information-set search requires at least one world")

        # A capped search must be a function of the belief support, not of the
        # incidental order in which sampled worlds reached this method.
        worlds = sorted(
            worlds,
            key=lambda world: self._transposition_key(
                world,
                remaining_tricks,
            ),
        )
        cache_key = self._information_set_cache_key(worlds, remaining_tricks)
        cached_value = context.exact_cache.get(cache_key)
        if cached_value is not None:
            context.cache_hits += 1
            return cached_value, True
        context.world_visits += len(worlds)

        if remaining_tricks <= 0 or all(world.is_terminal for world in worlds):
            value = self._average_leaf_utility(worlds, auction_state)
            context.exact_cache[cache_key] = value
            return value, True

        if context.nodes >= context.node_budget:
            context.budget_cutoffs += 1
            return self._average_leaf_utility(worlds, auction_state), False
        context.nodes += 1

        information_sets: dict[tuple, list[RoundState]] = {}
        for world in worlds:
            information_sets.setdefault(
                self._root_observation_key(world),
                [],
            ).append(world)

        total_value = 0.0
        exact = True
        ordered_observation_keys = sorted(information_sets)
        child_contexts = self._allocate_sibling_search_contexts(
            context,
            len(ordered_observation_keys),
        )
        for observation_key, child_context in zip(
            ordered_observation_keys,
            child_contexts,
        ):
            group = information_sets[observation_key]
            group_value, group_exact = self._search_information_set_group(
                group,
                remaining_tricks,
                auction_state,
                child_context,
            )
            total_value += group_value * len(group)
            exact = exact and group_exact
        self._merge_sibling_search_contexts(context, child_contexts)

        value = total_value / len(worlds)
        if exact:
            context.exact_cache[cache_key] = value
        return value, exact

    def score_card_candidates(
        self,
        round_state: RoundState,
        *,
        show_progress: bool = False,
    ) -> list[tuple[Card, float]]:
        if round_state.current_player.name != self.name:
            raise ValueError(
                f"{self.name} cannot score cards for {round_state.current_player.name}"
            )

        known_hand = set(round_state.current_player.cards)
        determinizations = self._build_determinized_states(round_state, known_hand)
        legal_actions = self._ordered_legal_actions(
            round_state,
            maximizing=True,
        )
        opening_suit_override = getattr(self, "_opening_suit_override", None)
        if round_state.trump is None and opening_suit_override is not None:
            suited_actions = [
                card for card in legal_actions if card.suit == opening_suit_override
            ]
            if suited_actions:
                legal_actions = suited_actions
        else:
            self._opening_suit_override = None

        auction_state = self._play_auction_state()
        scored_cards: list[tuple[Card, float]] = []
        self.last_information_set_nodes = 0
        self.last_information_set_world_visits = 0
        self.last_information_set_cache_hits = 0
        self.last_information_set_budget_cutoffs = 0
        self.last_information_set_worlds = len(determinizations)
        action_diagnostics: dict[str, dict[str, int | bool]] = {}
        if show_progress:
            self.begin_progress(
                label=f"Searching {self.depth} tricks ahead over hidden-card worlds",
                total_units=len(legal_actions),
            )

        try:
            for action_index, card in enumerate(legal_actions, start=1):
                context = _InformationSetSearchContext(
                    node_budget=self.INFORMATION_SET_NODE_BUDGET_PER_ROOT_ACTION,
                )
                undos = []
                trick_completed = []
                try:
                    for world in determinizations:
                        trick_count_before = len(world.trick_history)
                        undos.append(
                            apply_trick_action_for_search(
                                world,
                                Play(world.current_player, card),
                                validate_legal=False,
                            )
                        )
                        trick_completed.append(
                            len(world.trick_history) > trick_count_before
                        )
                    score, _ = self._continue_information_set_search(
                        determinizations,
                        trick_completed,
                        self.depth,
                        auction_state,
                        context,
                    )
                finally:
                    for world, undo in reversed(
                        list(zip(determinizations, undos))
                    ):
                        undo_trick_action_for_search(world, undo)

                scored_cards.append((card, score))
                self.last_information_set_nodes += context.nodes
                self.last_information_set_world_visits += context.world_visits
                self.last_information_set_cache_hits += context.cache_hits
                self.last_information_set_budget_cutoffs += (
                    context.budget_cutoffs
                )
                action_diagnostics[card.code] = {
                    "nodes": context.nodes,
                    "world_visits": context.world_visits,
                    "cache_hits": context.cache_hits,
                    "budget_cutoffs": context.budget_cutoffs,
                    "node_cap_reached": context.budget_cutoffs > 0,
                }
                if show_progress:
                    self.update_progress(
                        completed_units=action_index,
                        detail=(
                            f"Evaluated {card.code} across "
                            f"{len(determinizations)} worlds"
                        ),
                    )
        finally:
            if show_progress:
                self.clear_progress()

        self.last_information_set_diagnostics = {
            "sample_count": len(determinizations),
            "nodes": self.last_information_set_nodes,
            "world_visits": self.last_information_set_world_visits,
            "cache_hits": self.last_information_set_cache_hits,
            "budget_cutoffs": self.last_information_set_budget_cutoffs,
            "node_cap_reached": self.last_information_set_budget_cutoffs > 0,
            "actions": action_diagnostics,
        }
        return scored_cards

    def choose_card(self, round_state: RoundState) -> Card:
        scored_cards = self.score_card_candidates(
            round_state,
            show_progress=True,
        )
        return self.select_best_scored_card(scored_cards)


MinimaxNTrickPlayer = HumanInformationMinimaxNTrickPlayer
