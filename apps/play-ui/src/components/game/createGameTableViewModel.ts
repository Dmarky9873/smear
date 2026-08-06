import {
  buildDisplayCapturedByPlayer,
  sortCardsHighToLow,
  type BotProgress,
  type Card,
  type GameState,
  type Score,
  type TrickState,
} from "@smear/web-core";

import type {
  GameTableIdentity,
  GameTablePattern,
  GameTableViewModel,
} from "./GameTableViewModel";

const TEAM_PALETTE: Array<{
  color: string;
  icon: string;
  pattern: GameTablePattern;
}> = [
  { color: "#F47C6C", icon: "●", pattern: "dots" },
  { color: "#78BCE8", icon: "▲", pattern: "stripes" },
  { color: "#F6C84C", icon: "◆", pattern: "checks" },
  { color: "#B19ADE", icon: "✦", pattern: "waves" },
  { color: "#70C7A8", icon: "■", pattern: "dots" },
  { color: "#F0A85B", icon: "♥", pattern: "stripes" },
  { color: "#E994B8", icon: "★", pattern: "checks" },
  { color: "#8EA4E6", icon: "⬟", pattern: "waves" },
];

export type CreateGameTableViewModelOptions = {
  state: GameState;
  score: Score | null;
  viewerName: string;
  status: string;
  bidAmounts: number[];
  canPass: boolean;
  playableCardCodes: string[];
  handOwnerName?: string | null;
  handCards?: Card[];
  handIsActive: boolean;
  handDisabledReason?: string;
  canAdvanceTrick?: boolean;
  revealedTrick?: TrickState | null;
  botProgress?: BotProgress | null;
  botThinkingName?: string | null;
  isBusy?: boolean;
};

function createIdentity(
  index: number,
  label: string,
  key: string,
): GameTableIdentity {
  const palette = TEAM_PALETTE[index % TEAM_PALETTE.length];
  return {
    key,
    label,
    color: palette.color,
    icon: palette.icon,
    pattern: palette.pattern,
  };
}

function createThinkingProgress(
  botProgress: BotProgress | null | undefined,
  botThinkingName: string | null | undefined,
): BotProgress | null {
  if (botProgress?.active) {
    return botProgress;
  }
  if (!botThinkingName) {
    return null;
  }
  return {
    active: true,
    player_name: botThinkingName,
    label: "Thinking",
    detail: "Looking over the cards…",
    completed_units: null,
    total_units: null,
    percent_complete: null,
  };
}

export function createGameTableViewModel({
  state,
  score,
  viewerName,
  status,
  bidAmounts,
  canPass,
  playableCardCodes,
  handOwnerName,
  handCards,
  handIsActive,
  handDisabledReason,
  canAdvanceTrick = false,
  revealedTrick = null,
  botProgress = null,
  botThinkingName = null,
  isBusy = false,
}: CreateGameTableViewModelOptions): GameTableViewModel {
  const capturedByPlayer = buildDisplayCapturedByPlayer(state.round);
  const identityByPlayer = new Map<string, GameTableIdentity>();

  state.round.teams.forEach((team, index) => {
    const label = team.constituents.join(" / ");
    const identity = createIdentity(index, label, `team-${index}-${label}`);
    team.constituents.forEach((playerName) => {
      identityByPlayer.set(playerName, identity);
    });
  });

  state.round.players.forEach((player, index) => {
    if (!identityByPlayer.has(player.name)) {
      identityByPlayer.set(
        player.name,
        createIdentity(index, player.name, `player-${index}-${player.name}`),
      );
    }
  });

  const scores = state.match.scores.map((entry, index) => {
    const matchingTeam = state.round.teams.findIndex(
      (team) => team.constituents.join(" / ") === entry.name,
    );
    const identity =
      matchingTeam >= 0
        ? createIdentity(matchingTeam, entry.name, `score-team-${matchingTeam}`)
        : createIdentity(index, entry.name, `score-${index}-${entry.name}`);
    return {
      id: `${index}-${entry.name}`,
      name: entry.name,
      points: entry.points,
      identity,
    };
  });

  const requestedOwner = handOwnerName
    ? state.round.players.find((player) => player.name === handOwnerName) ?? null
    : null;
  const viewerPlayer =
    state.round.players.find((player) => player.name === viewerName) ?? null;
  const owner =
    requestedOwner ??
    (viewerPlayer && !viewerPlayer.bot_id ? viewerPlayer : null);
  const viewerSeatIndex = viewerPlayer
    ? state.round.players.indexOf(viewerPlayer)
    : -1;
  const ownerSeatIndex = owner ? state.round.players.indexOf(owner) : -1;
  const currentActorName =
    state.phase === "auction"
      ? state.auction.current_bidder_name
      : state.phase === "play"
        ? state.round.current_player_name
        : null;
  const requestedOwnerIsCurrentActor = Boolean(
    requestedOwner &&
      requestedOwner.name === currentActorName &&
      handIsActive,
  );
  const viewerIsCurrentActor = viewerName === currentActorName;
  const canUseAuctionActions =
    state.phase === "auction" &&
    (viewerIsCurrentActor || requestedOwnerIsCurrentActor);
  const handCanPlay =
    state.phase === "play" &&
    Boolean(owner && owner.name === currentActorName && handIsActive);
  const resolvedHandCards = owner
    ? requestedOwner === owner && handCards
      ? handCards
      : sortCardsHighToLow(owner.cards)
    : [];
  const resolvedHandDisabledReason =
    state.phase === "auction"
      ? canUseAuctionActions
        ? "Choose a bid. Cards are played after the auction."
        : `Waiting for ${state.auction.current_bidder_name || "the next bidder"}.`
      : handDisabledReason;
  const visibleTrick =
    state.round.current_trick.plays.length > 0
      ? state.round.current_trick
      : (revealedTrick ?? state.round.current_trick);
  const latestTrick =
    state.round.trick_history[state.round.trick_history.length - 1] ??
    revealedTrick;

  return {
    seats: state.round.players.map((player, index) => {
      const captured = capturedByPlayer[player.name] ?? {
        cards: player.captured_cards,
        count: player.captured_count,
      };
      return {
        id: `${index}-${player.name}`,
        index,
        name: player.name,
        controllerLabel: player.bot_label ?? "Human",
        cardCount: player.card_count,
        capturedCount: captured.count,
        capturedCards: captured.cards,
        team: identityByPlayer.get(player.name) ?? null,
        isDealer: state.auction.dealer_name === player.name,
        isCurrentBidder:
          state.phase === "auction" &&
          state.auction.current_bidder_name === player.name,
        isHighBidder: state.auction.highest_bidder_name === player.name,
        isCurrentTurn: currentActorName === player.name,
        currentBid:
          state.auction.highest_bidder_name === player.name
            ? state.auction.current_high_bid
            : null,
      };
    }),
    viewer: {
      seatId: viewerSeatIndex >= 0 ? `${viewerSeatIndex}-${viewerName}` : null,
      displayName: viewerName,
      isSpectator: viewerSeatIndex < 0,
    },
    phase: state.phase,
    roundNumber: state.match.round_number,
    targetScore: state.match.target_score,
    scores,
    winnerNames: state.match.winner_names,
    trump: state.round.trump,
    status,
    announcement: status,
    auction: {
      currentHighBid: state.auction.current_high_bid,
      highestBidderName: state.auction.highest_bidder_name,
      history: state.auction.bid_history,
    },
    visibleTrick,
    completedTricks: state.round.trick_history,
    hand: owner
      ? {
          ownerSeatId: `${ownerSeatIndex}-${owner.name}`,
          ownerName: owner.name,
          cards: resolvedHandCards,
          isActive: handCanPlay,
          label: owner.name === viewerName ? "Your hand" : `${owner.name}’s hand`,
          disabledReason: resolvedHandDisabledReason,
        }
      : null,
    legalActions: {
      bids: canUseAuctionActions ? bidAmounts : [],
      canPass: canUseAuctionActions && canPass,
      playableCardCodes: handCanPlay ? playableCardCodes : [],
      canAdvanceTrick,
      canStartNextRound:
        state.phase === "round_complete" && !state.match.is_complete,
      canStartNewGame: state.phase === "match_complete",
    },
    botProgress: createThinkingProgress(botProgress, botThinkingName),
    scoringResult: score,
    celebration:
      state.phase === "match_complete"
        ? {
            kind: "match",
            message: `${state.match.winner_names.join(" & ") || "The table"} wins the match!`,
          }
        : canAdvanceTrick && latestTrick?.winner_name
          ? {
              kind: "trick",
              message: `${latestTrick.winner_name} takes the trick`,
            }
          : null,
    isBusy,
  };
}
