import type {
  AuctionEvent,
  BotProgress,
  Card,
  GamePhase,
  Score,
  TrickState,
} from "@smear/web-core";

export type GameTablePattern =
  | "dots"
  | "stripes"
  | "checks"
  | "waves"
  | "solid";

/**
 * A visual identity always has a readable label and icon in addition to color.
 * Adapters may omit the decorative values and let the table choose stable
 * fallbacks from `key`.
 */
export type GameTableIdentity = {
  key: string;
  label: string;
  color?: string;
  pattern?: GameTablePattern;
  icon?: string;
};

export type GameTableSeat = {
  id: string;
  index: number;
  name: string;
  controllerLabel: string;
  cardCount: number;
  capturedCount: number;
  capturedCards: Card[];
  team?: GameTableIdentity | null;
  isDealer: boolean;
  isCurrentBidder: boolean;
  isHighBidder: boolean;
  isCurrentTurn: boolean;
  currentBid?: number | null;
};

export type GameTableViewerIdentity = {
  seatId: string | null;
  displayName: string;
  isSpectator?: boolean;
};

export type GameTableScoreEntry = {
  id: string;
  name: string;
  points: number;
  identity?: GameTableIdentity | null;
};

export type GameTableAuction = {
  currentHighBid: number | null;
  highestBidderName: string | null;
  history: AuctionEvent[];
};

export type GameTableHand = {
  ownerSeatId: string | null;
  ownerName: string;
  cards: Card[];
  isActive: boolean;
  label?: string;
  disabledReason?: string;
  illegalCardReasons?: Record<string, string>;
};

export type GameTableLegalActions = {
  bids: number[];
  canPass: boolean;
  playableCardCodes: string[];
  canAdvanceTrick: boolean;
  canStartNextRound: boolean;
  canStartNewGame: boolean;
};

export type GameTableCelebration = {
  kind: "trick" | "match";
  message: string;
};

export type GameTableViewModel = {
  seats: GameTableSeat[];
  viewer: GameTableViewerIdentity;
  phase: GamePhase;
  roundNumber: number;
  targetScore: number;
  scores: GameTableScoreEntry[];
  winnerNames: string[];
  trump: string | null;
  status: string;
  announcement?: string;
  auction: GameTableAuction;
  visibleTrick: TrickState | null;
  completedTricks: TrickState[];
  hand: GameTableHand | null;
  legalActions: GameTableLegalActions;
  botProgress: BotProgress | null;
  scoringResult: Score | null;
  celebration?: GameTableCelebration | null;
  isBusy: boolean;
};

export type GameTableActionResult = void | Promise<void>;

export type GameTableHandlers = {
  onBid?: (amount: number) => GameTableActionResult;
  onPass?: () => GameTableActionResult;
  onPlayCard?: (cardCode: string) => GameTableActionResult;
  onAdvanceTrick?: () => GameTableActionResult;
  onNextRound?: () => GameTableActionResult;
  onNewGame?: () => GameTableActionResult;
  onOpenSetup?: () => GameTableActionResult;
  onExitToMenu?: () => GameTableActionResult;
};

export type TrumpPresentation = {
  name: string;
  icon: string;
  isRed: boolean;
};

const TRUMP_PRESENTATIONS: Record<string, TrumpPresentation> = {
  C: { name: "Clubs", icon: "♣", isRed: false },
  CLUB: { name: "Clubs", icon: "♣", isRed: false },
  CLUBS: { name: "Clubs", icon: "♣", isRed: false },
  D: { name: "Diamonds", icon: "♦", isRed: true },
  DIAMOND: { name: "Diamonds", icon: "♦", isRed: true },
  DIAMONDS: { name: "Diamonds", icon: "♦", isRed: true },
  H: { name: "Hearts", icon: "♥", isRed: true },
  HEART: { name: "Hearts", icon: "♥", isRed: true },
  HEARTS: { name: "Hearts", icon: "♥", isRed: true },
  S: { name: "Spades", icon: "♠", isRed: false },
  SPADE: { name: "Spades", icon: "♠", isRed: false },
  SPADES: { name: "Spades", icon: "♠", isRed: false },
};

export function getTrumpPresentation(trump: string | null): TrumpPresentation {
  if (!trump) {
    return { name: "Not set", icon: "♣♦♥♠", isRed: false };
  }

  return (
    TRUMP_PRESENTATIONS[trump.trim().toUpperCase()] ?? {
      name: trump,
      icon: "★",
      isRed: false,
    }
  );
}

/**
 * The first rendered seat occupies the bottom/table-home position. Sorting by
 * seat index first keeps the clockwise order deterministic for bot and lobby
 * adapters alike.
 */
export function orderSeatsAroundViewer(
  seats: GameTableSeat[],
  viewerSeatId: string | null,
): GameTableSeat[] {
  const ordered = [...seats].sort((left, right) => left.index - right.index);
  const viewerIndex = viewerSeatId
    ? ordered.findIndex((seat) => seat.id === viewerSeatId)
    : -1;

  if (viewerIndex <= 0) {
    return ordered;
  }

  return [...ordered.slice(viewerIndex), ...ordered.slice(0, viewerIndex)];
}
