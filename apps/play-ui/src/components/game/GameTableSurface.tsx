import { PlayingCard } from "../PlayingCard";
import { useId, useMemo, type CSSProperties } from "react";

import {
  type Card,
  type ScoreAward,
  type ScoreResult,
} from "@smear/web-core";

import "./GameTableSurface.css";

import {
  getTrumpPresentation,
  orderSeatsAroundViewer,
  type GameTableHandlers,
  type GameTableIdentity,
  type GameTablePattern,
  type GameTableSeat,
  type GameTableViewModel,
} from "./GameTableViewModel";

type GameTableSurfaceProps = {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
  className?: string;
  ariaLabel?: string;
};

type SeatPoint = { x: number; y: number };

type GameTableStyle = CSSProperties & {
  "--gt-seat-x"?: string;
  "--gt-seat-y"?: string;
  "--gt-team-color"?: string;
  "--gt-progress"?: string;
  "--gt-delay"?: string;
};

const BID_OPTIONS = [1, 2, 3, 4, 5, 6] as const;
const FALLBACK_COLORS = [
  "#F6C84C",
  "#78BCE8",
  "#F47C6C",
  "#B19ADE",
  "#BFE4D1",
  "#F0A85B",
  "#7FC9B0",
  "#E994B8",
];
const FALLBACK_PATTERNS: GameTablePattern[] = [
  "dots",
  "stripes",
  "checks",
  "waves",
];
const FALLBACK_ICONS = ["●", "▲", "◆", "✦", "■", "♥", "★", "⬟"];

/** Viewer/home is slot zero. The remaining seats continue clockwise. */
const SEAT_LAYOUTS: Record<number, SeatPoint[]> = {
  3: [
    { x: 50, y: 85 },
    { x: 16, y: 28 },
    { x: 84, y: 28 },
  ],
  4: [
    { x: 50, y: 86 },
    { x: 13, y: 50 },
    { x: 50, y: 15 },
    { x: 87, y: 50 },
  ],
  5: [
    { x: 50, y: 86 },
    { x: 13, y: 64 },
    { x: 26, y: 17 },
    { x: 74, y: 17 },
    { x: 87, y: 64 },
  ],
  6: [
    { x: 50, y: 86 },
    { x: 16, y: 70 },
    { x: 16, y: 29 },
    { x: 50, y: 15 },
    { x: 84, y: 29 },
    { x: 84, y: 70 },
  ],
  7: [
    { x: 50, y: 86 },
    { x: 18, y: 72 },
    { x: 13, y: 38 },
    { x: 31, y: 16 },
    { x: 69, y: 16 },
    { x: 87, y: 38 },
    { x: 82, y: 72 },
  ],
  8: [
    { x: 50, y: 86 },
    { x: 18, y: 73 },
    { x: 13, y: 43 },
    { x: 26, y: 17 },
    { x: 50, y: 14 },
    { x: 74, y: 17 },
    { x: 87, y: 43 },
    { x: 82, y: 73 },
  ],
};

function hashKey(value: string): number {
  let hash = 0;
  for (const character of value) {
    hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  }
  return hash;
}

function resolveIdentity(
  identity: GameTableIdentity | null | undefined,
  fallbackIndex: number,
): Required<GameTableIdentity> {
  const stableIndex = identity ? hashKey(identity.key) : fallbackIndex;
  return {
    key: identity?.key ?? `seat-${fallbackIndex}`,
    label: identity?.label ?? `Seat ${fallbackIndex + 1}`,
    color:
      identity?.color ?? FALLBACK_COLORS[stableIndex % FALLBACK_COLORS.length],
    pattern:
      identity?.pattern ??
      FALLBACK_PATTERNS[stableIndex % FALLBACK_PATTERNS.length],
    icon: identity?.icon ?? FALLBACK_ICONS[stableIndex % FALLBACK_ICONS.length],
  };
}

function getInitial(name: string): string {
  return name.trim().charAt(0).toUpperCase() || "?";
}

function isTrumpCard(card: Card, trump: string | null): boolean {
  return Boolean(!card.is_joker && trump && card.suit === trump);
}

function getCardName(card: Card): string {
  if (card.is_joker) {
    return card.code === "J2" ? "Joker 2" : "Joker 1";
  }

  const ranks: Record<string, string> = {
    A: "Ace",
    K: "King",
    Q: "Queen",
    J: "Jack",
    "10": "Ten",
    "9": "Nine",
    "8": "Eight",
    "7": "Seven",
    "6": "Six",
    "5": "Five",
    "4": "Four",
    "3": "Three",
    "2": "Two",
  };
  const suits: Record<string, string> = {
    C: "Clubs",
    D: "Diamonds",
    H: "Hearts",
    S: "Spades",
  };
  return `${ranks[card.rank ?? ""] ?? card.rank ?? "Card"} of ${
    suits[card.suit ?? ""] ?? card.suit ?? "unknown suit"
  }`;
}

function getSeatLayout(seatCount: number): SeatPoint[] {
  const explicitLayout = SEAT_LAYOUTS[seatCount];
  if (explicitLayout) {
    return explicitLayout;
  }

  return Array.from({ length: seatCount }, (_, index) => {
    const angle = Math.PI / 2 + (index * Math.PI * 2) / seatCount;
    return {
      x: 50 - Math.cos(angle) * 37,
      y: 50 + Math.sin(angle) * 36,
    };
  });
}

function describeAward(award: ScoreAward): string {
  return (
    award.unit_name ??
    award.tied_unit_names?.join(" & ") ??
    award.reason ??
    "Not awarded"
  );
}

function getJokerAwardText(results: ScoreResult[]): string {
  const winners = results
    .filter((result) => result.joker_count > 0)
    .map((result) => `${result.name} (${result.joker_count})`);
  return winners.length > 0 ? winners.join(", ") : "None captured";
}

function SeatToken({
  seat,
  point,
  slot,
  isViewer,
}: {
  seat: GameTableSeat;
  point: SeatPoint;
  slot: number;
  isViewer: boolean;
}) {
  const identity = resolveIdentity(seat.team, seat.index);
  const style: GameTableStyle = {
    "--gt-seat-x": `${point.x}%`,
    "--gt-seat-y": `${point.y}%`,
    "--gt-team-color": identity.color,
  };

  return (
    <article
      className={[
        "game-table-seat",
        seat.isCurrentTurn ? "game-table-seat--turn" : "",
        isViewer ? "game-table-seat--viewer" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      data-pattern={identity.pattern}
      data-slot={slot}
      style={style}
      aria-label={`${seat.name}, ${seat.controllerLabel}, ${seat.cardCount} cards, ${seat.capturedCount} captured${
        seat.isCurrentTurn ? ", current turn" : ""
      }`}
      aria-current={seat.isCurrentTurn ? "true" : undefined}
    >
      <div className="game-table-seat__token" aria-hidden="true">
        <span>{getInitial(seat.name)}</span>
      </div>
      <div className="game-table-seat__copy">
        <strong title={seat.name}>
          {isViewer && seat.name !== "You" ? `${seat.name} (you)` : seat.name}
        </strong>
        <span title={seat.controllerLabel}>{seat.controllerLabel}</span>
        <span className="game-table-seat__counts">
          <span title="Cards in hand" aria-label={`${seat.cardCount} cards`}>
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <rect x="5" y="3" width="8" height="11" rx="1" />
              <path d="M2 11V2a1 1 0 0 1 1-1h7" />
            </svg>
            {seat.cardCount}
          </span>
          <span title="Cards captured" aria-label={`${seat.capturedCount} captured cards`}>
            <svg viewBox="0 0 16 16" aria-hidden="true">
              <path d="m2 8 4 4 8-9" />
            </svg>
            {seat.capturedCount}
          </span>
        </span>
      </div>
      <div
        className="game-table-seat__badges"
        role="group"
        aria-label="Table roles"
      >
        {seat.isDealer ? (
          <span className="game-table-seat__badge" title="Dealer">
            D
          </span>
        ) : null}
        {seat.isCurrentBidder ? (
          <span className="game-table-seat__badge game-table-seat__badge--bidder">
            Bidding
          </span>
        ) : null}
        {seat.isHighBidder ? (
          <span className="game-table-seat__badge game-table-seat__badge--high">
            Bid {seat.currentBid ?? "high"}
          </span>
        ) : null}
      </div>
      <span className="game-table-seat__team" title={identity.label}>
        <span aria-hidden="true">{identity.icon}</span>
        <span className="game-table-sr-only">{identity.label}</span>
      </span>
    </article>
  );
}

function TrickCenter({ model }: { model: GameTableViewModel }) {
  const trick = model.visibleTrick;
  const isSettled = Boolean(trick?.is_terminal || trick?.winner_name);

  if (model.phase === "auction") {
    return (
      <section className="game-table-trick" aria-label="Auction">
        <div className="game-table-trick__auction">
          <span aria-hidden="true">♣ ♦ ♥ ♠</span>
          <strong>
            {model.auction.currentHighBid === null
              ? "Smear"
              : `High bid ${model.auction.currentHighBid}`}
          </strong>
          <p>{model.auction.highestBidderName ?? "The winning bidder leads."}</p>
        </div>
      </section>
    );
  }

  return (
    <section
      className={[
        "game-table-trick",
        isSettled ? "game-table-trick--settled" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      aria-label="Cards in the current trick"
    >
      <div className="game-table-trick__heading">
        <strong>{trick?.leader_name ? `Led by ${trick.leader_name}` : "Current trick"}</strong>
      </div>
      {trick && trick.plays.length > 0 ? (
        <div className="game-table-trick__plays">
          {trick.plays.map((play, index) => (
            <div
              className="game-table-trick__play"
              key={`${play.player_name}-${play.card.code}-${index}`}
              style={{ "--gt-delay": `${index * 45}ms` } as GameTableStyle}
            >
              <span>{play.player_name}</span>
              <PlayingCard
                card={play.card}
                compact
                isTrump={isTrumpCard(play.card, model.trump)}
              />
            </div>
          ))}
        </div>
      ) : (
        <div className="game-table-trick__empty" aria-live="polite">
          Waiting for the lead card.
        </div>
      )}
      {trick?.winner_name ? (
        <div className="game-table-trick__winner">
          <span aria-hidden="true">✦</span> {trick.winner_name} takes the trick
        </div>
      ) : null}
    </section>
  );
}

function BotThinking({ model }: { model: GameTableViewModel }) {
  const progress = model.botProgress;
  if (!progress?.active) {
    return null;
  }

  const percent = Math.max(0, Math.min(100, progress.percent_complete ?? 0));
  const botName = progress.player_name ?? "Your tablemate";

  return (
    <section className="game-table-thinking" aria-live="polite">
      <div className="game-table-thinking__title">
        <span className="game-table-thinking__dots" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
        <strong>{botName} is thinking</strong>
      </div>
      <p>{progress.detail ?? "Looking over the cards…"}</p>
      {progress.percent_complete !== null ? (
        <div
          className="game-table-thinking__track"
          role="progressbar"
          aria-label={`${botName} thinking progress`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <span style={{ "--gt-progress": `${percent}%` } as GameTableStyle} />
        </div>
      ) : null}
    </section>
  );
}

function AuctionRail({
  model,
  handlers,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
}) {
  const legalBids = new Set(model.legalActions.bids);
  const recentHistory = model.auction.history.slice(-8);

  return (
    <>
      <div className="game-table-action-rail__heading">
        <span className="game-table-eyebrow">Auction</span>
        <h2>
          {legalBids.size || model.legalActions.canPass
            ? "Make your bid"
            : "Watch the table"}
        </h2>
      </div>
      <div className="game-table-bids" aria-label="Bid choices">
        {BID_OPTIONS.map((amount) => {
          const isLegal = legalBids.has(amount);
          return (
            <button
              type="button"
              key={amount}
              className="game-table-button game-table-button--bid"
              disabled={model.isBusy || !isLegal || !handlers.onBid}
              title={isLegal ? `Bid ${amount}` : `Bid ${amount} is not legal now`}
              aria-label={isLegal ? `Bid ${amount}` : `Bid ${amount}, unavailable`}
              aria-pressed={model.auction.currentHighBid === amount}
              onClick={() => {
                void handlers.onBid?.(amount);
              }}
            >
              {amount}
            </button>
          );
        })}
        <button
          type="button"
          className="game-table-button game-table-button--pass"
          disabled={model.isBusy || !model.legalActions.canPass || !handlers.onPass}
          title={
            model.legalActions.canPass
              ? "Pass this auction"
              : "Passing is not legal now"
          }
          onClick={() => {
            void handlers.onPass?.();
          }}
        >
          Pass
        </button>
      </div>
      {recentHistory.length > 0 && (
        <div className="game-table-auction-history">
          <ol aria-label="Auction history">
            {recentHistory.map((event, index) => (
              <li key={`${event.bidder_name}-${event.action}-${event.amount}-${index}`}>
                <span>{event.bidder_name}</span>
                <strong>{event.action === "pass" ? "Pass" : event.amount}</strong>
              </li>
            ))}
          </ol>
        </div>
      )}
    </>
  );
}

function PlayRail({
  model,
  handlers,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
}) {
  const recentTrick =
    model.completedTricks[model.completedTricks.length - 1] ?? null;
  const showAdvance = model.legalActions.canAdvanceTrick;

  return (
    <>
      <div className="game-table-action-rail__heading">
        <span className="game-table-eyebrow">
          {model.hand?.isActive ? "Your turn" : "Card play"}
        </span>
        <h2>
          {showAdvance
            ? "Next trick"
            : model.hand?.isActive
              ? "Play a card"
              : "Watch the table"}
        </h2>
        <p>
          {showAdvance
            ? "Continue when you’re ready."
            : model.hand?.isActive
              ? "Choose a highlighted card from your hand."
              : model.status}
        </p>
      </div>
      {showAdvance ? (
        <button
          type="button"
          className="game-table-button game-table-button--primary"
          disabled={model.isBusy || !handlers.onAdvanceTrick}
          onClick={() => {
            void handlers.onAdvanceTrick?.();
          }}
        >
          Continue
        </button>
      ) : null}
      {recentTrick?.winner_name && !showAdvance ? (
        <div className="game-table-recent-result" aria-label="Most recent trick">
          <span>Last trick</span>
          <strong>✦ {recentTrick.winner_name}</strong>
          <small>{recentTrick.plays.length} cards captured</small>
        </div>
      ) : null}
    </>
  );
}

function CompletionRail({
  model,
  handlers,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
}) {
  const isMatch = model.phase === "match_complete";
  const canContinue = isMatch
    ? model.legalActions.canStartNewGame
    : model.legalActions.canStartNextRound;
  const handler = isMatch ? handlers.onNewGame : handlers.onNextRound;

  return (
    <>
      <div className="game-table-action-rail__heading">
        <span className="game-table-eyebrow">
          {isMatch ? "Match complete" : "Round complete"}
        </span>
        <h2>{isMatch ? "What a match!" : "Ready for another?"}</h2>
        <p>{model.status}</p>
      </div>
      <button
        type="button"
        className="game-table-button game-table-button--primary"
        disabled={model.isBusy || !canContinue || !handler}
        onClick={() => {
          void handler?.();
        }}
      >
        {isMatch ? "New game" : "Next round"}
      </button>
    </>
  );
}

function ActionRail({
  model,
  handlers,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
}) {
  return (
    <aside className="game-table-action-rail" aria-label="Game actions">
      <BotThinking model={model} />
      {model.phase === "auction" ? (
        <AuctionRail model={model} handlers={handlers} />
      ) : model.phase === "play" ? (
        <PlayRail model={model} handlers={handlers} />
      ) : (
        <CompletionRail model={model} handlers={handlers} />
      )}
    </aside>
  );
}

function PlayerHand({
  model,
  handlers,
  surfaceId,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
  surfaceId: string;
}) {
  const hand = model.hand;
  const legalCards = new Set(model.legalActions.playableCardCodes);

  if (!hand || hand.cards.length === 0) {
    return (
      <section className="game-table-hand game-table-hand--empty" aria-label="Your hand">
        <span>Hand</span>
        <strong>No cards to show</strong>
      </section>
    );
  }

  return (
    <section
      className="game-table-hand"
      aria-labelledby={`${surfaceId}-hand-title`}
      data-active={hand.isActive}
    >
      <div className="game-table-hand__heading">
        <h2 id={`${surfaceId}-hand-title`}>{hand.label ?? "Your hand"}</h2>
        <p aria-live="polite">
          {hand.isActive
            ? "Only highlighted cards can be played."
            : hand.disabledReason ?? "Wait for your turn."}
        </p>
      </div>
      <div className="game-table-hand__cards">
        {hand.cards.map((card, index) => {
          const isLegal =
            model.phase === "play" && hand.isActive && legalCards.has(card.code);
          const reasonId = `${surfaceId}-card-reason-${index}`;
          const illegalReason =
            hand.illegalCardReasons?.[card.code] ??
            hand.disabledReason ??
            (hand.isActive
              ? "This card does not follow the current legal-play rules."
              : "Wait for your turn before playing this card.");

          if (isLegal) {
            return (
              <div
                className="game-table-hand__card game-table-hand__card--legal"
                key={`${card.code}-${index}`}
              >
                <PlayingCard
                  card={card}
                  isTrump={isTrumpCard(card, model.trump)}
                  disabled={model.isBusy}
                  onClick={
                    handlers.onPlayCard
                      ? () => {
                          void handlers.onPlayCard?.(card.code);
                        }
                      : undefined
                  }
                />
                <span className="game-table-sr-only">Legal card</span>
              </div>
            );
          }

          return (
            <div
              className="game-table-hand__card game-table-hand__card--illegal"
              key={`${card.code}-${index}`}
              role="group"
              tabIndex={0}
              aria-disabled="true"
              aria-label={`${getCardName(card)}, unavailable`}
              aria-describedby={reasonId}
            >
              <PlayingCard
                card={card}
                isTrump={isTrumpCard(card, model.trump)}
                disabled
              />
              {hand.isActive ? (
                <span className="game-table-hand__lock" aria-hidden="true">×</span>
              ) : null}
              <span className="game-table-sr-only" id={reasonId}>
                {illegalReason}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function HistorySurface({
  model,
  surfaceId,
}: {
  model: GameTableViewModel;
  surfaceId: string;
}) {
  const recentTrick =
    model.completedTricks[model.completedTricks.length - 1] ?? null;
  const reversedTricks = [...model.completedTricks].reverse();
  const hasCapturedCards = model.seats.some((seat) => seat.capturedCount > 0);

  if (!recentTrick && !hasCapturedCards) {
    return null;
  }

  return (
    <details className="game-table-history">
      <summary>
        <span>
          <strong>Table history</strong>
          {recentTrick?.winner_name
            ? ` · Last trick: ${recentTrick.winner_name}`
            : " · Captured cards"}
        </span>
        <span>{model.completedTricks.length} completed</span>
      </summary>
      <div className="game-table-history__content">
        {reversedTricks.length > 0 ? (
          <section aria-labelledby={`${surfaceId}-tricks-heading`}>
            <h3 id={`${surfaceId}-tricks-heading`}>Completed tricks</h3>
            <ol className="game-table-history__tricks">
              {reversedTricks.map((trick, trickIndex) => (
                <li
                  key={`${trick.leader_name}-${trick.winner_name}-${trickIndex}`}
                  className="game-table-history__trick"
                >
                  <div>
                    <span>Led by {trick.leader_name}</span>
                    <strong>{trick.winner_name ?? "Unresolved"}</strong>
                  </div>
                  <div className="game-table-history__cards">
                    {trick.plays.map((play, playIndex) => (
                      <div key={`${play.player_name}-${play.card.code}-${playIndex}`}>
                        <span>{play.player_name}</span>
                        <PlayingCard
                          card={play.card}
                          compact
                          isTrump={isTrumpCard(play.card, model.trump)}
                        />
                      </div>
                    ))}
                  </div>
                </li>
              ))}
            </ol>
          </section>
        ) : null}
        {hasCapturedCards ? (
          <section aria-labelledby={`${surfaceId}-captured-heading`}>
            <h3 id={`${surfaceId}-captured-heading`}>Captured cards</h3>
            <div className="game-table-history__captured">
              {model.seats.map((seat) => (
                <article key={seat.id}>
                  <div>
                    <strong>{seat.name}</strong>
                    <span>{seat.capturedCount} captured</span>
                  </div>
                  <div className="game-table-history__cards">
                    {seat.capturedCards.length > 0 ? (
                      seat.capturedCards.map((card, cardIndex) => (
                        <PlayingCard
                          card={card}
                          compact
                          isTrump={isTrumpCard(card, model.trump)}
                          key={`${seat.id}-${card.code}-${cardIndex}`}
                        />
                      ))
                    ) : (
                      <span>{seat.capturedCount ? "Cards are hidden." : "No cards yet."}</span>
                    )}
                  </div>
                </article>
              ))}
            </div>
          </section>
        ) : null}
      </div>
    </details>
  );
}

function ScoreSummary({
  model,
  handlers,
  surfaceId,
}: {
  model: GameTableViewModel;
  handlers: GameTableHandlers;
  surfaceId: string;
}) {
  const score = model.scoringResult;
  if (!score) {
    return null;
  }

  const isMatch = model.phase === "match_complete";
  const bid = score.bid_summary;
  const awards = [
    { label: "High", value: describeAward(score.awards.high), award: score.awards.high },
    { label: "Low", value: describeAward(score.awards.low), award: score.awards.low },
    { label: "Jack", value: describeAward(score.awards.jack), award: score.awards.jack },
    { label: "Jokers", value: getJokerAwardText(score.results), award: null },
    { label: "Game", value: describeAward(score.awards.game), award: score.awards.game },
  ];
  const canContinue = isMatch
    ? model.legalActions.canStartNewGame
    : model.legalActions.canStartNextRound;

  return (
    <section
      className={[
        "game-table-score-summary",
        isMatch ? "game-table-score-summary--match" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      aria-labelledby={`${surfaceId}-score-heading`}
      aria-live="polite"
    >
      <header className="game-table-score-summary__header">
        <div>
          <span className="game-table-eyebrow">
            {isMatch ? "Match complete" : `Round ${model.roundNumber} complete`}
          </span>
          <h2 id={`${surfaceId}-score-heading`}>
            {isMatch
              ? `${model.winnerNames.join(" & ") || "Table winner"} wins!`
              : "Cards counted. Scores are in."}
          </h2>
        </div>
        {bid.bidder_name && bid.amount !== null ? (
          <div
            className={[
              "game-table-contract",
              bid.made_bid === true ? "game-table-contract--made" : "",
              bid.made_bid === false ? "game-table-contract--missed" : "",
            ]
              .filter(Boolean)
              .join(" ")}
          >
            <span>Contract · {bid.bidder_name} bid {bid.amount}</span>
            <strong>
              {bid.made_bid === true
                ? "Made the bid"
                : bid.made_bid === false
                  ? "Missed the bid"
                  : "Pending"}
            </strong>
          </div>
        ) : null}
      </header>

      <div className="game-table-awards" aria-label="Scoring awards">
        {awards.map(({ label, value, award }, index) => (
          <article
            key={label}
            className="game-table-award"
            style={{ "--gt-delay": `${index * 55}ms` } as GameTableStyle}
          >
            <span>{label}</span>
            {award?.card ? (
              <PlayingCard
                card={award.card}
                compact
                isTrump={isTrumpCard(award.card, model.trump)}
              />
            ) : (
              <span className="game-table-award__token" aria-hidden="true">
                {label === "Jokers" ? "★" : "●"}
              </span>
            )}
            <strong>{value}</strong>
          </article>
        ))}
      </div>

      <div className="game-table-score-movement" aria-label="Match score movement">
        {score.results.map((result, index) => {
          const total = model.scores.find((entry) => entry.name === result.name);
          const identity = resolveIdentity(total?.identity, index);
          return (
            <article
              key={result.name}
              data-pattern={identity.pattern}
              style={{ "--gt-team-color": identity.color } as GameTableStyle}
            >
              <div className="game-table-score-movement__name">
                <span aria-hidden="true">{identity.icon}</span>
                <strong>{result.name}</strong>
              </div>
              <div>
                <span>Round</span>
                <strong>
                  {result.match_delta > 0 ? "+" : ""}
                  {result.match_delta}
                </strong>
              </div>
              <div>
                <span>Match</span>
                <strong>{total?.points ?? "—"}</strong>
              </div>
              <p>
                High {result.breakdown.high} · Low {result.breakdown.low} · Jack{" "}
                {result.breakdown.jack} · Jokers {result.breakdown.jokers} · Game{" "}
                {result.breakdown.game}
              </p>
            </article>
          );
        })}
      </div>

      <button
        type="button"
        className="game-table-button game-table-button--primary game-table-score-summary__action"
        disabled={
          model.isBusy ||
          !canContinue ||
          (isMatch ? !handlers.onNewGame : !handlers.onNextRound)
        }
        onClick={() => {
          if (isMatch) {
            void handlers.onNewGame?.();
          } else {
            void handlers.onNextRound?.();
          }
        }}
      >
        {isMatch ? "Play again" : "Next round"}
      </button>
    </section>
  );
}

function Celebration({ model }: { model: GameTableViewModel }) {
  const celebration = model.celebration;
  if (!celebration) {
    return null;
  }

  return (
    <div
      className={`game-table-celebration game-table-celebration--${celebration.kind}`}
      role="status"
      aria-live="polite"
    >
      {celebration.kind === "match" ? (
        <div className="game-table-confetti" aria-hidden="true">
          {Array.from({ length: 12 }, (_, index) => (
            <i key={index} />
          ))}
        </div>
      ) : null}
      <span aria-hidden="true">✦</span>
      <strong>{celebration.message}</strong>
    </div>
  );
}

export function GameTableSurface({
  model,
  handlers,
  className = "",
  ariaLabel = "Smear game table",
}: GameTableSurfaceProps) {
  const generatedId = useId().replace(/:/g, "");
  const surfaceId = `game-table-${generatedId}`;
  const orderedSeats = useMemo(
    () => orderSeatsAroundViewer(model.seats, model.viewer.seatId),
    [model.seats, model.viewer.seatId],
  );
  const seatLayout = getSeatLayout(orderedSeats.length);
  const trump = getTrumpPresentation(model.trump);
  const showScoring =
    Boolean(model.scoringResult) &&
    (model.phase === "round_complete" || model.phase === "match_complete");

  return (
    <section
      className={["game-table-surface", className].filter(Boolean).join(" ")}
      data-phase={model.phase}
      data-seat-count={orderedSeats.length}
      aria-label={ariaLabel}
    >
      <header className="game-table-hud">
        <div className="game-table-hud__round">
          <span>Round</span>
          <strong>{model.roundNumber}</strong>
        </div>
        <div
          className={[
            "game-table-hud__trump",
            trump.isRed ? "game-table-hud__trump--red" : "",
          ]
            .filter(Boolean)
            .join(" ")}
        >
          <span>Trump</span>
          <strong>
            {model.trump ? <b aria-hidden="true">{trump.icon} </b> : null}{trump.name}
          </strong>
        </div>
        <div className="game-table-hud__status" role="status" aria-live="polite">
          <span>Now</span>
          <strong>{model.status}</strong>
          {model.announcement && model.announcement !== model.status ? (
            <span className="game-table-sr-only">{model.announcement}</span>
          ) : null}
        </div>
        <section className="game-table-score-race" aria-label={`Race to ${model.targetScore}`}>
          <div className="game-table-score-race__heading">
            <span>Score</span>
            <strong>Race to {model.targetScore}</strong>
          </div>
          <div className="game-table-score-race__entries">
            {model.scores.map((score, index) => {
              const identity = resolveIdentity(score.identity, index);
              const progress = Math.max(
                0,
                Math.min(100, (score.points / Math.max(1, model.targetScore)) * 100),
              );
              return (
                <div
                  className="game-table-score-race__entry"
                  data-pattern={identity.pattern}
                  style={
                    {
                      "--gt-team-color": identity.color,
                      "--gt-progress": `${progress}%`,
                    } as GameTableStyle
                  }
                  key={score.id}
                  aria-label={`${score.name}: ${score.points} of ${model.targetScore}`}
                >
                  <span aria-hidden="true">{identity.icon}</span>
                  <strong title={score.name}>{score.name}</strong>
                  <b>{score.points}</b>
                  <i aria-hidden="true"><span /></i>
                </div>
              );
            })}
          </div>
        </section>
        {handlers.onExitToMenu || handlers.onOpenSetup ? (
          <nav className="game-table-hud__tools" aria-label="Table menu">
            {handlers.onExitToMenu ? (
              <button
                type="button"
                className="game-table-tool-button"
                onClick={() => {
                  void handlers.onExitToMenu?.();
                }}
              >
                Menu
              </button>
            ) : null}
            {handlers.onOpenSetup ? (
              <button
                type="button"
                className="game-table-tool-button"
                onClick={() => {
                  void handlers.onOpenSetup?.();
                }}
              >
                Table setup
              </button>
            ) : null}
          </nav>
        ) : null}
      </header>

      <Celebration model={model} />

      {showScoring ? (
        <ScoreSummary model={model} handlers={handlers} surfaceId={surfaceId} />
      ) : (
        <>
          <div className="game-table-play-area">
            <div className="game-table-felt" aria-label={`${orderedSeats.length} player table`}>
              <div className="game-table-felt__rim" aria-hidden="true" />
              {orderedSeats.map((seat, slot) => (
                <SeatToken
                  key={seat.id}
                  seat={seat}
                  point={seatLayout[slot] ?? { x: 50, y: 50 }}
                  slot={slot}
                  isViewer={seat.id === model.viewer.seatId}
                />
              ))}
              <TrickCenter model={model} />
            </div>
            <ActionRail model={model} handlers={handlers} />
          </div>
          <PlayerHand model={model} handlers={handlers} surfaceId={surfaceId} />
        </>
      )}

      <HistorySurface model={model} surfaceId={surfaceId} />
    </section>
  );
}

export type { GameTableSurfaceProps };
