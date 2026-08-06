import { useCallback, useEffect, useMemo, useState } from "react";

import {
  createApiClient,
  PlayingCard,
  sortCardsHighToLow,
  type Card,
  type LearnAction,
  type LearnChallenge,
  type ReadyBot,
} from "@smear/web-core";

import { BrandLogo, SiteFooter } from "../../components/chrome";
import type { LearningNavigationProps } from "./types";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const DEFAULT_LEARN_BOT_ID = "optimal-bot";

function getActionKey(action: LearnAction): string {
  if (action.type === "bid") {
    return `bid:${action.amount}`;
  }
  if (action.type === "play_card") {
    return `play_card:${action.card_code}`;
  }
  return "pass";
}

function findCardByCode(cards: Card[], cardCode: string | undefined) {
  if (!cardCode) {
    return null;
  }
  return cards.find((card) => card.code === cardCode) ?? null;
}

export function PracticePage({
  onNavigateHome,
  onNavigatePlay,
  onNavigateLearn,
  onNavigateDonate,
}: LearningNavigationProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [challenge, setChallenge] = useState<LearnChallenge | null>(null);
  const [selectedAction, setSelectedAction] = useState<LearnAction | null>(
    null,
  );
  const [availableLearnBots, setAvailableLearnBots] = useState<ReadyBot[]>([]);
  const [selectedLearnBotId, setSelectedLearnBotId] =
    useState(DEFAULT_LEARN_BOT_ID);
  const [isLoadingChallenge, setIsLoadingChallenge] = useState(true);
  const [learnError, setLearnError] = useState<string | null>(null);
  const [botLoadError, setBotLoadError] = useState<string | null>(null);

  const loadChallenge = useCallback(async () => {
    setIsLoadingChallenge(true);
    setLearnError(null);
    setSelectedAction(null);
    try {
      const nextChallenge = await client.fetchLearnChallenge(
        undefined,
        selectedLearnBotId,
      );
      setChallenge(nextChallenge);
    } catch (error) {
      setLearnError(
        error instanceof Error
          ? error.message
          : "Could not load a learning position.",
      );
    } finally {
      setIsLoadingChallenge(false);
    }
  }, [client, selectedLearnBotId]);

  useEffect(() => {
    let isActive = true;

    async function loadBots() {
      setBotLoadError(null);
      try {
        const response = await client.fetchBots();
        if (!isActive) {
          return;
        }
        setAvailableLearnBots(response.bots);
        if (response.bots.length > 0) {
          setSelectedLearnBotId((currentBotId) =>
            response.bots.some((bot) => bot.id === currentBotId)
              ? currentBotId
              : response.bots[0].id,
          );
        }
      } catch (error) {
        if (!isActive) {
          return;
        }
        setBotLoadError(
          error instanceof Error ? error.message : "Could not load bots.",
        );
      }
    }

    void loadBots();

    return () => {
      isActive = false;
    };
  }, [client]);

  useEffect(() => {
    void loadChallenge();
  }, [loadChallenge]);

  const actor = challenge
    ? (challenge.state.round.players.find(
        (player) => player.name === challenge.actor_name,
      ) ?? null)
    : null;
  const selectedKey = selectedAction ? getActionKey(selectedAction) : null;
  const bestKey = challenge ? getActionKey(challenge.best_action) : null;
  const selectedMatchesBest =
    selectedKey !== null && bestKey !== null && selectedKey === bestKey;
  const currentTrick = challenge?.state.round.current_trick ?? null;
  const learnBotOptions =
    availableLearnBots.length > 0
      ? availableLearnBots
      : [
          {
            id: DEFAULT_LEARN_BOT_ID,
            label: challenge?.best_bot_label ?? "Optimal Bot",
            description: "Adaptive hidden-information minimax.",
          },
        ];
  const selectedLearnBot =
    learnBotOptions.find((bot) => bot.id === selectedLearnBotId) ?? null;

  return (
    <main id="main-content" className="public-shell learn-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Learn / Practice</span>
            <h1>Practice a position</h1>
          </div>
        </div>
        <div className="top-actions">
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateLearn}
          >
            Learn
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateHome}
          >
            Home
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigatePlay}
          >
            Play
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateDonate}
          >
            Donate
          </button>
        </div>
      </section>

      {learnError ? (
        <div className="banner banner--error" role="alert">{learnError}</div>
      ) : null}

      <section className="learn-layout">
        <div className="learn-position">
          <div className="card-header">
            <div>
              <span className="eyebrow">
                {challenge?.phase === "auction" ? "Auction" : "Card play"}
              </span>
              <h2>
                {isLoadingChallenge
                  ? "Loading a position"
                  : (challenge?.prompt ?? "No position loaded")}
              </h2>
            </div>
            <button
              type="button"
              className="ghost-button"
              onClick={() => {
                void loadChallenge();
              }}
              disabled={isLoadingChallenge}
            >
              New position
            </button>
          </div>

          {challenge ? (
            <>
              <section className="status-row learn-status-row">
                <div className="status-pill">
                  <span>Trump</span>
                  <strong>{challenge.state.round.trump ?? "-"}</strong>
                </div>
                <div className="status-pill">
                  <span>High bid</span>
                  <strong>
                    {challenge.state.auction.current_high_bid ?? "-"}
                  </strong>
                </div>
                <div className="status-pill">
                  <span>High bidder</span>
                  <strong>
                    {challenge.state.auction.highest_bidder_name ?? "-"}
                  </strong>
                </div>
                <div className="status-pill">
                  <span>Round</span>
                  <strong>{challenge.state.match.round_number}</strong>
                </div>
              </section>

              <section className="learn-table">
                <div className="learn-table__header">
                  <span>Current trick</span>
                  <strong>{currentTrick?.leader_name ?? "-"}</strong>
                </div>
                <div className="learn-trick-row">
                  {currentTrick && currentTrick.plays.length > 0 ? (
                    currentTrick.plays.map((play, index) => (
                      <div
                        key={`${play.player_name}-${play.card.code}-${index}`}
                        className="learn-trick-play"
                      >
                        <span>{play.player_name}</span>
                        <PlayingCard
                          card={play.card}
                          compact
                          isTrump={
                            play.card.is_joker ||
                            play.card.suit === challenge.state.round.trump
                          }
                        />
                      </div>
                    ))
                  ) : (
                    <div className="empty-inline">
                      No cards have been played to this trick.
                    </div>
                  )}
                </div>
              </section>

              <section className="learn-hand">
                <div>
                  <span className="eyebrow">Your hand</span>
                  <h2>{actor?.name ?? challenge.actor_name}</h2>
                </div>
                <div className="hand-grid">
                  {actor ? (
                    sortCardsHighToLow(actor.cards).map((card) => (
                      <PlayingCard
                        key={card.code}
                        card={card}
                        compact
                        isTrump={
                          card.is_joker ||
                          card.suit === challenge.state.round.trump
                        }
                        disabled={
                          challenge.phase === "play" &&
                          !challenge.options.some(
                            (option) =>
                              option.type === "play_card" &&
                              option.card_code === card.code,
                          )
                        }
                      />
                    ))
                  ) : (
                    <span className="empty-inline">Hand unavailable.</span>
                  )}
                </div>
              </section>
            </>
          ) : (
            <div className="empty-state-card">
              <span className="eyebrow">Practice</span>
              <h2>
                {isLoadingChallenge
                  ? "Finding a position."
                  : "Try loading a new position."}
              </h2>
            </div>
          )}
        </div>

        <aside className="learn-actions">
          <div>
            <span className="eyebrow">Choose</span>
            <h2>Your options</h2>
          </div>

          <label className="field learn-bot-field">
            <span>Learning from</span>
            <select
              value={selectedLearnBotId}
              onChange={(event) => {
                setSelectedLearnBotId(event.target.value);
              }}
              disabled={isLoadingChallenge && availableLearnBots.length === 0}
            >
              {learnBotOptions.map((bot) => (
                <option key={bot.id} value={bot.id}>
                  {bot.label}
                </option>
              ))}
            </select>
          </label>

          {selectedLearnBot ? (
            <p className="learn-bot-detail">{selectedLearnBot.description}</p>
          ) : null}

          {botLoadError ? (
            <div className="empty-inline">{botLoadError}</div>
          ) : null}

          {challenge ? (
            <div className="learn-option-grid">
              {challenge.options.map((option) => {
                const optionKey = getActionKey(option);
                const optionCard =
                  option.type === "play_card"
                    ? findCardByCode(actor?.cards ?? [], option.card_code)
                    : null;

                return (
                  <button
                    key={optionKey}
                    type="button"
                    className={[
                      "learn-option",
                      selectedKey === optionKey ? "is-selected" : "",
                      selectedAction && bestKey === optionKey ? "is-best" : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                    onClick={() => setSelectedAction(option)}
                    disabled={Boolean(selectedAction)}
                  >
                    {optionCard ? (
                      <PlayingCard
                        card={optionCard}
                        compact
                        isTrump={
                          optionCard.is_joker ||
                          optionCard.suit === challenge.state.round.trump
                        }
                      />
                    ) : null}
                    <span>{option.label}</span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="empty-inline">
              Options will appear after the position loads.
            </div>
          )}

          {challenge && selectedAction ? (
            <section
              className={[
                "learn-result",
                selectedMatchesBest ? "learn-result--match" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              aria-live="polite"
            >
              <span className="eyebrow">Best bot</span>
              <h2>
                {selectedMatchesBest ? "Same choice" : "Different choice"}
              </h2>
              <p>
                You chose <strong>{selectedAction.label}</strong>.{" "}
                {challenge.best_bot_label} would choose{" "}
                <strong>{challenge.best_action.label}</strong>.
              </p>
              <p className="learn-result__explanation">
                {challenge.best_action_explanation}
              </p>
              <button
                type="button"
                className="cta-button"
                onClick={() => {
                  void loadChallenge();
                }}
              >
                Next position
              </button>
            </section>
          ) : null}
        </aside>
      </section>

      <SiteFooter />
    </main>
  );
}
