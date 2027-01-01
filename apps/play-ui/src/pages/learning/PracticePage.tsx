import { PlayingCard } from "../../components/PlayingCard";
import { useEffect, useMemo, useRef, useState } from "react";

import {
  createApiClient,
  sortCardsHighToLow,
  type LearnAction,
  type LearnChallenge,
  type ReadyBot,
} from "@smear/web-core";

import { SiteFooter } from "../../components/chrome";
import type { LearningNavigationProps } from "./types";
import "./learn.css";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const DEFAULT_LEARN_BOT_ID = import.meta.env.VITE_EXPERIMENTAL_SHMIR === "1" ? "shmir-v3" : "shmir";
const SUITS: Record<string, string> = {
  C: "Clubs",
  D: "Diamonds",
  H: "Hearts",
  S: "Spades",
};

function describeChoice(action: LearnAction): string {
  if (action.type === "bid") return `a bid of ${action.amount}`;
  if (action.type === "pass") return "to pass";
  if (action.card_code === "J1") return "joker 1";
  if (action.card_code === "J2") return "joker 2";

  const courts: Record<string, string> = { J: "jack", Q: "queen", K: "king", A: "ace" };
  const rank = action.card_code.slice(0, -1);
  const suit = SUITS[action.card_code.slice(-1)];
  return `the ${courts[rank] ?? rank} of ${suit.toLowerCase()}`;
}

function getActionKey(action: LearnAction): string {
  if (action.type === "bid") return `bid:${action.amount}`;
  if (action.type === "play_card") return `play_card:${action.card_code}`;
  return "pass";
}

function PracticeTable({
  challenge,
  selectedAction,
  onChoose,
}: {
  challenge: LearnChallenge;
  selectedAction: LearnAction | null;
  onChoose: (option: LearnAction) => void;
}) {
  const { auction, round, match } = challenge.state;
  const actor = round.players.find((player) => player.name === challenge.actor_name);
  const trick = round.current_trick;
  const bidding = challenge.phase === "auction";
  const selectedKey = selectedAction && getActionKey(selectedAction);
  const auctionPrompt = auction.dealer_name === challenge.actor_name
    ? "You’re the dealer. This is the last bid."
    : `${auction.dealer_name} is the dealer and bids last.`;

  return (
    <>
      <dl className="practice-score">
        <div>
          <dt>Round</dt>
          <dd>{match.round_number}</dd>
        </div>
        <div>
          <dt>High bid</dt>
          <dd>
            {auction.current_high_bid === null
              ? "None"
              : `${auction.current_high_bid} by ${auction.highest_bidder_name}`}
          </dd>
        </div>
        <div>
          <dt>Trump</dt>
          <dd>{round.trump ? SUITS[round.trump] : "Undecided"}</dd>
        </div>
      </dl>
      <div>
        <h2>{bidding ? "What would you bid?" : "Which card would you play?"}</h2>
        <p>{bidding ? auctionPrompt : challenge.prompt}</p>
      </div>
      {!bidding && trick.plays.length > 0 ? (
        <section aria-label="Current trick" className="learn-trick-row">
          {trick.plays.map(({ player_name, card }) => (
            <div key={card.code} className="learn-trick-play">
              <PlayingCard card={card} compact isTrump={card.is_joker || card.suit === round.trump} />
              <span>{player_name}</span>
            </div>
          ))}
        </section>
      ) : null}

      <section aria-label="Your hand" className="practice-hand">
        {actor && sortCardsHighToLow(actor.cards).map((card) => {
          const option = challenge.options.find(
            (action) => action.type === "play_card" && action.card_code === card.code,
          );
          const chosen = option && selectedKey === getActionKey(option);
          return (
            <PlayingCard
              key={card.code}
              card={card}
              compact
              isTrump={card.is_joker || card.suit === round.trump}
              className={option ? `learn-option${chosen ? " is-selected" : ""}` : ""}
              disabled={!bidding && (!option || Boolean(selectedAction))}
              onClick={option ? () => onChoose(option) : undefined}
            />
          );
        })}
      </section>

      {bidding ? (
        <div className="learn-option-grid">
          {challenge.options.map((option) => {
            const key = getActionKey(option);
            return (
              <button
                key={key}
                type="button"
                className={`learn-option${selectedKey === key ? " is-selected" : ""}`}
                onClick={() => onChoose(option)}
                disabled={Boolean(selectedAction)}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      ) : null}
    </>
  );
}

export function PracticePage(navigation: LearningNavigationProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [challenge, setChallenge] = useState<LearnChallenge | null>(null);
  const [selectedAction, setSelectedAction] = useState<LearnAction | null>(null);
  const [availableLearnBots, setAvailableLearnBots] = useState<ReadyBot[]>([]);
  const [selectedLearnBotId, setSelectedLearnBotId] = useState(DEFAULT_LEARN_BOT_ID);
  const [dealNumber, setDealNumber] = useState(0);
  const [learnError, setLearnError] = useState<string | null>(null);
  const [botLoadError, setBotLoadError] = useState<string | null>(null);
  const table = useRef<HTMLElement>(null);
  const result = useRef<HTMLElement>(null);

  useEffect(() => {
    let isActive = true;

    async function loadBots() {
      setBotLoadError(null);
      try {
        const response = await client.fetchBots();
        if (!isActive) return;
        setAvailableLearnBots(response.bots);
        if (response.bots.length > 0) {
          setSelectedLearnBotId((currentBotId) =>
            response.bots.some((bot) => bot.id === currentBotId)
              ? currentBotId
              : response.bots[0].id,
          );
        }
      } catch (error) {
        if (!isActive) return;
        setBotLoadError(error instanceof Error ? error.message : "Could not load bots.");
      }
    }

    void loadBots();
    return () => {
      isActive = false;
    };
  }, [client]);

  useEffect(() => {
    // A slow response from an earlier teacher must not replace the current hand.
    let isActive = true;
    setLearnError(null);
    setSelectedAction(null);
    setChallenge(null);
    client.fetchLearnChallenge(undefined, selectedLearnBotId).then(
      (nextChallenge) => {
        if (isActive) setChallenge(nextChallenge);
      },
      (error) => {
        if (isActive) {
          setLearnError(error instanceof Error ? error.message : "Could not load a position.");
        }
      },
    );
    return () => {
      isActive = false;
    };
  }, [client, selectedLearnBotId, dealNumber]);

  useEffect(() => {
    if (selectedAction) {
      result.current?.focus({ preventScroll: true });
      result.current?.scrollIntoView({ block: "nearest" });
    }
  }, [selectedAction]);

  function dealNext() {
    setDealNumber((number) => number + 1);
    table.current?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, left: 0 });
  }

  const isLoading = !challenge && !learnError;
  const selectedMatchesBest = selectedAction && challenge &&
    getActionKey(selectedAction) === getActionKey(challenge.best_action);
  const learnBotOptions = availableLearnBots.length > 0
    ? availableLearnBots
    : [{
        id: DEFAULT_LEARN_BOT_ID,
        label: "Shmir",
        description: "",
      }];
  const selectedLearnBot = learnBotOptions.find((bot) => bot.id === selectedLearnBotId);

  return (
    <main id="main-content" className="public-shell learn-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <div>
            <span className="eyebrow">Learn</span>
            <h1>Practice a hand</h1>
          </div>
        </div>
        <button type="button" className="ghost-button" onClick={dealNext} disabled={isLoading}>
          New position
        </button>
      </section>

      <section className="learn-layout">
        <section
          className="learn-position"
          ref={table}
          tabIndex={-1}
          aria-label="Practice table"
          aria-busy={isLoading}
        >
          {learnError ? (
            <div role="alert">
              <h2>Couldn’t deal this hand</h2>
              <p>{learnError}</p>
              <button type="button" className="ghost-button" onClick={dealNext}>
                Try again
              </button>
            </div>
          ) : challenge ? (
            <PracticeTable
              challenge={challenge}
              selectedAction={selectedAction}
              onChoose={setSelectedAction}
            />
          ) : (
            <div role="status">Dealing a hand…</div>
          )}
        </section>

        <aside className="learn-actions">
          <label className="field learn-bot-field">
            <span className="eyebrow">Learning from</span>
            <select
              value={selectedLearnBotId}
              onChange={(event) => {
                setSelectedLearnBotId(event.target.value);
                table.current?.scrollIntoView({ block: "nearest" });
              }}
              disabled={availableLearnBots.length === 0}
            >
              {learnBotOptions.map((bot) => (
                <option key={bot.id} value={bot.id}>{bot.label}</option>
              ))}
            </select>
          </label>

          {selectedLearnBot ? (
            <p className="learn-bot-detail">
              {selectedLearnBot.id === DEFAULT_LEARN_BOT_ID
                ? "Shmir tries possible deals and plays out the round using only what a player can see."
                : selectedLearnBot.description}
            </p>
          ) : null}

          {botLoadError ? <p role="alert">{botLoadError}</p> : null}

          {challenge && selectedAction ? (
            <section
              ref={result}
              tabIndex={-1}
              className="learn-result"
              aria-live="polite"
              aria-labelledby="learn-result-title"
            >
              <h2 id="learn-result-title">
                {selectedMatchesBest ? "Same choice" : "Different choice"}
              </h2>
              <p>
                You chose <strong>{describeChoice(selectedAction)}</strong>.{" "}
                {challenge.best_bot_label} would choose{" "}
                <strong>{describeChoice(challenge.best_action)}</strong>.
              </p>
              <p className="learn-result__explanation">
                {challenge.best_action_explanation}
              </p>
              <button type="button" className="cta-button" onClick={dealNext}>
                Next position
              </button>
            </section>
          ) : challenge ? (
            <div className="learn-result">
              <h2>Your turn</h2>
              <p>
                {challenge.phase === "auction" ? "Choose a bid" : "Choose a card from your hand"}{" "}
                to see what {challenge.best_bot_label} would do and why.
              </p>
            </div>
          ) : null}
        </aside>
      </section>

      <SiteFooter {...navigation} />
    </main>
  );
}
