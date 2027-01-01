/// <reference path="../playing-cards.d.ts" />

import {
  C10,
  C2,
  C3,
  C4,
  C5,
  C6,
  C7,
  C8,
  C9,
  Ca,
  Cj,
  Ck,
  Cq,
  D10,
  D2,
  D3,
  D4,
  D5,
  D6,
  D7,
  D8,
  D9,
  Da,
  Dj,
  Dk,
  Dq,
  H10,
  H2,
  H3,
  H4,
  H5,
  H6,
  H7,
  H8,
  H9,
  Ha,
  Hj,
  Hk,
  Hq,
  J1,
  J2,
  S10,
  S2,
  S3,
  S4,
  S5,
  S6,
  S7,
  S8,
  S9,
  Sa,
  Sj,
  Sk,
  Sq,
} from "@letele/playing-cards";
import type { ComponentType, ReactNode, SVGProps } from "react";

import type { Card } from "../types";

export type PlayingCardProps = {
  card: Card;
  isTrump?: boolean;
  compact?: boolean;
  disabled?: boolean;
  className?: string;
  onClick?: () => void;
};

function getCardTitle(card: Card): string {
  if (card.is_joker) {
    return card.code === "J2" ? "Joker 2" : "Joker 1";
  }

  const suitNames: Record<string, string> = {
    C: "Clubs",
    D: "Diamonds",
    H: "Hearts",
    S: "Spades",
  };
  const rankNames: Record<string, string> = {
    A: "Ace",
    J: "Jack",
    Q: "Queen",
    K: "King",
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

  const rank = card.rank ? rankNames[card.rank] ?? card.rank : "";
  const suit = card.suit ? suitNames[card.suit] ?? card.suit : "";
  return `${rank} of ${suit}`;
}

type CardSvgComponent = ComponentType<
  SVGProps<SVGSVGElement> & {
    title?: string;
    titleId?: string;
  }
>;

const CARD_ASSETS = {
  C10,
  C2,
  C3,
  C4,
  C5,
  C6,
  C7,
  C8,
  C9,
  Ca,
  Cj,
  Ck,
  Cq,
  D10,
  D2,
  D3,
  D4,
  D5,
  D6,
  D7,
  D8,
  D9,
  Da,
  Dj,
  Dk,
  Dq,
  H10,
  H2,
  H3,
  H4,
  H5,
  H6,
  H7,
  H8,
  H9,
  Ha,
  Hj,
  Hk,
  Hq,
  J1,
  J2,
  S10,
  S2,
  S3,
  S4,
  S5,
  S6,
  S7,
  S8,
  S9,
  Sa,
  Sj,
  Sk,
  Sq,
} satisfies Record<string, CardSvgComponent>;

function getCardAssetKey(card: Card): string {
  if (card.is_joker) {
    return card.code;
  }

  const rankMap: Record<string, string> = {
    A: "a",
    J: "j",
    Q: "q",
    K: "k",
  };

  const suit = card.suit ?? "";
  const rank = card.rank ? rankMap[card.rank] ?? card.rank : "";
  return `${suit}${rank}`;
}

function getCardSvg(card: Card): CardSvgComponent | null {
  const assetKey = getCardAssetKey(card) as keyof typeof CARD_ASSETS;
  return CARD_ASSETS[assetKey] ?? null;
}

export function PlayingCard(props: PlayingCardProps) {
  const CardSvg = getCardSvg(props.card);
  return (
    <CardFrame {...props}>
      {CardSvg ? (
        <CardSvg
          className="playing-card__svg"
          focusable="false"
          style={{ width: "100%", height: "100%" }}
        />
      ) : (
        <div className="playing-card__fallback">
          <strong>{props.card.code}</strong>
        </div>
      )}
    </CardFrame>
  );
}

// Keep button behaviour and the accessible name independent of the deck artwork.
export function CardFrame({
  children,
  card,
  isTrump = false,
  compact = false,
  disabled = false,
  className = "",
  onClick,
}: PlayingCardProps & { children: ReactNode }) {
  const combinedClassName = [
    "playing-card",
    isTrump ? "playing-card--trump" : "",
    compact ? "playing-card--compact" : "",
    onClick ? "playing-card--clickable" : "",
    disabled ? "playing-card--disabled" : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  const accessibleTitle = getCardTitle(card);
  const content = (
    <div className="playing-card__art" aria-hidden="true">
      {children}
    </div>
  );

  if (onClick) {
    return (
      <button
        type="button"
        className={combinedClassName}
        onClick={onClick}
        disabled={disabled}
        aria-label={accessibleTitle}
        aria-disabled={disabled}
        data-card-code={card.code}
        data-card-state={disabled ? "disabled" : "enabled"}
        data-disabled={disabled}
        data-trump={isTrump}
        title={accessibleTitle}
      >
        {content}
      </button>
    );
  }

  return (
    <div
      className={combinedClassName}
      role="img"
      aria-label={accessibleTitle}
      data-card-code={card.code}
      data-card-state={disabled ? "disabled" : "static"}
      data-disabled={disabled}
      data-trump={isTrump}
      title={accessibleTitle}
    >
      {content}
    </div>
  );
}
