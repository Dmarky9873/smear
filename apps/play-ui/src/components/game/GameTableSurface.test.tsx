import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import type { Card, Score } from "@smear/web-core";

import { expectNoAccessibilityViolations } from "../../test/accessibility";
import { GameTableSurface } from "./GameTableSurface";
import type {
  GameTableSeat,
  GameTableViewModel,
} from "./GameTableViewModel";

const aceOfHearts: Card = {
  code: "AH",
  rank: "A",
  suit: "H",
  is_joker: false,
};
const nineOfClubs: Card = {
  code: "9C",
  rank: "9",
  suit: "C",
  is_joker: false,
};
const jackOfHearts: Card = {
  code: "JH",
  rank: "J",
  suit: "H",
  is_joker: false,
};

function makeModel(
  overrides: Partial<GameTableViewModel> = {},
): GameTableViewModel {
  return {
    seats: Array.from({ length: 4 }, (_, index) => ({
      id: `seat-${index}`,
      index,
      name: index === 0 ? "You" : `Player ${index + 1}`,
      controllerLabel: index === 0 ? "Human" : "Greedy",
      cardCount: index === 0 ? 2 : 1,
      capturedCount: 0,
      capturedCards: [],
      team: {
        key: `team-${index % 2}`,
        label: `Team ${(index % 2) + 1}`,
        icon: index % 2 === 0 ? "●" : "▲",
        pattern: index % 2 === 0 ? "dots" : "stripes",
      },
      isDealer: index === 3,
      isCurrentBidder: false,
      isHighBidder: index === 1,
      isCurrentTurn: index === 0,
      currentBid: index === 1 ? 2 : null,
    })),
    viewer: { seatId: "seat-0", displayName: "You" },
    phase: "play",
    roundNumber: 2,
    targetScore: 21,
    scores: [
      { id: "team-0", name: "You / Player 3", points: 8 },
      { id: "team-1", name: "Player 2 / Player 4", points: 6 },
    ],
    winnerNames: [],
    trump: "H",
    status: "Turn: You",
    auction: {
      currentHighBid: 2,
      highestBidderName: "Player 2",
      history: [{ bidder_name: "Player 2", action: "bid", amount: 2 }],
    },
    visibleTrick: null,
    completedTricks: [],
    hand: {
      ownerSeatId: "seat-0",
      ownerName: "You",
      cards: [aceOfHearts, nineOfClubs],
      isActive: true,
      illegalCardReasons: {
        "9C": "Hearts were led, so you must follow suit.",
      },
    },
    legalActions: {
      bids: [],
      canPass: false,
      playableCardCodes: ["AH"],
      canAdvanceTrick: false,
      canStartNextRound: false,
      canStartNewGame: false,
    },
    botProgress: null,
    scoringResult: null,
    isBusy: false,
    ...overrides,
  };
}

function makeScore(): Score {
  const award = (card: Card, playerName: string) => ({
    unit_name: "You / Player 3",
    player_name: playerName,
    card,
    game_total: null,
    tied_unit_names: null,
    reason: null,
  });

  return {
    trump: "H",
    high_card: aceOfHearts,
    low_card: nineOfClubs,
    hidden_cards: [],
    bid_summary: {
      bidder_name: "You",
      unit_name: "You / Player 3",
      amount: 2,
      points_won: 4,
      made_bid: true,
      match_delta: 4,
    },
    awards: {
      high: award(aceOfHearts, "You"),
      low: award(nineOfClubs, "Player 3"),
      jack: award(jackOfHearts, "You"),
      game: {
        ...award(aceOfHearts, "You"),
        card: null,
        game_total: 34,
      },
    },
    results: [
      {
        name: "You / Player 3",
        member_names: ["You", "Player 3"],
        breakdown: { high: 1, jack: 1, low: 1, jokers: 0, game: 1 },
        joker_count: 0,
        game_total: 34,
        total_points: 4,
        match_delta: 4,
        bid_amount: 2,
        made_bid: true,
        captured_cards: [aceOfHearts, jackOfHearts],
      },
      {
        name: "Player 2 / Player 4",
        member_names: ["Player 2", "Player 4"],
        breakdown: { high: 0, jack: 0, low: 0, jokers: 0, game: 0 },
        joker_count: 0,
        game_total: 12,
        total_points: 0,
        match_delta: 0,
        bid_amount: null,
        made_bid: null,
        captured_cards: [],
      },
    ],
  };
}

function makeSeats(seatCount: number, viewerIndex: number): GameTableSeat[] {
  return Array.from({ length: seatCount }, (_, index) => ({
    id: `seat-${index}`,
    index,
    name: index === viewerIndex ? "You" : `Player ${index + 1}`,
    controllerLabel: index === viewerIndex ? "Human" : "Greedy",
    cardCount: index === viewerIndex ? 6 : 5,
    capturedCount: index,
    capturedCards: [],
    team: {
      key: `team-${index % 2}`,
      label: `Team ${(index % 2) + 1}`,
      icon: index % 2 === 0 ? "●" : "▲",
      pattern: index % 2 === 0 ? "dots" : "stripes",
    },
    isDealer: index === 0,
    isCurrentBidder: false,
    isHighBidder: false,
    isCurrentTurn: index === (viewerIndex + 1) % seatCount,
    currentBid: null,
  }));
}

describe("GameTableSurface", () => {
  it.each([
    {
      seatCount: 3,
      viewerIndex: 2,
      expectedOrder: ["You", "Player 1", "Player 2"],
      bottomY: "85%",
    },
    {
      seatCount: 8,
      viewerIndex: 5,
      expectedOrder: [
        "You",
        "Player 7",
        "Player 8",
        "Player 1",
        "Player 2",
        "Player 3",
        "Player 4",
        "Player 5",
      ],
      bottomY: "86%",
    },
  ])(
    "anchors the viewer at the bottom of the explicit $seatCount-player layout",
    async ({ seatCount, viewerIndex, expectedOrder, bottomY }) => {
      const seats = makeSeats(seatCount, viewerIndex);
      const { container } = render(
        <GameTableSurface
          model={makeModel({
            seats,
            viewer: { seatId: `seat-${viewerIndex}`, displayName: "You" },
            hand: null,
          })}
          handlers={{}}
        />,
      );

      expect(screen.getByLabelText(`${seatCount} player table`)).toBeInTheDocument();
      expect(screen.getByRole("region", { name: "Smear game table" })).toHaveAttribute(
        "data-seat-count",
        String(seatCount),
      );

      const renderedSeats = Array.from(
        container.querySelectorAll<HTMLElement>(".game-table-seat"),
      );
      expect(renderedSeats).toHaveLength(seatCount);
      expect(
        renderedSeats.map((seat) => seat.getAttribute("aria-label")?.split(",")[0]),
      ).toEqual(expectedOrder);

      const viewerSeat = renderedSeats[0];
      expect(viewerSeat).toHaveAttribute("data-slot", "0");
      expect(viewerSeat).toHaveTextContent("You");
      expect(viewerSeat).toHaveTextContent(`Team ${(viewerIndex % 2) + 1}`);
      expect(viewerSeat.style.getPropertyValue("--gt-seat-x")).toBe("50%");
      expect(viewerSeat.style.getPropertyValue("--gt-seat-y")).toBe(bottomY);

      const currentTurn = renderedSeats.find(
        (seat) => seat.getAttribute("aria-current") === "true",
      );
      expect(currentTurn).toBeDefined();
      expect(currentTurn).toHaveAccessibleName(expect.stringContaining("current turn"));

      await expectNoAccessibilityViolations(container);
    },
  );

  it("plays legal cards and explains unavailable cards without relying on color", async () => {
    const user = userEvent.setup();
    const onPlayCard = vi.fn();
    const { container } = render(
      <GameTableSurface
        model={makeModel()}
        handlers={{ onPlayCard }}
      />,
    );

    expect(screen.getByLabelText("4 player table")).toBeInTheDocument();
    expect(screen.getByText("Hearts")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Ace of Hearts" }));
    expect(onPlayCard).toHaveBeenCalledWith("AH");

    const unavailable = screen.getByRole("group", {
      name: "Nine of Clubs, unavailable",
    });
    expect(unavailable).toHaveAttribute("aria-disabled", "true");
    expect(unavailable).toHaveAccessibleDescription(
      "Hearts were led, so you must follow suit.",
    );

    await expectNoAccessibilityViolations(container);
  });

  it("shows the complete scoring interstitial and advances to the next round", async () => {
    const user = userEvent.setup();
    const onNextRound = vi.fn();
    render(
      <GameTableSurface
        model={makeModel({
          phase: "round_complete",
          status: "Round complete",
          hand: null,
          scoringResult: makeScore(),
          scores: [
            { id: "team-0", name: "You / Player 3", points: 12 },
            { id: "team-1", name: "Player 2 / Player 4", points: 6 },
          ],
          legalActions: {
            bids: [],
            canPass: false,
            playableCardCodes: [],
            canAdvanceTrick: false,
            canStartNextRound: true,
            canStartNewGame: false,
          },
        })}
        handlers={{ onNextRound }}
      />,
    );

    expect(
      screen.getByRole("heading", { name: "Cards counted. Scores are in." }),
    ).toBeInTheDocument();
    expect(screen.getByText("Made the bid")).toBeInTheDocument();
    for (const award of ["High", "Low", "Jack", "Jokers", "Game"]) {
      expect(screen.getByText(award)).toBeInTheDocument();
    }

    await user.click(screen.getByRole("button", { name: "Next round" }));
    expect(onNextRound).toHaveBeenCalledOnce();
  });

  it("celebrates a match victory without delaying the play-again action", async () => {
    const user = userEvent.setup();
    const onNewGame = vi.fn();
    const { container } = render(
      <GameTableSurface
        model={makeModel({
          phase: "match_complete",
          status: "Match complete",
          winnerNames: ["You / Player 3"],
          celebration: {
            kind: "match",
            message: "You / Player 3 win the match!",
          },
          hand: null,
          scoringResult: makeScore(),
          scores: [
            { id: "team-0", name: "You / Player 3", points: 21 },
            { id: "team-1", name: "Player 2 / Player 4", points: 6 },
          ],
          legalActions: {
            bids: [],
            canPass: false,
            playableCardCodes: [],
            canAdvanceTrick: false,
            canStartNextRound: false,
            canStartNewGame: true,
          },
        })}
        handlers={{ onNewGame }}
      />,
    );

    expect(
      screen.getByRole("heading", { name: "You / Player 3 wins!" }),
    ).toBeInTheDocument();
    const celebration = screen
      .getByText("You / Player 3 win the match!")
      .closest('[role="status"]');
    expect(celebration).toHaveClass("game-table-celebration--match");
    expect(
      container.querySelectorAll(".game-table-confetti i"),
    ).toHaveLength(12);

    const playAgain = screen.getByRole("button", { name: "Play again" });
    expect(playAgain).toBeEnabled();
    await user.click(playAgain);
    expect(onNewGame).toHaveBeenCalledOnce();

    await expectNoAccessibilityViolations(container);
  });
});
