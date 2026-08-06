import { describe, expect, it } from "vitest";

import {
  getTrumpPresentation,
  orderSeatsAroundViewer,
  type GameTableSeat,
} from "./GameTableViewModel";

function makeSeat(index: number): GameTableSeat {
  return {
    id: `seat-${index}`,
    index,
    name: `Player ${index + 1}`,
    controllerLabel: index === 0 ? "Human" : "Computer",
    cardCount: 6,
    capturedCount: 0,
    capturedCards: [],
    isDealer: false,
    isCurrentBidder: false,
    isHighBidder: false,
    isCurrentTurn: false,
  };
}

describe("game table presentation helpers", () => {
  it("anchors the connected player first and preserves clockwise seat order", () => {
    const seats = Array.from({ length: 8 }, (_, index) => makeSeat(index));

    expect(
      orderSeatsAroundViewer([...seats].reverse(), "seat-5").map(
        (seat) => seat.id,
      ),
    ).toEqual([
      "seat-5",
      "seat-6",
      "seat-7",
      "seat-0",
      "seat-1",
      "seat-2",
      "seat-3",
      "seat-4",
    ]);
  });

  it("provides a full readable trump name and icon", () => {
    expect(getTrumpPresentation("H")).toEqual({
      name: "Hearts",
      icon: "♥",
      isRed: true,
    });
    expect(getTrumpPresentation(null).name).toBe("Not set");
  });
});
