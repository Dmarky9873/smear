import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { PlayingCard } from "./PlayingCard";

it("prints the right rank, number of pips and court for every suit", () => {
  const { container, rerender } = render(<></>);
  for (const suit of ["S", "H", "D", "C"]) {
    for (const rank of ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]) {
      rerender(<PlayingCard card={{ rank, suit, code: rank + suit, is_joker: false }} />);
      const face = container.querySelector("svg")!;
      expect(face.querySelectorAll("text")).toHaveLength(2);
      expect(face.querySelector("text")).toHaveTextContent(rank);
      expect(face.dataset.ink).toBe(["D", "H"].includes(suit) ? "red" : "black");
      if (Number(rank)) {
        expect(face.querySelectorAll(":scope > path")).toHaveLength(Number(rank));
      } else if (rank !== "A") {
        expect(face.querySelector("image")).toHaveAttribute("href", `/deck/${suit}${rank}.svg`);
      }
    }
  }
});

it("keeps the two jokers distinct to both sighted and screen reader users", () => {
  render(
    <>
      <PlayingCard card={{ code: "J1", rank: null, suit: null, is_joker: true }} />
      <PlayingCard card={{ code: "J2", rank: null, suit: null, is_joker: true }} />
    </>,
  );
  for (const index of [1, 2]) {
    expect(screen.getByRole("img", { name: `Joker ${index}` })).toHaveTextContent(`J${index}`);
  }
});
