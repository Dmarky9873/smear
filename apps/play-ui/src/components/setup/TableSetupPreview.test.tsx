import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { expectNoAccessibilityViolations } from "../../test/accessibility";
import { TableSetupPreview } from "./TableSetupPreview";

describe("TableSetupPreview", () => {
  it("describes a three-player table and identifies teams without color alone", async () => {
    const { container } = render(
      <TableSetupPreview
        names={["You", "Nora", "Milo"]}
        teamSelections={[[0, 2], [1]]}
        title="Three-player table preview"
      />,
    );

    const preview = screen.getByRole("region", {
      name: "Three-player table preview",
    });
    expect(within(preview).getByText("3 seats")).toBeInTheDocument();

    const seats = within(preview).getAllByRole("listitem");
    expect(seats).toHaveLength(3);
    expect(seats[0]).toHaveTextContent("You");
    expect(seats[0]).toHaveTextContent("Team 1");
    expect(seats[1]).toHaveTextContent("Nora");
    expect(seats[1]).toHaveTextContent("Team 2");
    expect(seats[2]).toHaveTextContent("Milo");
    expect(seats[2]).toHaveTextContent("Team 1");

    await expectNoAccessibilityViolations(container);
  });

  it("renders all eight labelled seats as a static, non-interactive preview", async () => {
    const names = [
      "You",
      "Alex",
      "Blair",
      "Casey",
      "Devon",
      "Emery",
      "Frankie",
      "Gray",
    ];
    const { container } = render(
      <TableSetupPreview names={names} title="Eight-player table preview" />,
    );

    const preview = screen.getByRole("region", {
      name: "Eight-player table preview",
    });
    expect(within(preview).getByText("8 seats")).toBeInTheDocument();
    expect(within(preview).getAllByRole("listitem")).toHaveLength(8);
    for (const name of names) {
      expect(within(preview).getByText(name)).toBeInTheDocument();
    }

    expect(within(preview).queryByRole("button")).not.toBeInTheDocument();
    expect(within(preview).queryByRole("link")).not.toBeInTheDocument();
    expect(container.querySelector(".setup-preview__center")).toHaveAttribute(
      "aria-hidden",
      "true",
    );

    await expectNoAccessibilityViolations(container);
  });
});
