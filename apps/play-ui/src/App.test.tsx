import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";
import { LandingPage } from "./pages/LandingPage";
import { expectNoAccessibilityViolations } from "./test/accessibility";

vi.mock("./LegacyApp", () => ({
  default: () => <main>Play route loaded</main>,
}));

describe("public application chrome", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
  });

  it("presents Play as the primary route and keeps Support in the footer", async () => {
    const { container } = render(<App />);

    expect(
      screen.getByRole("heading", { name: /pull up a chair/i, level: 1 }),
    ).toBeInTheDocument();

    const primaryNavigation = screen.getByRole("navigation", {
      name: "Primary navigation",
    });
    const playLink = within(primaryNavigation).getByRole("link", {
      name: /play/i,
    });
    const learnLink = within(primaryNavigation).getByRole("link", {
      name: /learn/i,
    });

    expect(playLink).toHaveAttribute("href", "#play");
    expect(learnLink).toHaveAttribute("href", "#learn");
    expect(
      within(screen.getByRole("banner")).getByRole("link", {
        name: "Smear home",
      }),
    ).toHaveAttribute("aria-current", "page");

    const footerNavigation = screen.getByRole("navigation", {
      name: "Footer navigation",
    });
    expect(
      within(footerNavigation).getByRole("link", { name: "Support Smear" }),
    ).toHaveAttribute("href", "#donate");

    await expectNoAccessibilityViolations(container);
  });

  it("moves from the landing page to the lazy play route through hash navigation", async () => {
    const user = userEvent.setup();
    render(<App />);

    const primaryNavigation = screen.getByRole("navigation", {
      name: "Primary navigation",
    });
    await user.click(
      within(primaryNavigation).getByRole("link", { name: /play/i }),
    );

    expect(window.location.hash).toBe("#play");
    window.dispatchEvent(new HashChangeEvent("hashchange"));

    await waitFor(() => {
      expect(screen.getByText("Play route loaded")).toBeInTheDocument();
    });
  });

  it("uses the supplied navigation handlers for header and footer links", async () => {
    const user = userEvent.setup();
    const onNavigateHome = vi.fn();
    const onNavigatePlay = vi.fn();
    const onNavigateLearn = vi.fn();
    const onNavigateDonate = vi.fn();

    render(
      <LandingPage
        onNavigateHome={onNavigateHome}
        onNavigatePlay={onNavigatePlay}
        onNavigateLearn={onNavigateLearn}
        onNavigateDonate={onNavigateDonate}
      />,
    );

    const primaryNavigation = screen.getByRole("navigation", {
      name: "Primary navigation",
    });
    await user.click(
      within(primaryNavigation).getByRole("link", { name: /learn/i }),
    );
    await user.click(
      within(
        screen.getByRole("navigation", { name: "Footer navigation" }),
      ).getByRole("link", { name: "Support Smear" }),
    );

    expect(onNavigateLearn).toHaveBeenCalledOnce();
    expect(onNavigateDonate).toHaveBeenCalledOnce();
    expect(onNavigateHome).not.toHaveBeenCalled();
    expect(onNavigatePlay).not.toHaveBeenCalled();
  });
});
