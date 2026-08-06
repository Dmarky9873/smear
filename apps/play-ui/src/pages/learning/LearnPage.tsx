import { BrandLogo, SiteFooter } from "../../components/chrome";
import type { LearningNavigationProps } from "./types";

type LearnPageProps = LearningNavigationProps & {
  onChoosePractice: () => void;
  onChooseTutorial: () => void;
};

export function LearnPage({
  onNavigateHome,
  onNavigatePlay,
  onNavigateDonate,
  onChoosePractice,
  onChooseTutorial,
}: LearnPageProps) {
  return (
    <main id="main-content" className="public-shell learn-menu-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Learn</span>
            <h1>Learn Smear</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigatePlay}>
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

      <section className="learn-menu-intro">
        <span className="eyebrow">Choose a path</span>
        <h2>Start with the rules or test your decisions</h2>
        <p>
          Tutorial is designed for a first-time player. Practice drops you into
          auction and card-play positions once you understand the table.
        </p>
      </section>

      <section className="learn-mode-grid" aria-label="Learning modes">
        <button
          type="button"
          className="learn-mode-card learn-mode-card--featured"
          onClick={onChooseTutorial}
        >
          <span className="eyebrow">Start here</span>
          <h2>Tutorial</h2>
          <p>
            Learn the deck, bidding, trump, legal plays, scoring, and how to
            win a match in eight guided lessons.
          </p>
          <strong>Begin tutorial</strong>
        </button>
        <button
          type="button"
          className="learn-mode-card"
          onClick={onChoosePractice}
        >
          <span className="eyebrow">Already know the rules?</span>
          <h2>Practice</h2>
          <p>
            Make a bid or play a card in a generated position, then compare
            your decision with a selected bot.
          </p>
          <strong>Practice positions</strong>
        </button>
      </section>

      <SiteFooter />
    </main>
  );
}
