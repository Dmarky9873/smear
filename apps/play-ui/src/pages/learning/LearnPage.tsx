import { SiteFooter } from "../../components/chrome";
import type { LearningNavigationProps } from "./types";

type LearnPageProps = LearningNavigationProps & {
  onChoosePractice: () => void;
  onChooseTutorial: () => void;
};

export function LearnPage({
  onChoosePractice,
  onChooseTutorial,
  ...navigation
}: LearnPageProps) {
  return (
    <main id="main-content" className="public-shell landing-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <div>
            <span className="eyebrow">Learn</span>
            <h1>Learn Smear</h1>
          </div>
        </div>
      </section>

      <section className="landing-choice-grid" aria-label="Learning modes">
        <button type="button" className="landing-choice" onClick={onChooseTutorial}>
          <span aria-hidden="true" className="choice-suit">♠</span>
          <span className="choice-copy">
            <strong>How to play</strong>
            <span>Learn the rules, from the first deal to the winning bid, in eight short lessons.</span>
          </span>
        </button>
        <button type="button" className="landing-choice" onClick={onChoosePractice}>
          <span aria-hidden="true" className="choice-suit">♦</span>
          <span className="choice-copy">
            <strong>Practice a hand</strong>
            <span>Make a bid or play a card, then compare your move with Shmir or another bot.</span>
          </span>
        </button>
      </section>

      <SiteFooter {...navigation} />
    </main>
  );
}
