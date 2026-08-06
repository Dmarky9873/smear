import "./chrome.css";

import {
  PUBLIC_PAGE_HREFS,
  navigateWithFallback,
  type PublicNavigationHandlers,
  type PublicPage,
} from "./navigation";

export type PrimaryNavProps = Pick<
  PublicNavigationHandlers,
  "onNavigatePlay" | "onNavigateLearn"
> & {
  activePage?: PublicPage;
  className?: string;
};

export function PrimaryNav({
  activePage,
  className = "",
  onNavigatePlay,
  onNavigateLearn,
}: PrimaryNavProps) {
  const playIsActive = activePage === "play";
  const learnIsActive = activePage?.startsWith("learn") ?? false;

  return (
    <nav
      className={["smear-primary-nav", className].filter(Boolean).join(" ")}
      aria-label="Primary navigation"
    >
      <a
        className="smear-primary-nav__link smear-primary-nav__link--play"
        href={PUBLIC_PAGE_HREFS.play}
        aria-current={playIsActive ? "page" : undefined}
        onClick={(event) => navigateWithFallback(event, onNavigatePlay)}
      >
        <span className="smear-primary-nav__icon" aria-hidden="true">
          ♠
        </span>
        Play
      </a>
      <a
        className="smear-primary-nav__link smear-primary-nav__link--learn"
        href={PUBLIC_PAGE_HREFS.learn}
        aria-current={learnIsActive ? "page" : undefined}
        onClick={(event) => navigateWithFallback(event, onNavigateLearn)}
      >
        <span className="smear-primary-nav__icon" aria-hidden="true">
          ◇
        </span>
        Learn
      </a>
    </nav>
  );
}
