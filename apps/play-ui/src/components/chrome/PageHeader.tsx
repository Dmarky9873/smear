import type { ReactNode } from "react";

import "./chrome.css";

import { BrandLogo } from "./BrandLogo";
import { PrimaryNav } from "./PrimaryNav";
import {
  PUBLIC_PAGE_HREFS,
  navigateWithFallback,
  type PublicNavigationHandlers,
  type PublicPage,
} from "./navigation";

export type PageHeaderProps = PublicNavigationHandlers & {
  activePage?: PublicPage;
  actions?: ReactNode;
  className?: string;
  skipLinkTarget?: string;
};

export function PageHeader({
  activePage,
  actions,
  className = "",
  skipLinkTarget = "#main-content",
  onNavigateHome,
  onNavigatePlay,
  onNavigateLearn,
  onNavigateDonate,
}: PageHeaderProps) {
  return (
    <header
      className={["smear-page-header", className].filter(Boolean).join(" ")}
    >
      <a
        className="smear-skip-link"
        href={skipLinkTarget}
        onClick={(event) => {
          // Hash changes navigate to a different page in this app.
          const main = document.getElementById(skipLinkTarget.slice(1));
          if (!main) return;
          event.preventDefault();
          main.tabIndex = -1;
          main.focus({ preventScroll: true });
          main.scrollIntoView({ block: "start" });
        }}
      >
        Skip to main content
      </a>
      <div className="smear-page-header__inner">
        <a
          className="smear-page-header__home"
          href={PUBLIC_PAGE_HREFS.home}
          aria-label="Smear home"
          aria-current={activePage === "home" ? "page" : undefined}
          onClick={(event) => navigateWithFallback(event, onNavigateHome)}
        >
          <BrandLogo variant="wordmark" />
        </a>
        <div className="smear-page-header__tools">
          <PrimaryNav
            activePage={activePage}
            onNavigatePlay={onNavigatePlay}
            onNavigateLearn={onNavigateLearn}
          />
          <a
            className="smear-support"
            aria-current={activePage === "donate" ? "page" : undefined}
            href={PUBLIC_PAGE_HREFS.donate}
            onClick={(event) => navigateWithFallback(event, onNavigateDonate)}
          >
            Support
          </a>
          <a className="smear-join" href="#play?mode=join" aria-label="Join a table">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M14 4h5a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-5M3 12h12m-5-5 5 5-5 5" />
            </svg>
            <span>Join<span className="join-detail"> a table</span></span>
          </a>
          {actions ? (
            <div className="smear-page-header__actions">{actions}</div>
          ) : null}
        </div>
      </div>
    </header>
  );
}
