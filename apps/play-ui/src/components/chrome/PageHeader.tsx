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

export type PageHeaderProps = Pick<
  PublicNavigationHandlers,
  "onNavigateHome" | "onNavigatePlay" | "onNavigateLearn"
> & {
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
}: PageHeaderProps) {
  return (
    <header
      className={["smear-page-header", className].filter(Boolean).join(" ")}
    >
      <a className="smear-skip-link" href={skipLinkTarget}>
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
          {actions ? (
            <div className="smear-page-header__actions">{actions}</div>
          ) : null}
        </div>
      </div>
    </header>
  );
}
