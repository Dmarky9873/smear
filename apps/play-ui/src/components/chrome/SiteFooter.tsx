import type { ReactNode } from "react";

import "./chrome.css";

import { BrandLogo } from "./BrandLogo";
import {
  PUBLIC_PAGE_HREFS,
  navigateWithFallback,
  type PublicNavigationHandlers,
} from "./navigation";

export type SiteFooterProps = PublicNavigationHandlers & {
  children?: ReactNode;
  className?: string;
  contactEmail?: string;
  credit?: string;
};

export function SiteFooter({
  children,
  className = "",
  contactEmail = "support@play-smear.com",
  credit = "Made with care by Daniel Markusson",
  onNavigateHome,
  onNavigatePlay,
  onNavigateLearn,
  onNavigateDonate,
}: SiteFooterProps) {
  return (
    <footer
      className={["smear-site-footer", className].filter(Boolean).join(" ")}
    >
      <div className="smear-site-footer__inner">
        <div className="smear-site-footer__identity">
          <a
            className="smear-site-footer__home"
            href={PUBLIC_PAGE_HREFS.home}
            aria-label="Smear home"
            onClick={(event) => navigateWithFallback(event, onNavigateHome)}
          >
            <BrandLogo
              variant="wordmark"
              tagline="Pull up a chair"
              loading="lazy"
            />
          </a>
          <p>Friendly games, clear rules, and room for everyone.</p>
        </div>

        <nav className="smear-site-footer__nav" aria-label="Footer navigation">
          <a
            href={PUBLIC_PAGE_HREFS.play}
            onClick={(event) => navigateWithFallback(event, onNavigatePlay)}
          >
            Play
          </a>
          <a
            href={PUBLIC_PAGE_HREFS.learn}
            onClick={(event) => navigateWithFallback(event, onNavigateLearn)}
          >
            Learn
          </a>
          <a
            href={PUBLIC_PAGE_HREFS.donate}
            onClick={(event) => navigateWithFallback(event, onNavigateDonate)}
          >
            Support Smear
          </a>
          <a href={`mailto:${contactEmail}`}>Contact</a>
        </nav>

        {children ? (
          <div className="smear-site-footer__extra">{children}</div>
        ) : null}

        <p className="smear-site-footer__credit">{credit}</p>
      </div>
    </footer>
  );
}
