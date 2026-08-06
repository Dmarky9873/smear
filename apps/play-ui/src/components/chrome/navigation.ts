import type { MouseEvent } from "react";

export type PublicPage =
  | "home"
  | "play"
  | "learn"
  | "learn/tutorial"
  | "learn/practice"
  | "donate";

export type PublicNavigationHandlers = {
  onNavigateHome?: () => void;
  onNavigatePlay?: () => void;
  onNavigateLearn?: () => void;
  onNavigateDonate?: () => void;
};

export const PUBLIC_PAGE_HREFS = {
  home: "#",
  play: "#play",
  learn: "#learn",
  donate: "#donate",
} as const;

export function navigateWithFallback(
  event: MouseEvent<HTMLAnchorElement>,
  onNavigate?: () => void,
) {
  if (!onNavigate) {
    return;
  }

  event.preventDefault();
  onNavigate();
}
