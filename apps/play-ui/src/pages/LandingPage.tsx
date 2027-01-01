import { CardFace } from "../components/CardFace";
import {
  PageHeader,
  SiteFooter,
  type PublicNavigationHandlers,
} from "../components/chrome";
import { navigateWithFallback } from "../components/chrome/navigation";

import "./landing-page.css";

type LandingPageProps = Required<PublicNavigationHandlers>;

function Deal() {
  return (
    <div className="deal" aria-hidden="true">
      <svg className="deal-flourish" viewBox="0 0 600 500" fill="currentColor">
        <defs>
          <path id="glint" d="M0-18C2-4 3-2 14 0 3 2 2 4 0 18-2 4-3 2-14 0-3-2-2-4 0-18Z" />
        </defs>
        <g fill="none" stroke="currentColor" strokeLinecap="round">
          <path d="M111 111Q87 83 72 80M126 96l-11-31m26 27 3-15M508 101l16-24m-2 36 36-20m-27 34 16-1" strokeWidth="3.6" />
          <path d="M38 320q25 76 101 122m-82-62q13 25 36 43m349 32q85-21 119-90m-20 11q12-17 17-34" strokeWidth="2" />
        </g>
        <use href="#glint" x="29" y="120" />
        <use href="#glint" x="201" y="36" transform="translate(100 18) scale(.5)" />
        <use href="#glint" x="464" y="48" />
        <use href="#glint" x="576" y="293" />
        <use href="#glint" x="244" y="463" />
        <circle cx="219" cy="452" r="3" />
        <circle cx="444" cy="61" r="3" />
      </svg>
      <CardFace suit="D" rank="J" className="deal-card deal-jack" />
      <CardFace suit="S" rank="A" className="deal-card deal-ace" />
      <CardFace suit="H" rank="K" className="deal-card deal-king" />
    </div>
  );
}

const paths = [
  {
    href: "#play?mode=bots",
    icon: "bot",
    title: "Play with bots",
    text: "Take on Shmir or pick a different opponent for each seat.",
  },
  {
    href: "#play?mode=host",
    icon: "table",
    title: "Host a table",
    text: "Pick your teams and share a private code with friends.",
  },
  {
    href: "#learn/practice",
    icon: "cards",
    title: "Practice a hand",
    text: "Try a bid or play a card, then compare your move with Shmir’s.",
  },
];

export function LandingPage(navigation: LandingPageProps) {
  return (
    <div className="home-page">
      <PageHeader activePage="home" {...navigation} />
      <main id="main-content">
        <section className="invitation" aria-labelledby="invitation-heading">
          <div className="invitation-inner">
            <div className="invitation-copy">
              <div className="invitation-suits" aria-hidden="true">
                <span>♠</span><span>♥</span><span>♣</span><span>♦</span>
              </div>
              <h1 id="invitation-heading">
                Pull up a chair.<br />
                Play <span>Smear.</span>
              </h1>
              <p>
                A prairie card game for 3–8 players. Bid, call trump,
                and race to 21 with friends or bots.
              </p>
              <div className="invitation-links">
                <a
                  className="deal-link"
                  href="#play"
                  onClick={(event) => navigateWithFallback(event, navigation.onNavigatePlay)}
                >
                  Play now
                </a>
                <a className="rules-link" href="#learn/tutorial">
                  <svg viewBox="0 0 24 24" stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinejoin="round" aria-hidden="true">
                    <path d="M12 6C9 4 5 3.5 2 4v15q6-1 10 1.5Q16 18 22 19V4c-3-.5-7 0-10 2Zm0 0v14" />
                  </svg>
                  How to play
                </a>
              </div>
            </div>
            <Deal />
          </div>
        </section>
        <nav className="table-paths" aria-label="Ways to play">
          {paths.map(({ href, icon, title, text }) => (
            <a key={href} href={href}>
              <img src={`/${icon}.svg`} alt="" width="86" height="72" />
              <div>
                <h2>{title}</h2>
                <p>{text}</p>
              </div>
            </a>
          ))}
        </nav>
      </main>
      <SiteFooter {...navigation} />
    </div>
  );
}
