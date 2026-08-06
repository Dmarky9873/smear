import {
  PageHeader,
  SiteFooter,
  type PublicNavigationHandlers,
} from "../components/chrome";

import "./landing-page.css";

type LandingPageProps = Required<PublicNavigationHandlers>;

function ActionLink({
  children,
  className = "",
  description,
  eyebrow,
  href,
  onClick,
}: {
  children: string;
  className?: string;
  description: string;
  eyebrow: string;
  href: string;
  onClick: () => void;
}) {
  return (
    <a
      className={["home-choice", className].filter(Boolean).join(" ")}
      href={href}
      onClick={(event) => {
        event.preventDefault();
        onClick();
      }}
    >
      <span className="home-choice__eyebrow">{eyebrow}</span>
      <strong>{children}</strong>
      <span>{description}</span>
      <span className="home-choice__arrow" aria-hidden="true">
        →
      </span>
    </a>
  );
}

function TabletopPreview() {
  return (
    <div className="home-tabletop" aria-hidden="true">
      <div className="home-tabletop__felt">
        <span className="home-tabletop__player home-tabletop__player--top">N</span>
        <span className="home-tabletop__player home-tabletop__player--left">W</span>
        <span className="home-tabletop__player home-tabletop__player--right">E</span>
        <span className="home-tabletop__player home-tabletop__player--you">You</span>
        <div className="home-tabletop__trick">
          <span className="home-mini-card home-mini-card--heart">A<span>♥</span></span>
          <span className="home-mini-card home-mini-card--club">10<span>♣</span></span>
          <span className="home-mini-card home-mini-card--diamond">J<span>♦</span></span>
        </div>
        <div className="home-tabletop__hand">
          <span className="home-hand-card">♠</span>
          <span className="home-hand-card">♦</span>
          <span className="home-hand-card">♣</span>
          <span className="home-hand-card">♥</span>
          <span className="home-hand-card home-hand-card--joker">★</span>
        </div>
      </div>
      <div className="home-tabletop__score">
        <span><i /> Us <strong>12</strong></span>
        <span><i /> Them <strong>9</strong></span>
        <small>First to 21</small>
      </div>
    </div>
  );
}

export function LandingPage(navigation: LandingPageProps) {
  return (
    <div className="home-page">
      <PageHeader
        activePage="home"
        onNavigateHome={navigation.onNavigateHome}
        onNavigatePlay={navigation.onNavigatePlay}
        onNavigateLearn={navigation.onNavigateLearn}
      />

      <main id="main-content" className="home-main">
        <section className="home-hero">
          <div className="home-hero__copy">
            <span className="home-kicker">
              <span aria-hidden="true">♥</span> A prairie card game for everyone
            </span>
            <h1>Pull up a chair.<br />Let’s play Smear.</h1>
            <p>
              Bid bravely, call trump, and race to 21 with family, friends,
              or a table full of friendly computer players.
            </p>
            <div className="home-hero__actions">
              <a
                className="home-primary-action"
                href="#play"
                onClick={(event) => {
                  event.preventDefault();
                  navigation.onNavigatePlay();
                }}
              >
                Play now <span aria-hidden="true">→</span>
              </a>
              <a
                className="home-secondary-action"
                href="#learn"
                onClick={(event) => {
                  event.preventDefault();
                  navigation.onNavigateLearn();
                }}
              >
                New to Smear? Learn the rules
              </a>
            </div>
            <ul className="home-proof" aria-label="Game highlights">
              <li><span aria-hidden="true">♣</span> 3–8 players</li>
              <li><span aria-hidden="true">♦</span> Play solo or in teams</li>
              <li><span aria-hidden="true">★</span> Learn as you go</li>
            </ul>
          </div>
          <TabletopPreview />
        </section>

        <section className="home-paths" aria-labelledby="home-paths-heading">
          <div className="home-section-heading">
            <span className="home-kicker">Choose your table</span>
            <h2 id="home-paths-heading">There’s room for every kind of player.</h2>
          </div>
          <div className="home-choice-grid">
            <ActionLink
              className="home-choice--play"
              description="Set your seats and start a relaxed game against computer players."
              eyebrow="Quickest start"
              href="#play"
              onClick={navigation.onNavigatePlay}
            >
              Play with bots
            </ActionLink>
            <ActionLink
              className="home-choice--friends"
              description="Create a room, share the short code, and gather everyone around."
              eyebrow="Family table"
              href="#play"
              onClick={navigation.onNavigatePlay}
            >
              Host or join friends
            </ActionLink>
            <ActionLink
              className="home-choice--learn"
              description="Take the guided tutorial, then compare choices with the best bot."
              eyebrow="First time?"
              href="#learn"
              onClick={navigation.onNavigateLearn}
            >
              Learn and practice
            </ActionLink>
          </div>
        </section>

        <section className="home-story">
          <div className="home-story__pip" aria-hidden="true">♦</div>
          <div>
            <span className="home-kicker">A family game, brought online</span>
            <h2>Small rules. Big table talk.</h2>
          </div>
          <p>
            Smear is quick to learn and full of lively choices. The tutorial
            teaches the house rules from the beginning, and every computer
            opponent plays with the same hidden information a person would.
          </p>
        </section>
      </main>

      <SiteFooter {...navigation} />
    </div>
  );
}
