import { lazy, Suspense, useEffect, useState, type ReactNode } from "react";

import { PageHeader, type PublicPage } from "./components/chrome";
import { LandingPage } from "./pages/LandingPage";

const PlayApp = lazy(() => import("./LegacyApp"));
const LearnPage = lazy(() =>
  import("./pages/learning/LearnPage").then((module) => ({
    default: module.LearnPage,
  })),
);
const TutorialPage = lazy(() =>
  import("./pages/learning/TutorialPage").then((module) => ({
    default: module.TutorialPage,
  })),
);
const PracticePage = lazy(() =>
  import("./pages/learning/PracticePage").then((module) => ({
    default: module.PracticePage,
  })),
);
const DonationPage = lazy(() =>
  import("./pages/donation/DonationPage").then((module) => ({
    default: module.DonationPage,
  })),
);

function viewFromHash(hash: string): PublicPage {
  const route = hash.split("?")[0];
  if (route === "#play") return "play";
  if (route === "#learn") return "learn";
  if (route === "#learn/tutorial") return "learn/tutorial";
  if (route === "#learn/practice") return "learn/practice";
  if (route === "#donate") return "donate";
  return "home";
}

function navigateTo(view: PublicPage) {
  const nextHash = view === "home" ? "" : `#${view}`;
  if (window.location.hash !== nextHash) {
    window.location.hash = nextHash;
  }
}

function RouteLoading() {
  return (
    <main id="main-content" className="route-loading" aria-live="polite" aria-busy="true">
      <img src="/logo.svg" alt="" aria-hidden="true" />
      <div>
        <strong>Pulling up a chair</strong>
        <span>Setting the table…</span>
      </div>
    </main>
  );
}

export default function App() {
  const [hash, setHash] = useState(() => window.location.hash);
  const view = viewFromHash(hash);
  const navigation = {
    onNavigateHome: () => navigateTo("home"),
    onNavigatePlay: () => navigateTo("play"),
    onNavigateLearn: () => navigateTo("learn"),
    onNavigateDonate: () => navigateTo("donate"),
  };

  useEffect(() => {
    const handleHashChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0 });
  }, [hash]);

  if (view === "home") {
    return <LandingPage {...navigation} />;
  }

  if (view === "play") {
    return (
      <Suspense fallback={<RouteLoading />}>
        <PlayApp />
      </Suspense>
    );
  }

  let content: ReactNode;
  if (view === "learn") {
    content = (
      <LearnPage
        {...navigation}
        onChoosePractice={() => navigateTo("learn/practice")}
        onChooseTutorial={() => navigateTo("learn/tutorial")}
      />
    );
  } else if (view === "learn/tutorial") {
    content = (
      <TutorialPage
        {...navigation}
        onChoosePractice={() => navigateTo("learn/practice")}
      />
    );
  } else if (view === "learn/practice") {
    content = <PracticePage {...navigation} />;
  } else {
    content = <DonationPage {...navigation} />;
  }

  return (
    <>
      <PageHeader
        activePage={view}
        className="legacy-global-header"
        onNavigateHome={navigation.onNavigateHome}
        onNavigatePlay={navigation.onNavigatePlay}
        onNavigateLearn={navigation.onNavigateLearn}
        actions={
          <a
            className="legacy-support-link"
            href="#donate"
            aria-current={view === "donate" ? "page" : undefined}
            onClick={(event) => {
              event.preventDefault();
              navigation.onNavigateDonate();
            }}
          >
            Support
          </a>
        }
      />
      <Suspense fallback={<RouteLoading />}>{content}</Suspense>
    </>
  );
}
