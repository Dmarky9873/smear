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
      Setting the table…
    </main>
  );
}

export default function App() {
  const [hash, setHash] = useState(() => window.location.hash);
  const view = viewFromHash(hash);
  const mode = new URLSearchParams(hash.split("?")[1]).get("mode");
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
    const titles: Record<PublicPage, string> = {
      home: "Play Smear — Gather around the table",
      play:
        mode === "bots" ? "Play with bots · Smear" :
        mode === "host" ? "Host a table · Smear" :
        mode === "join" ? "Join a table · Smear" : "Choose a table · Smear",
      learn: "Learn Smear",
      "learn/tutorial": "How to play · Smear",
      "learn/practice": "Practice · Smear",
      donate: "Support Smear",
    };
    document.title = titles[view];
  }, [hash, mode, view]);

  if (view === "home") {
    return <LandingPage {...navigation} />;
  }

  let content: ReactNode;
  if (view === "play") {
    content = <PlayApp key={hash} mode={mode} {...navigation} />;
  } else if (view === "learn") {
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
        onNavigateDonate={navigation.onNavigateDonate}
      />
      <Suspense fallback={<RouteLoading />}>{content}</Suspense>
    </>
  );
}
