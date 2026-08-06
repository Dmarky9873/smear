import { useState } from "react";

import { BrandLogo, SiteFooter } from "../../components/chrome";
import { TutorialLessonContent, TutorialQuestion } from "./TutorialContent";
import {
  TUTORIAL_LESSONS,
  type TutorialLessonId,
} from "./tutorialData";
import type { LearningNavigationProps } from "./types";

type TutorialPageProps = LearningNavigationProps & {
  onChoosePractice: () => void;
};

export function TutorialPage({
  onNavigateHome,
  onNavigatePlay,
  onNavigateLearn,
  onNavigateDonate,
  onChoosePractice,
}: TutorialPageProps) {
  const [lessonIndex, setLessonIndex] = useState(0);
  const [unlockedIndex, setUnlockedIndex] = useState(0);
  const [answers, setAnswers] = useState<
    Partial<Record<TutorialLessonId, number>>
  >({});
  const [hasCompletedTutorial, setHasCompletedTutorial] = useState(false);
  const lesson = TUTORIAL_LESSONS[lessonIndex];
  const selectedAnswer = answers[lesson.id];
  const answerIsCorrect =
    selectedAnswer !== undefined &&
    lesson.answers[selectedAnswer]?.isCorrect === true;
  const isLastLesson = lessonIndex === TUTORIAL_LESSONS.length - 1;
  const progressPercent = Math.round(
    ((lessonIndex + (answerIsCorrect ? 1 : 0)) / TUTORIAL_LESSONS.length) *
      100,
  );

  function handleContinue() {
    if (!answerIsCorrect) {
      return;
    }
    if (isLastLesson) {
      setHasCompletedTutorial(true);
      return;
    }

    const nextIndex = lessonIndex + 1;
    setUnlockedIndex((current) => Math.max(current, nextIndex));
    setLessonIndex(nextIndex);
  }

  return (
    <main id="main-content" className="public-shell tutorial-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Learn / Tutorial</span>
            <h1>How to play Smear</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onNavigateLearn}>
            Learn
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigatePlay}>
            Play
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateDonate}
          >
            Donate
          </button>
        </div>
      </section>

      <section className="tutorial-layout">
        <aside className="tutorial-sidebar" aria-label="Tutorial lessons">
          <div>
            <span className="eyebrow">Progress</span>
            <strong>{progressPercent}% complete</strong>
          </div>
          <div className="tutorial-progress-track" aria-hidden="true">
            <span style={{ width: `${progressPercent}%` }} />
          </div>
          <nav className="tutorial-step-list">
            {TUTORIAL_LESSONS.map((item, index) => {
              const selected = index === lessonIndex;
              const lessonAnswer = answers[item.id];
              const completed =
                lessonAnswer !== undefined &&
                item.answers[lessonAnswer]?.isCorrect === true;

              return (
                <button
                  key={item.id}
                  type="button"
                  className={[
                    "tutorial-step-button",
                    selected ? "is-selected" : "",
                    completed ? "is-complete" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={() => setLessonIndex(index)}
                  disabled={index > unlockedIndex}
                  aria-current={selected ? "step" : undefined}
                >
                  <span>{item.eyebrow}</span>
                  <strong>{item.title}</strong>
                </button>
              );
            })}
          </nav>
        </aside>

        <article className="tutorial-content">
          <header className="tutorial-content__header">
            <span className="eyebrow">{lesson.eyebrow}</span>
            <h2>{lesson.title}</h2>
            <p>{lesson.overview}</p>
          </header>

          <TutorialLessonContent lessonId={lesson.id} />

          <TutorialQuestion
            lesson={lesson}
            selectedAnswer={selectedAnswer}
            onSelectAnswer={(answerIndex) =>
              setAnswers((current) => ({
                ...current,
                [lesson.id]: answerIndex,
              }))
            }
          />

          {hasCompletedTutorial && isLastLesson ? (
            <section className="tutorial-complete" aria-live="polite">
              <span className="eyebrow">Tutorial complete</span>
              <h3>You are ready to play a round.</h3>
              <p>
                Use Practice to check individual decisions against a bot, or
                open a table and put the full round together.
              </p>
              <div className="tutorial-complete__actions">
                <button
                  type="button"
                  className="cta-button"
                  onClick={onChoosePractice}
                >
                  Practice positions
                </button>
                <button
                  type="button"
                  className="ghost-button"
                  onClick={onNavigatePlay}
                >
                  Play Smear
                </button>
              </div>
            </section>
          ) : null}

          <div className="tutorial-controls">
            <button
              type="button"
              className="ghost-button"
              onClick={() => setLessonIndex((current) => current - 1)}
              disabled={lessonIndex === 0}
            >
              Previous lesson
            </button>
            <button
              type="button"
              className="cta-button"
              onClick={handleContinue}
              disabled={!answerIsCorrect || (isLastLesson && hasCompletedTutorial)}
            >
              {isLastLesson ? "Finish tutorial" : "Next lesson"}
            </button>
          </div>
        </article>
      </section>

      <SiteFooter />
    </main>
  );
}
