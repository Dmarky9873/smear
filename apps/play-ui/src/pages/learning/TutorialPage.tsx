import { useEffect, useRef, useState } from "react";

import { SiteFooter } from "../../components/chrome";
import { TutorialLessonContent, TutorialQuestion } from "./TutorialContent";
import { TUTORIAL_LESSONS, type TutorialLessonId } from "./tutorialData";
import type { LearningNavigationProps } from "./types";
import "./learn.css";

type TutorialPageProps = LearningNavigationProps & {
  onChoosePractice: () => void;
};

export function TutorialPage({
  onChoosePractice,
  ...navigation
}: TutorialPageProps) {
  const [lessonIndex, setLessonIndex] = useState(0);
  const [unlockedIndex, setUnlockedIndex] = useState(0);
  const [answers, setAnswers] = useState<
    Partial<Record<TutorialLessonId, number>>
  >({});
  const [hasCompletedTutorial, setHasCompletedTutorial] = useState(false);
  const lesson = TUTORIAL_LESSONS[lessonIndex];
  const selectedAnswer = answers[lesson.id];
  const answerIsCorrect = selectedAnswer !== undefined && lesson.answers[selectedAnswer].isCorrect;
  const lessonCount = TUTORIAL_LESSONS.length;
  const newestLesson = TUTORIAL_LESSONS[unlockedIndex];
  const newestAnswer = answers[newestLesson.id];
  // Reviewing an earlier question should never undo completed lessons.
  const newestPassed = newestAnswer !== undefined && newestLesson.answers[newestAnswer].isCorrect;
  const completedCount = hasCompletedTutorial ? lessonCount : unlockedIndex + Number(newestPassed);
  const isLastLesson = lessonIndex === lessonCount - 1;
  const heading = useRef<HTMLHeadingElement>(null);
  const previousLesson = useRef(lessonIndex);

  // Keep the beginning of the new lesson in view when advancing from the quiz.
  useEffect(() => {
    if (lessonIndex !== previousLesson.current) {
      previousLesson.current = lessonIndex;
      heading.current?.focus({ preventScroll: true });
      window.scrollTo({ top: 0, left: 0 });
    }
  }, [lessonIndex]);

  function handleContinue() {
    if (!answerIsCorrect) return;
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
          <div>
            <span className="eyebrow">Learn</span>
            <h1>How to play Smear</h1>
          </div>
        </div>
      </section>

      <section className="tutorial-layout">
        <aside className="tutorial-sidebar" aria-label="Tutorial lessons">
          <div>
            <span className="eyebrow">Lessons</span>
            <strong>{completedCount} of {lessonCount} complete</strong>
          </div>
          <div className="tutorial-progress-track" aria-hidden="true">
            <span style={{ width: `${100 * completedCount / lessonCount}%` }} />
          </div>
          <nav className="tutorial-step-list" aria-label="Choose a lesson">
            {TUTORIAL_LESSONS.map((item, index) => (
              <button
                key={item.id}
                type="button"
                className="tutorial-step-button"
                onClick={() => setLessonIndex(index)}
                disabled={index > unlockedIndex}
                aria-current={index === lessonIndex ? "step" : undefined}
              >
                <span>{index < completedCount ? "✓" : index + 1}</span>
                <strong>{item.title}</strong>
              </button>
            ))}
          </nav>
          <select
            aria-label="Choose a lesson"
            className="tutorial-step-select"
            value={lessonIndex}
            onChange={(event) => setLessonIndex(Number(event.target.value))}
          >
            {TUTORIAL_LESSONS.map((item, index) => (
              <option key={item.id} value={index} disabled={index > unlockedIndex}>
                {index + 1}. {item.title}
              </option>
            ))}
          </select>
        </aside>

        <article className="tutorial-content">
          <header className="tutorial-content__header">
            <span className="eyebrow">{lesson.eyebrow}</span>
            <h2 ref={heading} tabIndex={-1}>{lesson.title}</h2>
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

          {hasCompletedTutorial && isLastLesson && answerIsCorrect ? (
            <section className="tutorial-complete" aria-live="polite">
              <span className="eyebrow">Tutorial complete</span>
              <h3>You’re ready for the table.</h3>
              <div className="tutorial-complete__actions">
                <button type="button" className="cta-button" onClick={onChoosePractice}>
                  Practice a hand
                </button>
                <button type="button" className="ghost-button" onClick={navigation.onNavigatePlay}>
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

      <SiteFooter {...navigation} />
    </main>
  );
}
