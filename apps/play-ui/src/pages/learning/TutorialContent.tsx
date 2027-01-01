import { PlayingCard } from "../../components/PlayingCard";

import {
  TUTORIAL_CARDS,
  type TutorialLesson,
  type TutorialLessonId,
} from "./tutorialData";

type TutorialCardPlayProps = {
  cardCode: string;
  label: string;
  isTrump?: boolean;
  disabled?: boolean;
};

function TutorialCardPlay({
  cardCode,
  label,
  isTrump = false,
  disabled = false,
}: TutorialCardPlayProps) {
  return (
    <div className="tutorial-card-play">
      <span>{label}</span>
      <PlayingCard
        card={TUTORIAL_CARDS[cardCode]}
        compact
        isTrump={isTrump}
        disabled={disabled}
      />
    </div>
  );
}
export function TutorialLessonContent({ lessonId }: { lessonId: TutorialLessonId }) {
  if (lessonId === "welcome") {
    return (
      <>
        <p className="tutorial-lead">
          Smear is a trick-taking game for 3 to 8 players. For a first game,
          try four players in two teams. Partners share a score. You can also
          play without teams.
        </p>
        <div className="tutorial-rule-grid">
          <article>
            <strong>Goal</strong>
            <span>Win a bid and reach 21 points.</span>
          </article>
          <article>
            <strong>Hand</strong>
            <span>Each player gets six cards.</span>
          </article>
          <article>
            <strong>Round</strong>
            <span>Bid once, then play six tricks.</span>
          </article>
        </div>
        <div className="tutorial-card-example tutorial-intro">
          <div>
            <h3>What is a trick?</h3>
            <p>
              Everyone plays one card. Here the ace wins all four diamonds.
              Its owner leads the next trick.
            </p>
          </div>
          <div className="tutorial-intro__cards">
            {["10D", "KD", "AD", "9D"].map((code) => (
              <PlayingCard key={code} card={TUTORIAL_CARDS[code]} compact />
            ))}
          </div>
        </div>
      </>
    );
  }

  if (lessonId === "deck") {
    return (
      <>
        <p className="tutorial-lead">
          Start with a standard deck and two jokers. Remove cards below the
          lowest rank for your table, shuffle and deal six cards to each
          player. Leave the rest face down.
        </p>
        <p>
          In a four-player game, keep the <strong>9, 10, J, Q, K and A</strong> of
          each suit, plus both jokers. Aces are high.
        </p>
        <div className="tutorial-table-wrap">
          <table className="tutorial-data-table">
            <caption>Which cards to keep</caption>
            <thead>
              <tr>
                <th scope="col">Players</th>
                <th scope="col">Lowest rank</th>
                <th scope="col">Hidden cards</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>3</td><td>10</td><td>4</td></tr>
              <tr><td>4</td><td>9</td><td>2</td></tr>
              <tr><td>5</td><td>7</td><td>4</td></tr>
              <tr><td>6</td><td>6</td><td>2</td></tr>
              <tr><td>7</td><td>4</td><td>4</td></tr>
              <tr><td>8</td><td>3</td><td>2</td></tr>
            </tbody>
          </table>
        </div>
        <div className="tutorial-callout">
          <strong>Why hidden cards matter</strong>
          <p>
            Only dealt cards can score. If the jack of trump is hidden, nobody
            gets the jack point. The highest and lowest dealt trumps still count.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "auction") {
    return (
      <>
        <p className="tutorial-lead">
          A bid is a promise that you or your team can earn that many points
          this round. The highest bidder wins the auction and leads the first trick.
        </p>
        <ol className="tutorial-steps">
          <li>The deal moves one seat clockwise each round.</li>
          <li>The player on the dealer’s left bids first. Go clockwise once, ending with the dealer.</li>
          <li>Pass or bid a whole number from <strong>1 to 6</strong>. You must beat any earlier bid.</li>
          <li>If everyone else passes, the dealer must bid.</li>
        </ol>
        <div className="tutorial-callout">
          <strong>A bid of 6</strong>
          <p>
            Six is the maximum. Everyone still waiting to bid must pass.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "trump") {
    return (
      <>
        <p className="tutorial-lead">
          The highest bidder plays first. That first card sets the trump suit
          for all six tricks. A joker has no suit, so it can’t open the round.
        </p>
        <div className="tutorial-card-example">
          <div className="tutorial-card-example__header">
            <strong>Example trick</strong>
            <span>Hearts are trump</span>
          </div>
          <div className="tutorial-card-row">
            <TutorialCardPlay cardCode="10H" label="Lead" isTrump />
            <TutorialCardPlay cardCode="AS" label="Off-suit" />
            <TutorialCardPlay cardCode="J1" label="Joker" isTrump />
            <TutorialCardPlay cardCode="KH" label="Winner" isTrump />
          </div>
        </div>
        <h3>How a trick is won</h3>
        <ol className="tutorial-steps">
          <li>Highest card played in the round&apos;s trump suit wins.</li>
          <li>
            If no trump was played, the <strong>first joker played</strong>{" "}
            wins. A second joker cannot beat it.
          </li>
          <li>
            If there is neither trump nor a joker, the highest card in the
            suit led to this trick wins.
          </li>
        </ol>
        <p>
          After trump is set, any later trick leader may lead any card,
          including a joker. The winner of every trick leads the next one.
        </p>
      </>
    );
  }

  if (lessonId === "legal-plays") {
    return (
      <>
        <p className="tutorial-lead">
          You can always answer a lead with a trump or joker. With any other
          card, follow the suit led if you can.
        </p>
        <div className="tutorial-rule-grid tutorial-rule-grid--play">
          <article>
            <strong>Trump was led</strong>
            <span>
              Play trump or a joker if you have one. Otherwise play any card.
            </span>
          </article>
          <article>
            <strong>Ordinary suit was led</strong>
            <span>
              You may trump or play a joker. If you play an ordinary card, you
              must follow the led suit when you have it.
            </span>
          </article>
          <article>
            <strong>You cannot follow</strong>
            <span>
              If the lead is a non-trump suit and you have none of that suit, you may play any card.
            </span>
          </article>
          <article>
            <strong>A joker was led</strong>
            <span>Every card in your hand is legal.</span>
          </article>
        </div>
        <div className="tutorial-card-example">
          <div className="tutorial-card-example__header">
            <strong>Hearts are trump. Diamonds led.</strong>
            <span>You can play any card here except the king of spades.</span>
          </div>
          <div className="tutorial-card-row">
            <TutorialCardPlay cardCode="AD" label="Lead" />
            <TutorialCardPlay cardCode="9D" label="Follow suit" />
            <TutorialCardPlay cardCode="10H" label="Trump" isTrump />
            <TutorialCardPlay cardCode="J1" label="Joker" isTrump />
            <TutorialCardPlay cardCode="KS" label="Blocked" disabled />
          </div>
        </div>
        <div className="tutorial-callout">
          <strong>When you must play a joker</strong>
          <p>
            Suppose diamonds are trump and someone leads a diamond. If you
            have a joker and no diamonds, you must play the joker.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "scoring") {
    return (
      <>
        <p className="tutorial-lead">
          After the sixth trick, count up to six points for the round.
          Partners add their points together.
        </p>
        <div className="tutorial-points-grid">
          <article><strong>High</strong><span>1 for capturing the highest dealt trump.</span></article>
          <article><strong>Jack</strong><span>1 for capturing the jack of trump, if dealt.</span></article>
          <article><strong>Low</strong><span>1 for being dealt the lowest trump.</span></article>
          <article><strong>Jokers</strong><span>1 for each joker captured, up to 2.</span></article>
          <article><strong>Game</strong><span>1 for the highest card total, unless tied.</span></article>
        </div>
        <div className="tutorial-callout">
          <strong>Low is different</strong>
          <p>
            If the lowest dealt trump started in your hand, the low point
            stays with you even if an opponent wins the trick.
          </p>
        </div>
        <h3>Counting game</h3>
        <div className="tutorial-value-row" role="group" aria-label="Game card values">
          <span><strong>10</strong> = 10</span>
          <span><strong>J</strong> = 1</span>
          <span><strong>Q</strong> = 2</span>
          <span><strong>K</strong> = 3</span>
          <span><strong>A</strong> = 4</span>
          <span><strong>2-9</strong> = 0</span>
        </div>
        <p>
          Add up the values of the cards your side captured. The highest
          total wins the game point. If the leaders tie, nobody gets it.
        </p>
      </>
    );
  }

  if (lessonId === "match") {
    return (
      <>
        <p className="tutorial-lead">
          Only the winning bidder or their team can reach 21 and win a match.
          A missed bid can push a score below zero.
        </p>
        <div className="tutorial-rule-grid">
          <article>
            <strong>Bid made</strong>
            <span>Score at least your bid and add all your round points.</span>
          </article>
          <article>
            <strong>Bid missed</strong>
            <span>Fall short and subtract your full bid from your score.</span>
          </article>
          <article>
            <strong>Other players</strong>
            <span>Everyone else adds their points, up to a match score of 20.</span>
          </article>
          <article>
            <strong>Winning</strong>
            <span>Make your bid and finish on 21 or more to win.</span>
          </article>
        </div>
        <div className="tutorial-score-example">
          <strong>Contract examples</strong>
          <p>
            Bid 3 and score 5 to add 5. Bid 4 and score 3 and you lose 4.
            If another team wins the bid while you’re at 19, scoring 3 only
            takes you to 20.
          </p>
        </div>
      </>
    );
  }

  return (
    <>
      <p className="tutorial-lead">
        Each round begins with a fresh deal. Once you have your six cards,
        look for the strongest suit in your hand.
      </p>
      <div className="tutorial-recap">
        <h3>At the table</h3>
        <ol className="tutorial-steps">
          <li>Bid for the points you expect to win, or pass if you can.</li>
          <li>Win the auction and your first card sets trump.</li>
          <li>Play all six tricks, following suit or playing trump or a joker.</li>
          <li>Count high, low, jack, both jokers and game.</li>
          <li>Check the bid, update the score and see if the bidder reached 21.</li>
        </ol>
      </div>
    </>
  );
}

type TutorialQuestionProps = {
  lesson: TutorialLesson;
  selectedAnswer: number | undefined;
  onSelectAnswer: (answerIndex: number) => void;
};

export function TutorialQuestion({
  lesson,
  selectedAnswer,
  onSelectAnswer,
}: TutorialQuestionProps) {
  const answer =
    selectedAnswer === undefined ? null : lesson.answers[selectedAnswer];

  return (
    <section className="tutorial-question">
      <span className="eyebrow">Quick check</span>
      <h3>{lesson.question}</h3>
      <div className="tutorial-answer-grid">
        {lesson.answers.map((option, index) => (
          <button
            key={option.label}
            type="button"
            className={[
              "tutorial-answer",
              selectedAnswer === index ? "is-selected" : "",
              selectedAnswer === index && option.isCorrect ? "is-correct" : "",
            ]
              .filter(Boolean)
              .join(" ")}
            aria-pressed={selectedAnswer === index}
            onClick={() => onSelectAnswer(index)}
          >
            <span aria-hidden="true">{String.fromCharCode(65 + index)}</span>
            {option.label}
          </button>
        ))}
      </div>
      {answer ? (
        <p
          className={[
            "tutorial-feedback",
            answer.isCorrect ? "tutorial-feedback--correct" : "",
          ]
            .filter(Boolean)
            .join(" ")}
          role="status"
        >
          <strong>{answer.isCorrect ? "Correct." : "Try again."}</strong>{" "}
          {answer.feedback}
        </p>
      ) : (
        <p className="tutorial-feedback">
          Choose an answer to unlock the next lesson.
        </p>
      )}
    </section>
  );
}
