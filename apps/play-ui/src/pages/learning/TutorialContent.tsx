import { PlayingCard } from "@smear/web-core";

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
          Smear is a trick-taking card game for 3 to 8 players. Four players on
          two teams is the most natural table: teammates combine their round
          points and match score.
        </p>
        <div className="tutorial-rule-grid">
          <article>
            <strong>Goal</strong>
            <span>Reach 21 match points by winning a bid and scoring a round.</span>
          </article>
          <article>
            <strong>Hand</strong>
            <span>Each player receives 6 cards every round.</span>
          </article>
          <article>
            <strong>Round</strong>
            <span>An auction followed by 6 tricks, using every card in hand.</span>
          </article>
          <article>
            <strong>Teams</strong>
            <span>Play individually or in any configured team grouping.</span>
          </article>
        </div>
        <div className="tutorial-callout">
          <strong>What is a trick?</strong>
          <p>
            Each player contributes one card. One card wins, and its player
            captures the cards for scoring. The trick winner leads the next
            trick.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "deck") {
    return (
      <>
        <p className="tutorial-lead">
          The full deck has 52 standard cards and 2 jokers. Smear deals from a
          smaller functional deck each round so there are only a few unknown
          hiding cards left after every player receives six cards.
        </p>
        <p>
          Ranks run from low to high: <strong>2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A</strong>.
          The deck is shuffled fresh each round.
        </p>
        <div className="tutorial-table-wrap">
          <table className="tutorial-data-table">
            <caption>Functional deck by player count</caption>
            <thead>
              <tr>
                <th scope="col">Players</th>
                <th scope="col">Lowest rank used</th>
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
          <strong>Why hiding cards matter</strong>
          <p>
            Nobody plays hidden cards, but a hidden trump jack removes the jack
            scoring point, and hidden trump ranks determine which dealt trumps
            are the visible high and low.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "auction") {
    return (
      <>
        <p className="tutorial-lead">
          Before cards are played, each player gets exactly one chance to bid
          for the right to lead the round. A bid promises that the bidder or
          bidding team will score at least that many round points.
        </p>
        <ol className="tutorial-steps">
          <li>The dealer moves one seat clockwise each round.</li>
          <li>
            The player to the dealer&apos;s left bids first, continuing
            clockwise until the dealer acts last.
          </li>
          <li>
            A legal bid is an integer from <strong>1 through 6</strong> and
            must be higher than every earlier bid. A player may pass after a
            bid exists.
          </li>
          <li>
            Players may initially pass, but if everyone before the final
            bidder passed, that final bidder must bid.
          </li>
        </ol>
        <div className="tutorial-callout">
          <strong>A bid of 6</strong>
          <p>
            Six is the maximum, but it does not stop the auction early.
            Remaining players still take their turn; their only legal choice is
            to pass.
          </p>
        </div>
        <p>
          After the single bidding lap, the highest bidder wins the auction and
          leads the first trick.
        </p>
      </>
    );
  }

  if (lessonId === "trump") {
    return (
      <>
        <p className="tutorial-lead">
          Trump is not announced during bidding. The suit of the auction
          winner&apos;s first card becomes trump for the entire round. That
          opening card cannot be a joker because a joker has no suit.
        </p>
        <div className="tutorial-card-example">
          <div className="tutorial-card-example__header">
            <strong>Example trick</strong>
            <span>First lead made hearts trump</span>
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
          During a trick, trump cards and jokers can always be played. Rules
          for ordinary cards depend on what was led.
        </p>
        <div className="tutorial-rule-grid tutorial-rule-grid--play">
          <article>
            <strong>Trump was led</strong>
            <span>
              Play trump or a joker if you hold either. You may discard a
              non-trump only when you have no trump-capable response.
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
              If an ordinary non-trump card led the trick and you hold none of
              its suit, any ordinary off-suit discard is legal.
            </span>
          </article>
          <article>
            <strong>A joker was led</strong>
            <span>Every card in your hand is legal.</span>
          </article>
        </div>
        <div className="tutorial-card-example">
          <div className="tutorial-card-example__header">
            <strong>Trump: hearts; lead: ace of diamonds</strong>
            <span>Legal cards are highlighted; king of spades is blocked.</span>
          </div>
          <div className="tutorial-card-row">
            <TutorialCardPlay cardCode="AD" label="Lead" />
            <TutorialCardPlay cardCode="9D" label="Follow suit" />
            <TutorialCardPlay cardCode="10H" label="Trump" isTrump />
            <TutorialCardPlay cardCode="J1" label="Joker" isTrump />
            <TutorialCardPlay cardCode="KS" label="Illegal discard" disabled />
          </div>
        </div>
        <div className="tutorial-callout">
          <strong>Trump-lead edge case</strong>
          <p>
            If diamonds are trump, diamonds are led, and your only
            trump-capable card is a joker, you must play that joker instead of
            discarding an ordinary off-suit card.
          </p>
        </div>
      </>
    );
  }

  if (lessonId === "scoring") {
    return (
      <>
        <p className="tutorial-lead">
          Up to six raw points are available after the sixth trick. Points go
          to a player or to the combined team when teams are enabled.
        </p>
        <div className="tutorial-points-grid">
          <article><strong>High</strong><span>Highest visible trump: 1 point.</span></article>
          <article><strong>Jack</strong><span>Jack of trump: 1 point, unless hidden.</span></article>
          <article><strong>Low</strong><span>Lowest visible trump: 1 point for its original holder.</span></article>
          <article><strong>Jokers</strong><span>Each captured joker: 1 point, up to 2.</span></article>
          <article><strong>Game</strong><span>Unique highest game-card total: 1 point.</span></article>
        </div>
        <div className="tutorial-callout">
          <strong>Low is different</strong>
          <p>
            High, jack, jokers, and game depend on possession or captured
            cards. Low belongs to whoever was originally dealt the lowest
            visible trump and played it, even when another player captures its
            trick.
          </p>
        </div>
        <h3>Counting game</h3>
        <div className="tutorial-value-row" aria-label="Game card values">
          <span><strong>10</strong> = 10</span>
          <span><strong>J</strong> = 1</span>
          <span><strong>Q</strong> = 2</span>
          <span><strong>K</strong> = 3</span>
          <span><strong>A</strong> = 4</span>
          <span><strong>2-9</strong> = 0</span>
        </div>
        <p>
          Only a unique highest captured-card total earns game. If the leading
          total is tied, no one receives that point. Visible trump means a
          trump card in the functional deck that was not hidden in the deal.
        </p>
      </>
    );
  }

  if (lessonId === "match") {
    return (
      <>
        <p className="tutorial-lead">
          Raw points are applied differently to the bidding unit and everyone
          else. The standard target score is 21.
        </p>
        <div className="tutorial-rule-grid">
          <article>
            <strong>Bid made</strong>
            <span>
              If the bidder scores at least its bid, it adds its full raw round
              total, not just the bid.
            </span>
          </article>
          <article>
            <strong>Bid missed</strong>
            <span>
              If the bidder falls short, it subtracts the bid amount from its
              match score.
            </span>
          </article>
          <article>
            <strong>Non-bidders</strong>
            <span>
              Every other scoring unit adds its raw points, but cannot rise
              above 20 in a game to 21.
            </span>
          </article>
          <article>
            <strong>Winning</strong>
            <span>
              Only the unit that won the auction can reach the target and win
              at the end of that round.
            </span>
          </article>
        </div>
        <div className="tutorial-score-example">
          <strong>Contract examples</strong>
          <p>
            Bid 3 and score 5: add 5. Bid 4 and score 3: subtract 4. A
            non-bidding team at 19 that scores 3 finishes the round at 20, not
            22.
          </p>
        </div>
      </>
    );
  }

  return (
    <>
      <p className="tutorial-lead">
        You can now follow a round without guessing: cards are dealt, players
        bid once, the bidder&apos;s opening lead sets trump, six tricks are
        played legally, points are counted, and the bidder&apos;s contract
        decides match movement.
      </p>
      <div className="tutorial-recap">
        <h3>At the table, remember</h3>
        <ol className="tutorial-steps">
          <li>
            Bid for points you believe your hand or team can secure, remembering
            that losing a bid costs its full value.
          </li>
          <li>
            If you win the auction, choose your first lead carefully because
            its suit is trump for all six tricks.
          </li>
          <li>
            During tricks, track trump and jokers first, then led suit; do not
            make an off-suit discard when the follow rules prohibit it.
          </li>
          <li>
            Track high, jack, low, both jokers, and captured game values while
            aiming to make the bid and eventually reach 21.
          </li>
        </ol>
      </div>
      <p>
        Practice offers generated decisions with bot feedback. Play starts a
        table against bots or with other people.
      </p>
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
      <span className="eyebrow">Check your understanding</span>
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
