import type { Card } from "@smear/web-core";

export type TutorialLessonId =
  | "welcome"
  | "deck"
  | "auction"
  | "trump"
  | "legal-plays"
  | "scoring"
  | "match"
  | "ready";

export type TutorialAnswer = {
  label: string;
  feedback: string;
  isCorrect: boolean;
};
export type TutorialLesson = {
  id: TutorialLessonId;
  eyebrow: string;
  title: string;
  overview: string;
  question: string;
  answers: TutorialAnswer[];
};

export const TUTORIAL_LESSONS: TutorialLesson[] = [
  {
    id: "welcome",
    eyebrow: "Lesson 1",
    title: "Meet the table",
    overview:
      "Understand the goal, table size, teams, and what a round looks like.",
    question: "How many tricks are played in one round of Smear?",
    answers: [
      {
        label: "Six, one for every card dealt",
        feedback:
          "Every player receives six cards, and every card is played across six tricks.",
        isCorrect: true,
      },
      {
        label: "Four, one for every player",
        feedback:
          "Tricks are based on cards in each hand, not the number of players. Each hand has six cards.",
        isCorrect: false,
      },
      {
        label: "Until a team reaches 21",
        feedback:
          "Twenty-one ends the match; a single round still contains exactly six tricks.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "deck",
    eyebrow: "Lesson 2",
    title: "Deal and functional deck",
    overview:
      "Learn which cards are used and why a few unseen cards still affect scoring.",
    question:
      "In the usual four-player game, which functional deck is dealt?",
    answers: [
      {
        label: "Ranks 9 through Ace plus two jokers, with two cards hidden",
        feedback:
          "Four hands use 24 cards. The 26-card functional deck leaves two unseen hiding cards.",
        isCorrect: true,
      },
      {
        label: "The full 54-card deck, with 30 cards hidden",
        feedback:
          "Smear removes low ranks to keep the hiding cards close to two; four players use a low of 9.",
        isCorrect: false,
      },
      {
        label: "Ranks 10 through Ace, with no jokers",
        feedback:
          "Jokers are always included in the functional deck and can score points.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "auction",
    eyebrow: "Lesson 3",
    title: "Win the right to lead",
    overview:
      "Bidding is one lap around the table and the winning bid carries risk.",
    question:
      "Nobody has bid before the dealer, who is the last bidder. What can the dealer do?",
    answers: [
      {
        label: "They must bid from 1 to 6",
        feedback:
          "The final bidder cannot pass when no bid has been made, so every round gets an auction winner.",
        isCorrect: true,
      },
      {
        label: "Pass and redeal",
        feedback:
          "There is no all-pass redeal. The last bidder is forced to open the bidding.",
        isCorrect: false,
      },
      {
        label: "Name trump without bidding",
        feedback:
          "Trump is determined later by the first card led, not declared during the auction.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "trump",
    eyebrow: "Lesson 4",
    title: "Trump and winning tricks",
    overview:
      "The auction winner establishes trump with the first lead, then cards compete by priority.",
    question:
      "Trump is hearts. A trick contains the ace of spades, a joker, and the king of hearts. Which wins?",
    answers: [
      {
        label: "King of hearts",
        feedback:
          "Any trump suit card defeats jokers and off-suit cards; the highest played trump wins.",
        isCorrect: true,
      },
      {
        label: "The joker",
        feedback:
          "A joker wins only when no trump suit card appears in the trick.",
        isCorrect: false,
      },
      {
        label: "Ace of spades",
        feedback:
          "An off-suit ace cannot beat a trump card in the trick.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "legal-plays",
    eyebrow: "Lesson 5",
    title: "Choose a legal card",
    overview:
      "Trump and jokers are flexible, but following a non-trump suit and responding to a trump lead impose limits.",
    question:
      "Trump is hearts and diamonds are led. You hold 9D, 10H, J1, and KS. Which cards are legal?",
    answers: [
      {
        label: "9D, 10H, and J1",
        feedback:
          "You may follow diamonds, play trump, or play a joker. You cannot discard KS while you can follow diamonds.",
        isCorrect: true,
      },
      {
        label: "Only 9D",
        feedback:
          "Following suit is legal, but trump cards and jokers are also always legal responses during a trick.",
        isCorrect: false,
      },
      {
        label: "All four cards",
        feedback:
          "KS is an off-suit discard and is illegal while you still hold a diamond to follow the led suit.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "scoring",
    eyebrow: "Lesson 6",
    title: "Score the six points",
    overview:
      "A round awards high, low, jack, two possible joker points, and game.",
    question:
      "You were dealt the lowest visible trump, but an opponent captured it in a trick. Who receives low?",
    answers: [
      {
        label: "You or your team",
        feedback:
          "Low stays with the scoring unit originally dealt and playing that trump card, even if the trick is lost.",
        isCorrect: true,
      },
      {
        label: "The opponent who captured it",
        feedback:
          "Most cards score through capture, but low is the explicit exception.",
        isCorrect: false,
      },
      {
        label: "Nobody",
        feedback:
          "The lowest visible trump is worth one low point whenever it was dealt, regardless of who takes its trick.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "match",
    eyebrow: "Lesson 7",
    title: "Make the bid and win",
    overview:
      "The bidder can reach 21, but failing the contract costs the bid amount.",
    question:
      "A bidding team bids 4 but earns only 3 raw round points. What happens to its match score?",
    answers: [
      {
        label: "It loses 4 match points",
        feedback:
          "Missing the contract sets the bidding unit back by the full bid, not by its earned points.",
        isCorrect: true,
      },
      {
        label: "It adds 3 points",
        feedback:
          "The bidder adds its points only after making its bid.",
        isCorrect: false,
      },
      {
        label: "It loses 1 point",
        feedback:
          "The penalty is not the shortfall. A failed bid subtracts the entire bid amount.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "ready",
    eyebrow: "Lesson 8",
    title: "Play a complete round",
    overview:
      "Put the sequence together before moving from rules to practice or a table.",
    question:
      "Which sequence correctly describes a round from start to finish?",
    answers: [
      {
        label:
          "Bid once each, bidder leads trump, play six tricks, score cards, check the bid",
        feedback:
          "That is the full round loop. You now have the rules needed to begin playing.",
        isCorrect: true,
      },
      {
        label:
          "Choose trump, deal hands, bid repeatedly, score after every trick",
        feedback:
          "Cards are dealt first, the auction is one lap, and trump is established by the bidder's first lead.",
        isCorrect: false,
      },
      {
        label:
          "Deal, play any six tricks, then let the highest score declare trump",
        feedback:
          "Trump must be established on the first lead so it can govern trick play and scoring.",
        isCorrect: false,
      },
    ],
  },
];

export const TUTORIAL_CARDS: Record<string, Card> = {
  "10H": { code: "10H", rank: "10", suit: "H", is_joker: false },
  KH: { code: "KH", rank: "K", suit: "H", is_joker: false },
  AD: { code: "AD", rank: "A", suit: "D", is_joker: false },
  AS: { code: "AS", rank: "A", suit: "S", is_joker: false },
  "9D": { code: "9D", rank: "9", suit: "D", is_joker: false },
  KS: { code: "KS", rank: "K", suit: "S", is_joker: false },
  J1: { code: "J1", rank: null, suit: null, is_joker: true },
};
