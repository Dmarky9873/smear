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
  question: string;
  answers: TutorialAnswer[];
};

export const TUTORIAL_LESSONS: TutorialLesson[] = [
  {
    id: "welcome",
    eyebrow: "Lesson 1",
    title: "Meet the table",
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
          "Count the cards in your hand. You play one per trick.",
        isCorrect: false,
      },
      {
        label: "Until a team reaches 21",
        feedback:
          "A match ends at 21 points. Every round has six tricks.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "deck",
    eyebrow: "Lesson 2",
    title: "The deal",
    question:
      "Which cards do you keep for four players?",
    answers: [
      {
        label: "The full 54-card deck, with 30 cards hidden",
        feedback:
          "Take out the low ranks first. With four players, the lowest rank is 9.",
        isCorrect: false,
      },
      {
        label: "Ranks 10 through Ace, with no jokers",
        feedback:
          "Both jokers stay in the deck and can score points.",
        isCorrect: false,
      },
      {
        label: "Ranks 9 through Ace plus two jokers, with two cards hidden",
        feedback:
          "Four hands use 24 of the 26 cards. Two stay face down.",
        isCorrect: true,
      },
    ],
  },
  {
    id: "auction",
    eyebrow: "Lesson 3",
    title: "The auction",
    question:
      "Everyone passes before the dealer. What must the dealer do?",
    answers: [
      {
        label: "Pass and redeal",
        feedback:
          "The dealer must open the bidding when everyone else passes.",
        isCorrect: false,
      },
      {
        label: "Bid from 1 to 6",
        feedback:
          "Someone has to win the auction. The dealer makes the opening bid if everyone else passes.",
        isCorrect: true,
      },
      {
        label: "Name trump without bidding",
        feedback:
          "The first card played after the auction determines trump.",
        isCorrect: false,
      },
    ],
  },
  {
    id: "trump",
    eyebrow: "Lesson 4",
    title: "Trump and tricks",
    question:
      "Trump is hearts. A trick contains the ace of spades, a joker, and the king of hearts. Which wins?",
    answers: [
      {
        label: "The joker",
        feedback:
          "A joker wins only when no trump suit card appears in the trick.",
        isCorrect: false,
      },
      {
        label: "King of hearts",
        feedback:
          "The highest trump wins, even against a joker.",
        isCorrect: true,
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
    title: "Following suit",
    question:
      "Hearts are trump and diamonds are led. Which of the four cards above can you play?",
    answers: [
      {
        label: "Only the nine of diamonds",
        feedback:
          "Following suit is legal, but trump cards and jokers are also always legal responses during a trick.",
        isCorrect: false,
      },
      {
        label: "All four cards",
        feedback:
          "You must keep the king of spades because you hold a diamond.",
        isCorrect: false,
      },
      {
        label: "Nine of diamonds, ten of hearts or joker",
        feedback:
          "You can follow diamonds, play trump or play a joker. Save the king of spades for later.",
        isCorrect: true,
      },
    ],
  },
  {
    id: "scoring",
    eyebrow: "Lesson 6",
    title: "Counting points",
    question:
      "You lost the lowest dealt trump to an opponent. Who scores low?",
    answers: [
      {
        label: "You or your team",
        feedback:
          "Being dealt low earns you the point even when you lose the trick.",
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
    title: "Winning the match",
    question:
      "A team bids 4 and earns 3 points. How does its match score change?",
    answers: [
      {
        label: "It adds 3 points",
        feedback:
          "The bidder adds its points only after making its bid.",
        isCorrect: false,
      },
      {
        label: "It loses 1 point",
        feedback:
          "Subtract the whole bid when you miss it.",
        isCorrect: false,
      },
      {
        label: "It loses 4 match points",
        feedback:
          "Missing the bid costs the team the full four points.",
        isCorrect: true,
      },
    ],
  },
  {
    id: "ready",
    eyebrow: "Lesson 8",
    title: "A full round",
    question:
      "Which sequence correctly describes a round from start to finish?",
    answers: [
      {
        label:
          "Choose trump, deal hands, bid repeatedly, score after every trick",
        feedback:
          "Cards are dealt first, the auction is one lap, and trump is established by the bidder's first lead.",
        isCorrect: false,
      },
      {
        label:
          "Bid once each, bidder leads trump, play six tricks, score cards, check the bid",
        feedback:
          "That’s a full round. You’re ready for your first hand.",
        isCorrect: true,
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
  "10D": { code: "10D", rank: "10", suit: "D", is_joker: false },
  KD: { code: "KD", rank: "K", suit: "D", is_joker: false },
  AD: { code: "AD", rank: "A", suit: "D", is_joker: false },
  AS: { code: "AS", rank: "A", suit: "S", is_joker: false },
  "9D": { code: "9D", rank: "9", suit: "D", is_joker: false },
  KS: { code: "KS", rank: "K", suit: "S", is_joker: false },
  J1: { code: "J1", rank: null, suit: null, is_joker: true },
};
