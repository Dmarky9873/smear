import "./card-face.css";

const SUITS: Record<string, string> = {
  H: "M0 10C-2 6-10 2-10-4A5.4 5.4 0 0 1 0-6 5.4 5.4 0 0 1 10-4C10 2 2 6 0 10Z",
  D: "M0-11 8 0 0 11-8 0Z",
  S: "M0-11C-3-6-10-3-10 2a5.2 5.2 0 0 0 9 3c0 3-2 5-4 6H5C3 10 1 8 1 5a5.2 5.2 0 0 0 9-3C10-3 3-6 0-11Z",
  C: "M-3-1a5.5 5.5 0 1 1 6 0 5.3 5.3 0 1 1-2 6c0 3 2 5 4 6H-5c2-1 4-3 4-6a5.3 5.3 0 1 1-2-6Z",
};

// Coordinates are in a 100 × 140 card. Keep every index clear of the pips.
const PAIR = [34, 66];
const CENTER = [50];
const PIPS: Record<string, [number, number[]][]> = {
  "2": [[26, CENTER], [114, CENTER]],
  "3": [[26, CENTER], [70, CENTER], [114, CENTER]],
  "4": [[26, PAIR], [114, PAIR]],
  "5": [[26, PAIR], [70, CENTER], [114, PAIR]],
  "6": [[26, PAIR], [70, PAIR], [114, PAIR]],
  "7": [[26, PAIR], [48, CENTER], [70, PAIR], [114, PAIR]],
  "8": [[26, PAIR], [48, CENTER], [70, PAIR], [92, CENTER], [114, PAIR]],
  "9": [[24, PAIR], [54, PAIR], [70, CENTER], [86, PAIR], [116, PAIR]],
  "10": [[24, PAIR], [39, CENTER], [54, PAIR], [86, PAIR], [101, CENTER], [116, PAIR]],
};

type CardFaceProps = {
  rank: string;
  suit: string;
  className?: string;
  largeIndex?: boolean;
};

function Joker() {
  return (
    <g stroke="currentColor" strokeLinejoin="round" strokeWidth="2.5">
      <path d="M28 88Q25 54 13 63Q18 41 39 55Q49 27 69 42Q54 43 57 60Q75 43 87 64Q73 59 72 88Z" fill="currentColor" />
      <path d="M28 88Q50 79 72 88L70 97Q50 89 30 97ZM42 72l7-12 7 12-7 9Z" fill="var(--card-gold)" />
      <g fill="var(--card-gold)">
        <circle cx="13" cy="63" r="4" />
        <circle cx="69" cy="42" r="4" />
        <circle cx="87" cy="64" r="4" />
      </g>
    </g>
  );
}

export function CardFace({ rank, suit, className, largeIndex = false }: CardFaceProps) {
  const pip = SUITS[suit];
  const joker = rank === "J1" || rank === "J2";
  const red = suit === "H" || suit === "D" || rank === "J2";
  const court = ["J", "Q", "K"].includes(rank);
  const corner = (
    <g transform={largeIndex ? "translate(12 21)" : "translate(9 17) scale(.72)"}>
      <text textAnchor="middle" fontSize={joker || rank === "10" ? 18 : 23}>{rank}</text>
      {joker ? (
        <path d="M0 4 2 10 9 10 3 14 5 21 0 17-5 21-3 14-9 10-2 10Z" />
      ) : (
        <path d={pip} transform="translate(0 13) scale(.8)" />
      )}
    </g>
  );
  return (
    <svg className={className} viewBox="0 0 100 140" data-ink={red ? "red" : "black"} aria-hidden="true" focusable="false">
      {corner}
      <g transform="rotate(180 50 70)">{corner}</g>
      {joker && <Joker />}
      {rank === "A" && (
        <g transform="translate(50 70)">
          <path d={pip} transform="scale(2.8)" />
          {suit === "S" && <path d={SUITS.H} fill="var(--card-paper)" transform="translate(0 1) scale(.8)" />}
        </g>
      )}
      {court && (
        <image
          href={`/deck/${suit}${rank}.svg`}
          x={largeIndex ? 23 : 16}
          y="15"
          width={largeIndex ? 54 : 68}
          height="110"
        />
      )}
      {PIPS[rank]?.map(([y, positions]) => positions.map(x => (
        <path key={`${x}-${y}`} d={pip} transform={`translate(${x} ${y}) scale(${y > 70 ? -0.86 : 0.86})`} />
      )))}
    </svg>
  );
}
