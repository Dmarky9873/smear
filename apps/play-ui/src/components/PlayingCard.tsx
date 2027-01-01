import { CardFrame, type PlayingCardProps } from "@smear/web-core";
import { CardFace } from "./CardFace";

export function PlayingCard(props: PlayingCardProps) {
  const { card } = props;
  return (
    <CardFrame {...props}>
      <CardFace
        className="playing-card__svg"
        largeIndex
        rank={card.rank ?? card.code}
        suit={card.suit ?? ""}
      />
    </CardFrame>
  );
}
