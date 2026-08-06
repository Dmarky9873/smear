import type { CSSProperties } from "react";

import "./table-setup-preview.css";

const TEAM_COLORS = [
  "#f47c6c",
  "#78bce8",
  "#f6c84c",
  "#b19ade",
  "#6fc6a7",
  "#f1a65a",
  "#ef91bd",
  "#8ea4e6",
];

export type TableSetupPreviewProps = {
  names: string[];
  teamSelections?: number[][] | null;
  title?: string;
};

function getTeamIndex(teamSelections: number[][] | null | undefined, seat: number) {
  return teamSelections?.findIndex((team) => team.includes(seat)) ?? -1;
}

export function TableSetupPreview({
  names,
  teamSelections,
  title = "Table preview",
}: TableSetupPreviewProps) {
  const seatCount = Math.max(names.length, 1);

  return (
    <section className="setup-preview" aria-label={title}>
      <div className="setup-preview__heading">
        <span>{title}</span>
        <strong>{names.length} seats</strong>
      </div>
      <div className="setup-preview__table">
        <span className="setup-preview__center" aria-hidden="true">
          <b>S</b>
          <small>First to 21</small>
        </span>
        <ol>
          {names.map((name, index) => {
            const angle = Math.PI / 2 + (index / seatCount) * Math.PI * 2;
            const teamIndex = getTeamIndex(teamSelections, index);
            const style = {
              "--seat-x": `${50 + Math.cos(angle) * 42}%`,
              "--seat-y": `${50 + Math.sin(angle) * 37}%`,
              "--seat-color":
                TEAM_COLORS[teamIndex >= 0 ? teamIndex % TEAM_COLORS.length : index % TEAM_COLORS.length],
              "--seat-pattern": teamIndex % 2 === 0 ? "135deg" : "45deg",
            } as CSSProperties;

            return (
              <li key={`${index}-${name}`} style={style}>
                <span aria-hidden="true">{name.trim().charAt(0).toUpperCase() || index + 1}</span>
                <small>{name.trim() || `Seat ${index + 1}`}</small>
                {teamIndex >= 0 ? <em>Team {teamIndex + 1}</em> : null}
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
