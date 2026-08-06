import "./chrome.css";

export type BrandLogoVariant = "badge" | "wordmark";

export type BrandLogoProps = {
  className?: string;
  variant?: BrandLogoVariant;
  tagline?: string;
  loading?: "eager" | "lazy";
};

export function BrandLogo({
  className = "",
  variant = "badge",
  tagline = "The family card table",
  loading = "eager",
}: BrandLogoProps) {
  const classNames = [
    "smear-brand",
    `smear-brand--${variant}`,
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <span
      className={classNames}
      role="img"
      aria-label={variant === "wordmark" ? `Smear — ${tagline}` : "Smear"}
    >
      <img
        className="smear-brand__badge"
        src="/logo.svg"
        alt=""
        aria-hidden="true"
        decoding="async"
        loading={loading}
      />
      {variant === "wordmark" ? (
        <span className="smear-brand__wordmark" aria-hidden="true">
          <span className="smear-brand__name">Smear</span>
          <span className="smear-brand__tagline">{tagline}</span>
        </span>
      ) : null}
    </span>
  );
}
