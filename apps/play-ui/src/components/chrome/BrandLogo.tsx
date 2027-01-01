import "./chrome.css";

export type BrandLogoVariant = "badge" | "wordmark";

export type BrandLogoProps = {
  className?: string;
  variant?: BrandLogoVariant;
  onPaper?: boolean;
  loading?: "eager" | "lazy";
};

export function BrandLogo({
  className = "",
  variant = "badge",
  onPaper = false,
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
      aria-label="Smear"
    >
      <img
        className="smear-brand__badge"
        src={onPaper ? "/mark.svg" : "/logo.svg"}
        alt=""
        aria-hidden="true"
        decoding="async"
        loading={loading}
      />
      {variant === "wordmark" ? (
        <span className="smear-brand__wordmark" aria-hidden="true">
          <span className="smear-brand__name">Smear</span>
        </span>
      ) : null}
    </span>
  );
}
