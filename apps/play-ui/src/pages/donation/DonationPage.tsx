import { useMemo, useState, type FormEvent } from "react";

import { createApiClient } from "@smear/web-core";

import { SiteFooter } from "../../components/chrome";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const DONATION_PRESETS = [
  { amountCents: 300 },
  { amountCents: 500 },
  { amountCents: 1000 },
];
const DONATION_MIN_CENTS = 100;
const DONATION_MAX_CENTS = 10000;
const DONATION_CURRENCY = (
  import.meta.env.VITE_DONATION_CURRENCY ?? "CAD"
).toUpperCase();

type DonationPageProps = {
  onNavigateHome: () => void;
  onNavigatePlay: () => void;
  onNavigateLearn: () => void;
};

function formatDonationAmount(amountCents: number): string {
  return new Intl.NumberFormat(undefined, {
    style: "currency",
    currency: DONATION_CURRENCY,
    currencyDisplay: "code",
  }).format(amountCents / 100);
}

function parseDonationAmount(value: string): number | null {
  const normalized = value.trim();
  if (!/^\d+(\.\d{0,2})?$/.test(normalized)) {
    return null;
  }

  const amountCents = Math.round(Number(normalized) * 100);
  if (amountCents < DONATION_MIN_CENTS || amountCents > DONATION_MAX_CENTS) {
    return null;
  }

  return amountCents;
}

function getDonationStatus(): "success" | "cancelled" | null {
  if (typeof window === "undefined") {
    return null;
  }

  const status = new URLSearchParams(window.location.search).get("donation");
  return status === "success" || status === "cancelled" ? status : null;
}

export function DonationPage(navigation: DonationPageProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [selectedAmountCents, setSelectedAmountCents] = useState(500);
  const [customAmount, setCustomAmount] = useState("");
  const [checkoutError, setCheckoutError] = useState<string | null>(null);
  const [isStartingCheckout, setIsStartingCheckout] = useState(false);
  const donationStatus = getDonationStatus();
  const customAmountCents = customAmount.trim()
    ? parseDonationAmount(customAmount)
    : null;
  const amountCents = customAmount.trim()
    ? customAmountCents
    : selectedAmountCents;
  const amountIsValid = amountCents !== null;

  async function handleDonationSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setCheckoutError(null);

    if (amountCents === null) {
      setCheckoutError(
        `Choose an amount from ${formatDonationAmount(
          DONATION_MIN_CENTS,
        )} to ${formatDonationAmount(DONATION_MAX_CENTS)}.`,
      );
      return;
    }

    setIsStartingCheckout(true);
    try {
      const checkout = await client.createDonationCheckoutSession({
        amount_cents: amountCents,
      });
      window.location.assign(checkout.url);
    } catch (error) {
      setCheckoutError(
        error instanceof Error
          ? error.message
          : "Could not start Stripe Checkout.",
      );
      setIsStartingCheckout(false);
    }
  }

  return (
    <main id="main-content" className="public-shell donation-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <div>
            <span className="eyebrow">Support the site</span>
            <h1>Donate to Smear</h1>
          </div>
        </div>
      </section>

      {donationStatus === "success" ? (
        <div className="banner banner--success" role="status">
          Thank you for supporting Smear.
        </div>
      ) : null}

      {donationStatus === "cancelled" ? (
        <div className="banner" role="status">Donation checkout was cancelled.</div>
      ) : null}

      {checkoutError ? (
        <div className="banner banner--error" role="alert">{checkoutError}</div>
      ) : null}

      <section className="donation-layout">
        <form className="donation-panel" onSubmit={handleDonationSubmit}>
          <div>
            <h2>Choose an amount</h2>
            <p>
              Your gift helps pay for hosting, multiplayer games and improvements to Shmir.
            </p>
          </div>

          <div
            className="donation-preset-grid"
            role="group"
            aria-label="Donation amount"
          >
            {DONATION_PRESETS.map((preset) => (
              <button
                key={preset.amountCents}
                type="button"
                className={[
                  "donation-amount-button",
                  !customAmount.trim() &&
                  selectedAmountCents === preset.amountCents
                    ? "is-selected"
                    : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                aria-pressed={
                  !customAmount.trim() &&
                  selectedAmountCents === preset.amountCents
                }
                onClick={() => {
                  setSelectedAmountCents(preset.amountCents);
                  setCustomAmount("");
                  setCheckoutError(null);
                }}
              >
                {formatDonationAmount(preset.amountCents)}
              </button>
            ))}
          </div>

          <label className="field donation-custom-field">
            <span>Custom amount</span>
            <div className="donation-currency-input">
              <span>{DONATION_CURRENCY}</span>
              <input
                type="text"
                inputMode="decimal"
                placeholder="7.50"
                aria-invalid={!amountIsValid}
                aria-describedby="amount-hint"
                value={customAmount}
                onChange={(event) => {
                  setCustomAmount(event.target.value);
                  setCheckoutError(null);
                }}
              />
            </div>
          </label>

          <p id="amount-hint" aria-live="polite">
            {amountIsValid ? "Give" : "Enter an amount"} between {formatDonationAmount(DONATION_MIN_CENTS)} and {formatDonationAmount(DONATION_MAX_CENTS)}.
          </p>
          <button
            type="submit"
            className="cta-button"
            disabled={isStartingCheckout || !amountIsValid}
          >
            {isStartingCheckout
              ? "Opening Stripe"
              : amountCents === null ? "Donate" : `Donate ${formatDonationAmount(amountCents)}`}
          </button>
        </form>

        <p className="donation-summary">
          This is a one-time donation. You’ll enter payment details on Stripe.
        </p>
      </section>

      <SiteFooter {...navigation} />
    </main>
  );
}
