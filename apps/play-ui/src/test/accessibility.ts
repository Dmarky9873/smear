import axe, { type ElementContext } from "axe-core";
import { expect } from "vitest";

export async function expectNoAccessibilityViolations(
  context: ElementContext,
): Promise<void> {
  const results = await axe.run(context, {
    rules: {
      // jsdom does not calculate layout or painted colors, so contrast remains
      // part of browser-level accessibility coverage rather than this suite.
      "color-contrast": { enabled: false },
    },
  });

  const summary = results.violations
    .map(
      (violation) =>
        `${violation.id}: ${violation.help}\n${violation.nodes
          .map((node) => `  ${node.target.join(" ")}: ${node.failureSummary ?? ""}`)
          .join("\n")}`,
    )
    .join("\n\n");

  expect(results.violations, summary).toHaveLength(0);
}
