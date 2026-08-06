import { expect, test, type Page } from "@playwright/test";

const viewports = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 1024, height: 768 },
  { name: "phone-portrait", width: 390, height: 844 },
  { name: "phone-landscape", width: 844, height: 390 },
] as const;

async function expectNoPageOverflow(page: Page) {
  const dimensions = await page.evaluate(() => ({
    clientWidth: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
}

for (const viewport of viewports) {
  test(`landing page remains welcoming at ${viewport.name}`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await page.goto("/");

    await expect(
      page.getByRole("heading", { name: /Pull up a chair/ }),
    ).toBeVisible();
    await expect(page.getByRole("link", { name: "Play now" })).toBeVisible();
    await expectNoPageOverflow(page);
    await expect(page).toHaveScreenshot(`landing-${viewport.name}.png`, {
      fullPage: true,
    });
  });
}

test("bot play keeps table status and legal actions visible", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.goto("/#play");
  await page.getByRole("button", { name: /Play with bots/ }).click();
  await page.getByRole("button", { name: "New game", exact: true }).last().click();

  const table = page.getByRole("region", { name: "Smear game table" });
  await expect(table).toBeVisible();
  await expect(table.getByRole("region", { name: "Race to 21" })).toBeVisible();
  await expect(table.getByText("Trump", { exact: true })).toBeVisible();
  await expect(
    table.getByRole("heading", { name: /Make your bid|Play a card|Watch the table/ }),
  ).toBeVisible();
  const tableFit = await page.locator(".game-table-surface").evaluate((surface) => {
    const bounds = surface.getBoundingClientRect();
    return {
      top: bounds.top,
      bottom: bounds.bottom,
      viewportHeight: window.innerHeight,
    };
  });
  expect(tableFit.top).toBeGreaterThanOrEqual(0);
  expect(tableFit.bottom).toBeLessThanOrEqual(tableFit.viewportHeight);

  const gameStage = page.locator(".game-stage");
  expect(
    await gameStage.evaluate((stage) => getComputedStyle(stage).overflowY),
  ).toBe("auto");

  const setupTrigger = table.getByRole("button", { name: "Table setup" });
  const setupDrawer = page.locator("#mobile-setup-drawer");
  await expect(setupDrawer).toHaveCSS("visibility", "hidden");
  const drawerClose = setupDrawer.getByRole("button", {
    name: "Close",
    includeHidden: true,
  });
  await expect(drawerClose).not.toBeVisible();

  await setupTrigger.click();
  await expect(setupDrawer).toHaveCSS("visibility", "visible");
  await expect(drawerClose).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(setupDrawer).toHaveCSS("visibility", "hidden");
  await expect(setupTrigger).toBeFocused();
  await expectNoPageOverflow(page);
});

test("host lobby exposes copy feedback and start readiness", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#play");
  await page.getByRole("button", { name: /Start a lobby/ }).click();
  await page.getByRole("button", { name: "Create lobby" }).click();

  await expect(page.getByRole("heading", { name: "Waiting room" })).toBeVisible();
  await page.getByRole("button", { name: "Copy code" }).click();
  await expect(page.getByRole("status")).toContainText("Lobby code copied");

  while (await page.getByRole("button", { name: "Add bot" }).count()) {
    await page.getByRole("button", { name: "Add bot" }).first().click();
  }
  await expect(page.getByRole("heading", { name: "Ready to play" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Start game" })).toBeEnabled();
  await page.getByRole("button", { name: "Start game" }).click();
  await expect(
    page.getByRole("region", { name: /Smear lobby .* game table/ }),
  ).toBeVisible();
  await expect(page.locator("body")).toHaveClass(/mobile-game-locked/);
  await expectNoPageOverflow(page);
});

test("tutorial unlocks the next lesson after correct feedback", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#learn/tutorial");

  await page
    .getByRole("button", { name: "Six, one for every card dealt" })
    .click();
  await expect(page.getByText("Correct.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Next lesson" })).toBeEnabled();
  await expectNoPageOverflow(page);
});

test("donation form reports invalid custom amounts without leaving the app", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/?donation=cancelled#donate");

  await expect(page.getByRole("status")).toContainText("cancelled");
  await page.getByRole("textbox", { name: "Custom amount CAD" }).fill("0.25");
  await expect(page.getByRole("button", { name: /Donate/ })).toBeDisabled();
  await expectNoPageOverflow(page);
});
