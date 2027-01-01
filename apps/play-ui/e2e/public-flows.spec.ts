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
  // Allow the mobile layout to settle, then require the entire table to fit.
  await expect(page.locator(".game-table-surface")).toBeInViewport({ ratio: 1 });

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
  const seats = setupDrawer.getByRole("combobox", { name: "Controller" });
  await expect(seats.first()).toHaveValue("");
  for (const seat of [1, 2, 3]) {
    await expect(seats.nth(seat)).toHaveValue("shmir");
  }
  await page.keyboard.press("Escape");
  await expect(setupDrawer).toHaveCSS("visibility", "hidden");
  await expect(setupTrigger).toBeFocused();
  await expectNoPageOverflow(page);

  await table.getByRole("button", { name: "Pass", exact: true }).click();
  await expect(table.getByRole("heading", { name: /Play a card/ })).toBeVisible({
    timeout: 15_000,
  });
});

test("bot turns ignore late progress from another seat", async ({ page }) => {
  await page.route("**/game/bots/progress", (route) =>
    route.fulfill({
      json: { active: true, player_name: "West", detail: "Stale update" },
    }),
  );
  await page.goto("/#play?mode=bots");
  await page.getByRole("button", { name: "New game", exact: true }).last().click();
  const progress = page.waitForResponse("**/game/bots/progress");
  await page.getByRole("button", { name: "Pass", exact: true }).click();
  await progress;
  await expect(page.locator(".game-table-hud__status")).toContainText("Bid: North");
  await expect(page.getByText("North is thinking")).toBeVisible();
  await expect(page.getByText("Stale update")).toHaveCount(0);
});

test("host lobby exposes copy feedback and start readiness", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/#play");
  await page.getByRole("button", { name: /Start a lobby/ }).click();
  await page.getByRole("button", { name: "Create lobby" }).click();

  await expect(page.getByRole("heading", { name: "Waiting room" })).toBeVisible();
  await page.getByRole("button", { name: "Copy code" }).click();
  await expect(page.getByRole("status")).toContainText("Lobby code copied");

  const openSeats = page.getByRole("button", { name: "Add bot" });
  await expect(openSeats).toHaveCount(3);
  for (let remaining = 3; remaining > 0; remaining--) {
    await expect(page.getByRole("combobox", { name: "Bot" }).first()).toHaveValue("shmir");
    await openSeats.first().click();
    await expect(openSeats).toHaveCount(remaining - 1);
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

test("practice starts with Shmir and keeps the older bots selectable", async ({ page }) => {
  await page.goto("/#learn/practice");
  const teacher = page.getByRole("combobox", { name: "Learning from" });
  await expect(teacher).toHaveValue("shmir");
  await page.locator(".learn-option").first().click();
  await expect(page.getByText(/Shmir would choose/)).toBeVisible();
  await teacher.selectOption("optimal-bot");
  await page.locator(".learn-option").first().click();
  await expect(page.getByText(/Optimal Bot would choose/)).toBeVisible();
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

test("home shortcuts open the intended form and respect browser history", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");
  for (const [link, heading] of [
    ["Play with bots", "Play with bots"],
    ["Host a table", "Set up the table"],
    ["Join a table", "Join a table"],
    ["Practice a hand", "Practice a hand"],
    ["How to play", "How to play Smear"],
  ]) {
    await page.getByRole("link", { name: new RegExp(link) }).click();
    await expect(page.getByRole("heading", { name: heading, level: 1 })).toBeVisible();
    await expectNoPageOverflow(page);
    await page.goBack();
    await expect(page.getByRole("heading", { name: /Pull up a chair/ })).toBeVisible();
  }
});

test("skip navigation keeps the selected page and focuses its content", async ({ page }) => {
  await page.goto("/#play?mode=join");
  await expect(page.getByRole("heading", { name: "Join a table" })).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("link", { name: "Skip to main content" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("main")).toBeFocused();
  await expect(page).toHaveURL(/#play\?mode=join$/);
  await page.keyboard.press("Tab");
  await expect(page.getByRole("textbox", { name: "Lobby code" })).toBeFocused();
});

test("the full bidding hand fits on a small phone", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await page.goto("/#play?mode=bots");
  await page.getByRole("button", { name: "New game", exact: true }).last().click();
  const cards = page.locator(".game-table-hand__card");
  await expect(cards).toHaveCount(6);
  await cards.first().scrollIntoViewIfNeeded();
  for (const card of await cards.all()) {
    await expect(card).toBeInViewport({ ratio: 1 });
  }
  await expectNoPageOverflow(page);
});

test("a guest can join a host's table from a second session", async ({ page, browser }) => {
  await page.goto("/#play?mode=host");
  await page.getByRole("button", { name: "Create lobby" }).click();
  const code = await page.locator(".lobby-code").innerText();

  const guest = await browser.newPage({ viewport: { width: 320, height: 680 } });
  try {
    await guest.goto(new URL("/#play?mode=join", page.url()).href);
    await guest.getByRole("textbox", { name: "Lobby code" }).fill(code.toLowerCase());
    await guest.getByRole("button", { name: "Find lobby" }).click();
    await expect(guest.getByRole("status")).toContainText("Enter your name");
    await guest.getByRole("textbox", { name: "Your name" }).fill("Casey");
    await guest.getByRole("button", { name: /Seat 2 Open/ }).click();
    await expect(guest.getByRole("heading", { name: "Waiting room" })).toBeVisible();
    await expect(page.getByText("Casey", { exact: true })).toBeVisible();
    await expectNoPageOverflow(guest);
  } finally {
    await guest.close();
  }
});
