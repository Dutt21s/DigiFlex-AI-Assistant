import { expect, test, type Page } from "@playwright/test";

// DFX-112: a multi-source citation's card stays open while the pointer or
// keyboard focus is in the badge or the card, so ‹ / › and the source link
// can actually be used.

const ANSWER = [
  "AI adoption is advancing faster than scaling [Capgemini report](https://example.com/capgemini) [McKinsey survey](https://example.com/mckinsey).",
  "",
  "A single-source claim [Reuters](https://example.com/reuters).",
].join("\n");

async function openChat(page: Page, answer = ANSWER) {
  const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") return route.fulfill(json([{ thread_id: "t1", title: "AI research" }]));
    if (path === "/api/threads/t1/messages") return route.fulfill(json([{ role: "user", content: "research" }, { role: "assistant", content: answer }]));
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json([]));
  });
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto("/");
  await page.getByRole("button", { name: "AI research" }).first().click();
  await expect(page.locator(".chat-message.assistant")).toContainText("AI adoption");
}

const badge = (page: Page) => page.getByRole("button", { name: "Citation 1: 2 sources" });
const card = (page: Page) => page.getByRole("group", { name: "Sources for citation 1" });

async function center(page: Page, selector: ReturnType<Page["locator"]>) {
  const b = (await selector.boundingBox())!;
  return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
}

test("the pointer can move from the badge into the card and use ‹ › and the link", async ({ page }) => {
  await openChat(page);
  const start = await center(page, badge(page));
  await page.mouse.move(start.x, start.y);
  await expect(card(page)).toBeVisible();
  await expect(badge(page)).toHaveAttribute("aria-expanded", "true");
  await expect(card(page).getByRole("link")).toHaveText("Capgemini report");
  // The claim is on the first line, so the card would be clipped above the
  // chat area; it opens below instead and stays fully inside it.
  const area = (await page.locator(".chat-scroll").boundingBox())!;
  const box = (await card(page).boundingBox())!;
  expect(box.y).toBeGreaterThanOrEqual(area.y);
  expect(box.x + box.width).toBeLessThanOrEqual(area.x + area.width);

  // Move slowly across the space between badge and card to the › button.
  const next = await center(page, card(page).getByRole("button", { name: "Next source" }));
  await page.mouse.move(next.x, next.y, { steps: 20 });
  await expect(card(page)).toBeVisible();
  await page.mouse.click(next.x, next.y);
  await expect(card(page)).toContainText("2 / 2");
  await expect(card(page).getByRole("link")).toHaveText("McKinsey survey");
  await expect(card(page).getByRole("link")).toHaveAttribute("href", "https://example.com/mckinsey");

  const prev = await center(page, card(page).getByRole("button", { name: "Previous source" }));
  await page.mouse.click(prev.x, prev.y);
  await expect(card(page)).toContainText("1 / 2");

  // The link can be reached and hovered without the card closing.
  const link = await center(page, card(page).getByRole("link"));
  await page.mouse.move(link.x, link.y, { steps: 10 });
  await page.waitForTimeout(400); // longer than the close delay
  await expect(card(page)).toBeVisible();

  // Leaving both badge and card closes it, after a short delay.
  await page.mouse.move(700, 800, { steps: 5 });
  await expect(card(page)).toBeHidden();
  await expect(badge(page)).toHaveAttribute("aria-expanded", "false");
});

test("keyboard: Tab into the card, page with Enter, Escape returns to the badge", async ({ page }) => {
  await openChat(page);
  await badge(page).focus();
  await expect(card(page)).toBeVisible();

  await page.keyboard.press("Tab");
  await expect(card(page).getByRole("button", { name: "Previous source" })).toBeFocused();
  await expect(card(page)).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(card(page).getByRole("button", { name: "Next source" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(card(page)).toContainText("2 / 2");
  await page.keyboard.press("Space");
  await expect(card(page)).toContainText("1 / 2");
  await page.keyboard.press("Tab");
  await expect(card(page).getByRole("link", { name: "Capgemini report" })).toBeFocused();
  await expect(card(page)).toBeVisible();

  await page.keyboard.press("Escape");
  await expect(card(page)).toBeHidden();
  await expect(badge(page)).toBeFocused();
});

test("keyboard: tabbing out of the card closes it", async ({ page }) => {
  await openChat(page);
  await badge(page).focus();
  for (let i = 0; i < 3; i++) await page.keyboard.press("Tab"); // ‹, ›, link
  await expect(card(page).getByRole("link")).toBeFocused();
  await page.keyboard.press("Tab"); // out, to the single-source badge
  await expect(card(page)).toBeHidden();
});

test("a single-source citation is still a plain link", async ({ page }) => {
  await openChat(page);
  const single = page.locator("a.cite-badge-single");
  await expect(single).toHaveAttribute("href", "https://example.com/reuters");
  await expect(single).toHaveAttribute("title", "Reuters");
});

test("mid-answer, the card opens above the badge and the pointer can still reach ›", async ({ page }) => {
  const filler = Array.from({ length: 8 }, (_, i) => `Paragraph ${i + 1} with enough words to take up a line or two of space.`).join("\n\n");
  await openChat(page, `${filler}\n\n${ANSWER}`);
  const start = await center(page, badge(page));
  await page.mouse.move(start.x, start.y);
  await expect(card(page)).toBeVisible();
  const box = (await card(page).boundingBox())!;
  expect(box.y + box.height).toBeLessThanOrEqual(start.y); // above the badge
  const next = await center(page, card(page).getByRole("button", { name: "Next source" }));
  await page.mouse.move(next.x, next.y, { steps: 20 });
  await page.mouse.click(next.x, next.y);
  await expect(card(page)).toContainText("2 / 2");
});
