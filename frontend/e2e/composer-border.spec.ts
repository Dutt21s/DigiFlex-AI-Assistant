import { expect, test, type Locator, type Page } from "@playwright/test";

// DFX-103: the composer is one box with one border; keyboard focus shows as a
// ring on that box, never as a second border inside it.

async function mockBackend(page: Page) {
  await page.route("**/api/**", (r) => {
    const p = new URL(r.request().url()).pathname;
    if (p === "/api/chat/stream")
      return r.fulfill({ status: 200, contentType: "text/event-stream", body: 'data: {"type":"done","full_text":"Hi there."}\n\n' });
    const body = p.endsWith("threads") || p.endsWith("documents") ? [] : p.endsWith("activity")
      ? { skills: [], tools: [], input_files: [], output_files: [] } : {};
    return r.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
}

const style = (el: Locator) => el.evaluate((node) => {
  const cs = getComputedStyle(node);
  return { outline: cs.outlineStyle, outlineWidth: cs.outlineWidth, border: cs.borderTopWidth, borderColor: cs.borderTopColor, shadow: cs.boxShadow };
});

async function checkComposer(page: Page, box: Locator, textarea: Locator) {
  await page.locator("body").click({ position: { x: 2, y: 2 } });
  const idle = await style(box);
  expect(idle.border).toBe("1px");

  await textarea.focus();
  const inner = await style(textarea);
  // No second border: the textarea draws neither an outline nor a border.
  expect(inner.outline === "none" || inner.outlineWidth === "0px").toBe(true);
  expect(inner.border).toBe("0px");
  // Focus is clearly visible on the outer box: its border changes and a ring appears.
  const focused = await style(box);
  expect(focused.border).toBe("1px");
  expect(focused.borderColor).not.toBe(idle.borderColor);
  expect(focused.shadow).toContain("0px 0px 0px 3px");
}

for (const colorScheme of ["light", "dark"] as const) {
  test.describe(`${colorScheme} OS theme`, () => {
    test.use({ colorScheme });

    test("Home composer: one border, focus ring on the box", async ({ page }) => {
      await mockBackend(page);
      await page.goto("/");
      await checkComposer(page, page.locator(".lp-composer"), page.getByRole("textbox", { name: "Message" }));
    });

    test("chat composer: one border, focus ring on the box", async ({ page }) => {
      await mockBackend(page);
      await page.goto("/");
      await page.getByRole("textbox", { name: "Message" }).fill("hello");
      await page.keyboard.press("Enter");
      await expect(page.getByText("Hi there.")).toBeVisible();
      await checkComposer(page, page.locator(".composer-input"), page.locator("#chat-message-input"));
    });
  });
}

test("keyboard: tabbing into the chat composer shows the ring", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("hello");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Hi there.")).toBeVisible();
  await page.getByRole("button", { name: "Add files" }).focus();
  await page.keyboard.press("Shift+Tab"); // back into the textarea
  await expect(page.locator("#chat-message-input")).toBeFocused();
  expect((await style(page.locator(".composer-input"))).shadow).toContain("0px 0px 0px 3px");
});
