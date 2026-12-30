import { expect, test, type Page } from "@playwright/test";

// DFX-143: the model's own citation markup (U+E200 "cite" U+E202 "turn0search0"
// U+E201, private-use characters) never shows, live while the answer streams
// (even split across tokens) or in a chat saved before the backend stripped it.
// Our [title](url) citations still become badges.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const OPEN = "\uE200", SEP = "\uE202", CLOSE = "\uE201";
const PRIVATE_USE = /[\uE200-\uE2FF]/;
const STORED = `The concert is on 5 Jan [Gig listing](https://example.com/gigs).${OPEN}cite${SEP}turn0search0${CLOSE} Tickets sell fast.`;

async function setup(page: Page) {
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    const enc = new TextEncoder();
    (window as any).__sse = { controller: null as ReadableStreamDefaultController | null };
    window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/chat/stream")) {
        const stream = new ReadableStream({ start: (c) => { (window as any).__sse.controller = c; } });
        return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }
      return realFetch(input, init);
    };
    (window as any).__push = (evt: unknown) =>
      (window as any).__sse.controller.enqueue(enc.encode(`data: ${JSON.stringify(evt)}\n\n`));
    (window as any).__end = () => (window as any).__sse.controller.close();
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") return route.fulfill(json([{ thread_id: "t1", title: "Concert dates" }]));
    if (path === "/api/threads/t1/messages") {
      return route.fulfill(json([{ role: "user", content: "when is the concert?" }, { role: "assistant", content: STORED }]));
    }
    if (path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    return route.fulfill(json({}));
  });
}

const push = (page: Page, evt: Record<string, unknown>) => page.evaluate((e) => (window as any).__push(e), evt);

test("markup split across streamed tokens never shows, and the citation badge stays", async ({ page }) => {
  await setup(page);
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("when is the concert?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => Boolean((window as any).__sse.controller))).toBe(true);

  const msg = page.locator(".chat-message.assistant").last();
  await push(page, { type: "token", text: "The concert is on 5 Jan [Gig listing](https://example.com/gigs)." });
  // The span arrives in pieces: opener, then its name, then the rest.
  await push(page, { type: "token", text: `${OPEN}ci` });
  await push(page, { type: "token", text: `te${SEP}turn0` });
  await expect(msg).toContainText("The concert is on 5 Jan");
  const partial = await msg.innerText();   // the span is still open here
  expect(partial).not.toMatch(PRIVATE_USE);
  expect(partial).not.toContain("cite");
  expect(partial).not.toContain("turn0");
  await push(page, { type: "token", text: `search0${CLOSE} Tickets sell fast.` });
  await expect(msg).toContainText("Tickets sell fast.");
  const live = await msg.innerText();
  expect(live).not.toMatch(PRIVATE_USE);
  expect(live).not.toContain("turn0search0");

  await push(page, { type: "done", full_text: "The concert is on 5 Jan [Gig listing](https://example.com/gigs). Tickets sell fast.", title: null });
  await page.evaluate(() => (window as any).__end());
  await expect(msg.locator("a.cite-badge")).toHaveAttribute("href", "https://example.com/gigs");
});

test("a chat saved with the markup opens without it", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await setup(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Concert dates" }).first().click();

  const msg = page.locator(".chat-message.assistant").last();
  await expect(msg).toContainText("Tickets sell fast.");
  const text = await msg.innerText();
  expect(text).not.toMatch(PRIVATE_USE);
  expect(text).not.toContain("turn0search0");
  await expect(msg.locator("a.cite-badge")).toHaveAttribute("href", "https://example.com/gigs");
});
