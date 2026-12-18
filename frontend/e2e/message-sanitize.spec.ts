import { expect, test, type Page } from "@playwright/test";

// DFX-71: assistant messages are rendered from model output, sanitised by
// DOMPurify (citations.ts). Hostile markup must not run or survive, while
// markdown, citations and generated-file links keep working.

const HOSTILE = [
  "Here is the summary.",
  "",
  "| Item | Amount |",
  "|------|--------|",
  "| Rent | 1200 |",
  "",
  "Prices rose last year [Reuters](https://example.com/reuters).",
  "",
  "Download [report.pdf](/api/generated/report.pdf).",
  "",
  "<script>window.__xss = 'script'</script>",
  '<img src="x" onerror="window.__xss = \'img\'">',
  '<iframe src="javascript:window.top.__xss = \'iframe\'"></iframe>',
  '<a href="https://example.com/safe" onclick="window.__xss = \'onclick\'">safe link</a>',
  "[click me](javascript:window.__xss='js-link')",
  '<svg><animate attributeName="href" to="javascript:window.__xss=\'smil\'" /><a><text>svg</text></a></svg>',
  '<form action="javascript:window.__xss=\'form\'"><button>go</button></form>',
  '<p style="background:url(javascript:alert(1))" class="evil" id="evil">styled</p>',
].join("\n");

async function mockBackend(page: Page) {
  const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") return route.fulfill(json([{ thread_id: "t1", title: "Budget review" }]));
    if (path === "/api/threads/t1/messages") {
      return route.fulfill(json([{ role: "user", content: "summarise" }, { role: "assistant", content: HOSTILE }]));
    }
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    if (path.startsWith("/api/generated/")) return route.fulfill({ status: 200, contentType: "text/plain", body: "report text" });
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json([]));
  });
}

test("hostile markup in an assistant message is stripped; markdown, citations and file links still work", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  const dialogs: string[] = [];
  page.on("dialog", (d) => { dialogs.push(d.message()); void d.dismiss(); });
  await mockBackend(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Budget review" }).first().click();

  const msg = page.locator(".chat-message.assistant").last();
  await expect(msg).toContainText("Here is the summary.");

  // Markdown still renders.
  await expect(msg.locator("table td").first()).toHaveText("Rent");
  // The citation becomes a badge linking to its source.
  await expect(msg.locator("a.cite-badge")).toHaveAttribute("href", "https://example.com/reuters");
  // A safe link keeps its href but loses its handler.
  await expect(msg.getByRole("link", { name: "safe link" })).toHaveAttribute("href", "https://example.com/safe");

  // Nothing hostile survives in the DOM.
  for (const selector of ["script", "img", "iframe", "svg", "animate", "form", "[onerror]", "[onclick]", "[style]", "#evil", ".evil"]) {
    await expect(msg.locator(selector), selector).toHaveCount(0);
  }
  const hrefs = await msg.locator("a[href]").evaluateAll((as) => as.map((a) => a.getAttribute("href") ?? ""));
  expect(hrefs.filter((h) => /^\s*javascript:/i.test(h))).toEqual([]);

  // Clicking what is left runs nothing.
  await msg.getByText("click me").click();
  expect(await page.evaluate(() => (window as any).__xss)).toBeUndefined();
  expect(dialogs).toEqual([]);

  // A generated-file link still opens the viewer.
  await msg.getByRole("link", { name: "report.pdf" }).click();
  await expect(page.getByRole("dialog", { name: "Viewing report.pdf" })).toBeVisible();
});
