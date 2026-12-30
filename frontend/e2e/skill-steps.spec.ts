import { expect, test, type Page } from "@playwright/test";

// DFX-121: a skill's tool calls (reasoning_step events, DFX-115) show live
// while it runs, then collapse into "Used N tools" on the answer. The
// activity panel keeps listing chat-turn tools only.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });

/** The chat stream is a ReadableStream the test feeds one event at a time
 *  (route.fulfill can only send a whole body at once). */
async function setup(page: Page) {
  const activityCalls: string[] = [];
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
    if (path === "/api/threads" || path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/activity")) {
      activityCalls.push(path);
      return route.fulfill(json({ skills: ["Data Analysis"], tools: [], input_files: [], output_files: [] }));
    }
    return route.fulfill(json({}));
  });
  return { activityCalls };
}

const push = (page: Page, evt: Record<string, unknown>) => page.evaluate((e) => (window as any).__push(e), evt);
const step = (index: number, tool: string, status: string, summary = "") =>
  ({ type: "reasoning_step", skill_id: "data-analysis", tool_call_id: `c${index}`, index, tool, summary, status });

async function send(page: Page, text: string) {
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill(text);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => Boolean((window as any).__sse.controller))).toBe(true);
}

test("skill steps appear live, in order, and update their status", async ({ page }) => {
  await setup(page);
  await send(page, "sales by year");
  await push(page, { type: "status", text: "Running skill: Data Analysis…" });
  await push(page, { type: "skill_selected", skill_id: "data-analysis", skill_name: "Data Analysis", confidence: null, trigger: "intent" });
  await push(page, step(1, "analyze_data", "running", "operation: groupby_sum, column: SALES, group_by: YEAR_ID"));

  const live = page.getByRole("region", { name: "Skill steps" });
  const items = live.getByRole("listitem");
  await expect(items).toHaveCount(1);
  await expect(items.nth(0)).toContainText("analyze_data");
  await expect(items.nth(0)).toContainText("operation: groupby_sum, column: SALES");
  await expect(items.nth(0)).toContainText("Running");

  await push(page, step(1, "analyze_data", "done", "operation: groupby_sum, column: SALES, group_by: YEAR_ID"));
  await push(page, step(2, "generate_file", "blocked", "file_type: pdf"));
  await push(page, step(3, "analyze_data", "running", "operation: describe"));
  await expect(items).toHaveCount(3); // one line per tool call, not per event
  await expect(items.nth(0)).toContainText("Done");
  await expect(items.nth(1)).toContainText("generate_file");
  await expect(items.nth(1)).toContainText("Not allowed for this skill");
  await expect(items.nth(2)).toContainText("Running");
  await push(page, step(3, "analyze_data", "error", "operation: describe"));
  await expect(items.nth(2)).toContainText("Failed");

  // The answer arrives: the live list goes, and the steps stay with the answer, collapsed.
  await push(page, { type: "token", text: "Sales by year are ready." });
  await push(page, { type: "done", full_text: "Sales by year are ready.", title: null });
  await page.evaluate(() => (window as any).__end());
  await expect(live).toHaveCount(0);
  const answer = page.locator(".chat-message.assistant").filter({ hasText: "Sales by year are ready." });
  const summary = answer.locator("details.skill-steps-done");
  await expect(summary.locator("summary")).toHaveText("Used 3 tools · 1 failed, 1 not allowed");
  await expect(summary.getByRole("listitem").first()).toBeHidden(); // collapsed
  await summary.locator("summary").click();
  await expect(summary.getByRole("listitem")).toHaveText([/analyze_data/, /generate_file/, /analyze_data/]);
});

test("tools that ran and failed are counted as failed, not as \"didn't run\"", async ({ page }) => {
  // DFX-149: Web Research showed "Used 4 tools · 2 didn't run" for two web_fetch calls a site refused.
  await setup(page);
  await send(page, "concerts in Kolkata");
  await push(page, step(1, "web_search", "done", "query: Kolkata concerts"));
  await push(page, step(2, "web_fetch", "done", "url: https://example.com/a"));
  await push(page, step(3, "web_fetch", "error", "url: https://example.com/b"));
  await push(page, step(4, "web_fetch", "error", "url: https://example.com/c"));
  await push(page, { type: "token", text: "Two shows found." });
  await push(page, { type: "done", full_text: "Two shows found.", title: null });
  await page.evaluate(() => (window as any).__end());
  const summary = page.locator(".chat-message.assistant").filter({ hasText: "Two shows found." })
    .locator("details.skill-steps-done summary");
  await expect(summary).toHaveText("Used 4 tools · 2 failed");
});

test("an answer without skill steps has no steps section", async ({ page }) => {
  await setup(page);
  await send(page, "hello");
  await push(page, { type: "token", text: "Hi there." });
  await push(page, { type: "done", full_text: "Hi there.", title: null });
  await page.evaluate(() => (window as any).__end());
  await expect(page.getByText("Hi there.")).toBeVisible();
  await expect(page.locator(".skill-steps")).toHaveCount(0);
});

test("skill steps stay out of the activity panel", async ({ page }) => {
  const { activityCalls } = await setup(page);
  await page.setViewportSize({ width: 1400, height: 900 });
  await send(page, "sales by year");
  await push(page, step(1, "analyze_data", "running", "operation: groupby_sum"));
  await push(page, step(1, "analyze_data", "done", "operation: groupby_sum"));
  await push(page, { type: "done", full_text: "Done.", title: null });
  await page.evaluate(() => (window as any).__end());
  await expect.poll(() => activityCalls.length).toBeGreaterThan(0);
  const panel = page.locator(".activity-panel").first();
  if (!(await panel.isVisible())) await page.getByRole("button", { name: /Activity/ }).first().click();
  await expect(panel).toBeVisible();
  await expect(panel.getByRole("region", { name: "Tools" })).toContainText("No tools used yet."); // chat-turn tools only
  await expect(panel).not.toContainText("analyze_data");
});
