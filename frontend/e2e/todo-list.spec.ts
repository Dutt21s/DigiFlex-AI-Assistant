import { expect, test, type Page } from "@playwright/test";

// DFX-77: the assistant's checklist for multi-step work shows in the activity
// panel, ticks off live from todo_updated events, shows "Step k of n" while
// it works, and is there again after switching chats.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });

const plan = (...statuses: string[]) =>
  ["Collect the Q3 numbers", "Compare with Q2", "Draft the summary", "Create the slides"].map((title, i) => ({
    id: String(i + 1), title, status: statuses[i] ?? "pending", note: "",
  }));

async function setup(page: Page, opts: { threads?: unknown[]; activityTodos?: unknown[] } = {}) {
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    const enc = new TextEncoder();
    (window as any).__streams = [] as ReadableStreamDefaultController[];
    window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (url.includes("/api/chat/stream")) {
        const stream = new ReadableStream({ start: (c) => { (window as any).__streams.push(c); } });
        return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }
      return realFetch(input, init);
    };
    (window as any).__push = (i: number, evt: unknown) =>
      (window as any).__streams[i].enqueue(enc.encode(`data: ${JSON.stringify(evt)}\n\n`));
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") return route.fulfill(json(opts.threads ?? []));
    if (path.endsWith("/activity")) {
      return route.fulfill(json({ skills: [], tools: [{ id: "todo_write", name: "todo_write", detail: "", status: "used" }],
                                  input_files: [], output_files: [], todos: opts.activityTodos ?? [] }));
    }
    if (path.endsWith("/messages")) return route.fulfill(json([{ role: "user", content: "Do the Q3 task" }]));
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    if (path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json({}));
  });
}

const push = (page: Page, evt: Record<string, unknown>) =>
  page.evaluate((e) => (window as any).__push(0, e), evt);
const planSection = (page: Page) => page.getByRole("region", { name: "Plan" });

test("the checklist appears and ticks off live, with a progress line", async ({ page }) => {
  await setup(page);
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("Get Q3 numbers, compare with Q2, draft a summary, make slides");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => (window as any).__streams.length)).toBe(1);

  await push(page, { type: "todo_updated", todos: plan() });
  const items = planSection(page).getByRole("listitem");
  await expect(items).toHaveCount(4);
  await expect(planSection(page)).toContainText("0/4");
  await expect(page.getByText("Step 1 of 4: Collect the Q3 numbers")).toBeVisible();

  await push(page, { type: "todo_updated", todos: plan("done", "in_progress") });
  await expect(planSection(page)).toContainText("1/4");
  await expect(items.nth(0).getByRole("img", { name: "Done" })).toBeVisible();
  await expect(items.nth(1).getByRole("img", { name: "In progress" })).toBeVisible();
  await expect(page.getByText("Step 2 of 4: Compare with Q2")).toBeVisible();
  await page.screenshot({ path: "test-results/dfx-77-checklist.png" });

  const blocked = plan("done", "blocked", "done", "done");
  blocked[1].note = "Q2 numbers aren't available";
  await push(page, { type: "todo_updated", todos: blocked });
  await expect(items.nth(1).getByRole("img", { name: "Blocked" })).toBeVisible();
  await expect(items.nth(1)).toContainText("Q2 numbers aren't available");
  await expect(page.getByText(/Step \d of 4/)).toHaveCount(0);            // nothing open: no progress line
  // The checklist tools aren't listed as tools used.
  await expect(page.getByRole("region", { name: "Tools" })).not.toContainText("todo_write");
});

test("the checklist is there again after switching chats", async ({ page }) => {
  await setup(page, { threads: [{ thread_id: "t-plan", title: "Q3 review" }], activityTodos: plan("done", "done", "in_progress") });
  await page.goto("/");
  await page.getByRole("button", { name: "Q3 review", exact: true }).click();
  await expect(planSection(page).getByRole("listitem")).toHaveCount(4);
  await expect(planSection(page)).toContainText("2/4");
  await expect(page.getByText(/Step 3 of 4/)).toHaveCount(0);             // not working right now
});

test("an old plan doesn't show a progress line for an unrelated question", async ({ page }) => {
  await setup(page, { threads: [{ thread_id: "t-plan", title: "Q3 review" }], activityTodos: plan("done", "in_progress") });
  await page.goto("/");
  await page.getByRole("button", { name: "Q3 review", exact: true }).click();
  await expect(planSection(page)).toContainText("1/4");
  await page.getByRole("textbox", { name: "Message" }).fill("What's the capital of France?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => (window as any).__streams.length)).toBe(1);
  await page.waitForTimeout(200);
  await expect(page.getByText(/Step \d of 4/)).toHaveCount(0);          // busy, but the plan didn't change
  await push(page, { type: "todo_updated", todos: plan("done", "done", "in_progress") });
  await expect(page.getByText("Step 3 of 4: Draft the summary")).toBeVisible();   // now it's live
});

test("a withdrawn early answer disappears", async ({ page }) => {
  await setup(page);
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("Do the four-step task");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => (window as any).__streams.length)).toBe(1);
  await push(page, { type: "token", text: "Here's a quick answer." });
  await expect(page.getByText("Here's a quick answer.")).toBeVisible();
  await push(page, { type: "retract" });
  await expect(page.getByText("Here's a quick answer.")).toHaveCount(0);
});
