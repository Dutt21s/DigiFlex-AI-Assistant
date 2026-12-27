import { expect, test, type Page } from "@playwright/test";

// DFX-78: the assistant asks the user to choose on a card instead of
// guessing. Picking, typing your own answer and skipping each resume the
// run; the card comes back when the chat is reopened.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const sse = (...events: unknown[]) => ({
  status: 200,
  contentType: "text/event-stream",
  body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
});

const FORMAT = {
  header: "Format",
  question: "Should the meeting report be a document or slides?",
  options: [
    { label: "Document", description: "A Word file with sections" },
    { label: "Slides", description: "A short deck for presenting" },
  ],
  multi_select: false,
};
const AUDIENCE = {
  header: "Audience",
  question: "Who will read it?",
  options: [{ label: "Board" }, { label: "Team" }, { label: "Clients" }],
  multi_select: true,
};
const question = (...questions: unknown[]) => ({ type: "interrupt", kind: "question", tool_call_id: "q1", questions });

async function setup(page: Page, opts: { approval?: unknown; threads?: unknown[]; messages?: unknown[];
                                          answerStatus?: number } = {}) {
  const answers: unknown[] = [];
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
    (window as any).__end = (i: number) => (window as any).__streams[i].close();
  });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/chat/answer") {
      answers.push(route.request().postDataJSON());
      if (opts.answerStatus) {
        return route.fulfill({ status: opts.answerStatus, contentType: "application/json",
                               body: JSON.stringify({ detail: "This conversation has no question waiting for an answer." }) });
      }
      return route.fulfill(sse({ type: "token", text: "Here is your deck." },
                                { type: "done", full_text: "Here is your deck.", title: null }));
    }
    if (path === "/api/threads") return route.fulfill(json(opts.threads ?? []));
    if (path.endsWith("/approval")) return route.fulfill(json(opts.approval ?? null));
    if (path.endsWith("/messages")) return route.fulfill(json(opts.messages ?? []));
    if (path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    return route.fulfill(json({}));
  });
  return { answers };
}

const push = (page: Page, i: number, evt: Record<string, unknown>) =>
  page.evaluate(([n, e]) => (window as any).__push(n, e), [i, evt] as const);

async function askedWith(page: Page, ...questions: unknown[]) {
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("Write a report for the meeting");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => (window as any).__streams.length)).toBe(1);
  await push(page, 0, question(...questions));
  const card = page.getByRole("form", { name: "Question from the assistant" });
  await expect(card).toBeVisible();
  return card;
}

test("picking a choice answers the question and resumes the run", async ({ page }) => {
  const api = await setup(page);
  const card = await askedWith(page, FORMAT);
  await expect(card).toContainText("Should the meeting report be a document or slides?");
  await expect(card).toContainText("A short deck for presenting");
  // Waiting for the answer: the composer is paused.
  await expect(page.getByRole("textbox", { name: "Message" })).toBeDisabled();
  const send = card.getByRole("button", { name: "Send answer" });
  await expect(send).toBeDisabled();                       // nothing chosen yet
  await card.getByRole("radio", { name: /Slides/ }).check();
  await page.screenshot({ path: "test-results/dfx-78-question-card.png" });
  await send.click();

  await expect(card).toHaveCount(0);
  expect(api.answers).toEqual([{ thread_id: expect.any(String), answers: [{ selected: ["Slides"], other: null }] }]);
  await expect(page.getByText("Format", { exact: false }).first()).toBeVisible();
  await expect(page.locator(".chat-message.user").last()).toHaveText(/Slides/);
  await expect(page.getByText("Here is your deck.")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Message" })).toBeEnabled();
});

test("typing your own answer works", async ({ page }) => {
  const api = await setup(page);
  const card = await askedWith(page, FORMAT);
  await card.getByPlaceholder("Type your own answer").fill("A one-page memo");
  await card.getByRole("button", { name: "Send answer" }).click();
  expect(api.answers).toEqual([{ thread_id: expect.any(String), answers: [{ selected: [], other: "A one-page memo" }] }]);
  await expect(page.locator(".chat-message.user").last()).toHaveText(/A one-page memo/);
});

test("skipping lets the assistant decide", async ({ page }) => {
  const api = await setup(page);
  const card = await askedWith(page, FORMAT);
  await card.getByRole("button", { name: /Skip/ }).click();
  expect(api.answers).toEqual([{ thread_id: expect.any(String), skipped: true }]);
  await expect(page.locator(".chat-message.user").last()).toHaveText(/Skipped the question/);
});

test("several questions, one multi-select, on one card", async ({ page }) => {
  const api = await setup(page);
  const card = await askedWith(page, FORMAT, AUDIENCE);
  await card.getByRole("radio", { name: /Document/ }).check();
  await card.getByRole("checkbox", { name: "Board" }).check();
  await card.getByRole("checkbox", { name: "Team" }).check();
  await card.getByRole("button", { name: "Send answer" }).click();
  expect(api.answers).toEqual([{ thread_id: expect.any(String), answers: [
    { selected: ["Document"], other: null }, { selected: ["Board", "Team"], other: null }] }]);
  await expect(page.locator(".chat-message.user").last()).toHaveText("Format: Document · Audience: Board, Team");
});

test("reopening a chat that waits for an answer shows the card again", async ({ page }) => {
  await setup(page, {
    threads: [{ thread_id: "t-q", title: "Meeting report" }],
    messages: [{ role: "user", content: "Write a report for the meeting" }],
    approval: { kind: "question", tool_call_id: "q1", questions: [FORMAT] },
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Meeting report", exact: true }).click();   // the sidebar entry
  const card = page.getByRole("form", { name: "Question from the assistant" });
  await expect(card).toBeVisible();
  await expect(card).toContainText("Should the meeting report be a document or slides?");
  await expect(page.getByRole("textbox", { name: "Message" })).toBeDisabled();
});

test("if sending the answer fails, the card comes back instead of a stuck chat", async ({ page }) => {
  const api = await setup(page, { answerStatus: 400, approval: { kind: "question", tool_call_id: "q1", questions: [FORMAT] } });
  const card = await askedWith(page, FORMAT);
  await card.getByRole("radio", { name: /Slides/ }).check();
  await card.getByRole("button", { name: "Send answer" }).click();
  expect(api.answers).toHaveLength(1);
  // Still paused on the server: the card is shown again and the composer waits.
  await expect(page.getByRole("form", { name: "Question from the assistant" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Message" })).toBeDisabled();
});

test("a card for a chat you left doesn't show up in the chat you're in", async ({ page }) => {
  await setup(page, { threads: [{ thread_id: "t-other", title: "Other chat" }],
                      messages: [{ role: "user", content: "earlier question" }] });
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("Write a report for the meeting");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => page.evaluate(() => (window as any).__streams.length)).toBe(1);
  await page.getByRole("button", { name: "Other chat", exact: true }).click();
  await expect(page.getByText("earlier question")).toBeVisible();
  await push(page, 0, question(FORMAT));                     // the first chat pauses on a question
  await page.waitForTimeout(300);
  await expect(page.getByRole("form", { name: "Question from the assistant" })).toHaveCount(0);
});

test("focus moves to the card so the keyboard can answer", async ({ page }) => {
  await setup(page);
  await askedWith(page, FORMAT);
  await expect(page.getByRole("radio", { name: /Document/ })).toBeFocused();
});
