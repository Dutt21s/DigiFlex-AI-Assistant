import { expect, test, type Page } from "@playwright/test";

// DFX-139: a new chat is listed in Recent chats as soon as its first answer
// finishes, without clicking anything. DFX-140: its model-written title
// arrives as a "title" event after "done" and replaces the first-message
// title; the composer is free as soon as the answer is done.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });

async function setup(page: Page) {
  const threads: { thread_id: string; title: string }[] = [];
  let threadCalls = 0;
  await page.addInitScript(() => {
    const realFetch = window.fetch.bind(window);
    const enc = new TextEncoder();
    // Every chat stream is fed by the test, one event at a time; several can be open.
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
    if (path === "/api/threads") {
      threadCalls += 1;
      return route.fulfill(json(threads));
    }
    if (path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    return route.fulfill(json({}));
  });
  return { threads, calls: () => threadCalls };
}

const push = (page: Page, i: number, evt: Record<string, unknown>) =>
  page.evaluate(([n, e]) => (window as any).__push(n, e), [i, evt] as const);
const end = (page: Page, i: number) => page.evaluate((n) => (window as any).__end(n), i);
const streams = (page: Page) => page.evaluate(() => (window as any).__streams.length);
const recent = (page: Page) => page.getByRole("complementary", { name: "Chat sidebar" }).locator(".thread-title");

async function send(page: Page, text: string, expectedStreams: number) {
  await page.getByRole("textbox", { name: "Message" }).fill(text);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => streams(page)).toBe(expectedStreams);
}

test("a new chat is listed when its first answer finishes, then gets its real title", async ({ page }) => {
  const api = await setup(page);
  await page.goto("/");
  await expect(recent(page)).toHaveCount(0);

  await send(page, "WHAT THIS IMAGE ALL ABOUT", 1);
  // The server has created the chat with a tidy first-message title.
  api.threads.push({ thread_id: "t-1", title: "What this image all about" });
  await push(page, 0, { type: "token", text: "A cat sleeping on a red sofa." });
  await push(page, 0, { type: "done", full_text: "A cat sleeping on a red sofa.", title: null });

  // Listed straight away, without starting another chat or switching threads.
  await expect(recent(page)).toHaveText(["What this image all about"]);
  // The answer is done, so the composer is free even though the title is still coming.
  await page.getByRole("textbox", { name: "Message" }).fill("and the colour?");
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();

  api.threads[0].title = "Cat napping on a red sofa";
  await push(page, 0, { type: "title", title: "Cat napping on a red sofa" });
  await expect(recent(page)).toHaveText(["Cat napping on a red sofa"]);
  await end(page, 0);
});

test("a chat paused on an approval is listed too", async ({ page }) => {
  const api = await setup(page);
  await page.goto("/");
  await send(page, "make a report file", 1);
  api.threads.push({ thread_id: "t-2", title: "Make a report file" });
  const call = { tool_call_id: "c1", tool_name: "generate_file", tool_args: { file_type: "pdf", filename: "report" },
                 risk: "write" };
  await push(page, 0, { type: "interrupt", tool_name: "generate_file", tool_args: call.tool_args, tool_calls: [call] });
  await expect(recent(page)).toHaveText(["Make a report file"]);
});

test("a finished stream still sending its title doesn't free a newer one", async ({ page }) => {
  const api = await setup(page);
  await page.goto("/");
  await send(page, "first question", 1);
  api.threads.push({ thread_id: "t-3", title: "First question" });
  await push(page, 0, { type: "done", full_text: "First answer.", title: null });
  await expect(recent(page)).toHaveText(["First question"]);

  await send(page, "second question", 2);       // the first stream is still open (title pending)
  await push(page, 0, { type: "title", title: "First question answered" });
  await end(page, 0);                            // the old run ends while the new one is running
  await expect(recent(page)).toHaveText(["First question"]);
  await page.waitForTimeout(300);                // give the old run's clean-up time to (wrongly) free the composer
  await expect(page.getByRole("textbox", { name: "Message" })).toBeDisabled();   // still busy with the second

  await push(page, 1, { type: "done", full_text: "Second answer.", title: "First question answered" });
  await expect(page.getByRole("textbox", { name: "Message" })).toBeEnabled();
  await end(page, 1);
  expect(api.calls()).toBeGreaterThan(1);
});

test("an error after the answer is done never shows up as a message", async ({ page }) => {
  const api = await setup(page);
  await page.goto("/");
  await send(page, "hello there", 1);
  api.threads.push({ thread_id: "t-4", title: "Hello there" });
  await push(page, 0, { type: "token", text: "Hi! How can I help?" });
  await push(page, 0, { type: "done", full_text: "Hi! How can I help?", title: null });
  await push(page, 0, { type: "error", message: "database is locked" });   // only the title was still coming
  await end(page, 0);
  await expect(page.getByText("Hi! How can I help?")).toBeVisible();
  await page.waitForTimeout(200);
  await expect(page.getByText("Something went wrong")).toHaveCount(0);
  await expect(recent(page)).toHaveText(["Hello there"]);
});
