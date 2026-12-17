import { expect, test, type Page } from "@playwright/test";

// DFX-102: every attached file is in Space with its details; Space can be
// searched, filtered and sorted; "New chat" starts a chat with the file
// attached; "Open chat" goes to the chat it was first sent in; the same
// file uploaded twice is one entry.

interface Doc {
  filename: string; file_id: string; type: string; size: number; uploaded_at: string;
  rag_chunks: number; status: "ready" | "no_text"; source_thread_id: string | null;
}
const doc = (filename: string, uploaded_at: string, extra: Partial<Doc> = {}): Doc => ({
  filename, file_id: `id-${filename.replace(/[^a-z0-9]/gi, "_")}`, type: filename.split(".").pop()!,
  size: 2048, uploaded_at, rag_chunks: 4, status: "ready", source_thread_id: null, ...extra,
});

async function mockBackend(page: Page, initial: Doc[] = [], threads: { thread_id: string; title: string }[] = []) {
  const documents = [...initial];
  const byContent = new Map<string, Doc>();
  const chatBodies: any[] = [];
  const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/documents" && req.method() === "POST") {
      const raw = req.postDataBuffer()?.toString("latin1") ?? "";
      const name = /filename="([^"]+)"/.exec(raw)?.[1] ?? "file";
      const content = raw.split("\r\n\r\n")[1]?.split("\r\n--")[0] ?? "";
      const existing = byContent.get(content);
      if (existing) return route.fulfill(json({ ...existing, duplicate: true, readable: true }));
      const d = doc(name, new Date().toISOString(), { size: content.length });
      documents.unshift(d);
      byContent.set(content, d);
      return route.fulfill(json({ ...d, duplicate: false, readable: true }));
    }
    if (path === "/api/chat/stream") {
      const body = req.postDataJSON();
      chatBodies.push(body);
      for (const a of body.attachments ?? []) {
        const d = documents.find((x) => x.file_id === a.file_id);
        if (d && !d.source_thread_id) d.source_thread_id = body.thread_id;
      }
      const events = [{ type: "token", text: "Here is the analysis." }, { type: "done", full_text: "Here is the analysis." }];
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") });
    }
    if (path === "/api/documents") return route.fulfill(json(documents));
    if (path === "/api/threads") return route.fulfill(json(threads));
    const m = /^\/api\/threads\/([^/]+)\/messages$/.exec(path);
    if (m) return route.fulfill(json([{ role: "user", content: `question in ${m[1]}` }, { role: "assistant", content: `answer in ${m[1]}` }]));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    if (path.startsWith("/api/files/")) return route.fulfill({ status: 200, contentType: "text/plain", body: "file text" });
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json({}));
  });
  return { documents, chatBodies };
}

const openSpace = async (page: Page) => {
  await page.getByRole("button", { name: "Space" }).first().click();
  return page.getByRole("list", { name: "Files in Space" });
};
const names = async (page: Page) => page.locator(".space-item-name").allTextContents();

async function attach(page: Page, name: string, content = "same bytes") {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Add files" }).click();
  await (await chooser).setFiles([{ name, mimeType: "text/plain", buffer: Buffer.from(content) }]);
}

test("a file attached in a chat is listed in Space as ready, with type, size and date", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await attach(page, "claim notes.txt", "Policy DX-4471");
  await expect(page.getByRole("button", { name: "Open claim notes.txt" })).toBeVisible();
  const list = await openSpace(page);
  const item = list.getByRole("listitem").filter({ hasText: "claim notes.txt" });
  await expect(item).toContainText("Text · 14 B");
  await expect(item).toContainText("Ready · 4 chunks");
});

test("New chat from Space starts a chat with the file attached, and it is sent", async ({ page }) => {
  const { chatBodies } = await mockBackend(page, [doc("Registration.pdf", "2026-12-10T10:00:00Z")]);
  await page.goto("/");
  await openSpace(page);
  await page.getByRole("button", { name: "Start new chat with Registration.pdf" }).click();
  await expect(page.getByRole("list", { name: "Files in Space" })).toHaveCount(0); // Space closed
  await expect(page.getByRole("button", { name: "Open Registration.pdf" })).toBeVisible(); // ready chip
  await page.getByRole("textbox", { name: "Message" }).fill("what is the registration number?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(chatBodies[0].attachments).toEqual([{ file_id: "id-Registration_pdf", filename: "Registration.pdf" }]);
});

test("Open chat goes to the conversation the file was first sent in", async ({ page }) => {
  await mockBackend(
    page,
    [doc("budget.xlsx", "2026-12-10T10:00:00Z", { source_thread_id: "t-budget" }), doc("notes.txt", "2026-12-11T10:00:00Z")],
    [{ thread_id: "t-budget", title: "Budget review" }],
  );
  await page.goto("/");
  const list = await openSpace(page);
  await expect(list.getByRole("listitem").filter({ hasText: "budget.xlsx" })).toContainText("From chat: Budget review");
  await expect(page.getByRole("button", { name: "Open chat for notes.txt" })).toHaveCount(0); // never sent
  await page.getByRole("button", { name: "Open chat for budget.xlsx" }).click();
  await expect(page.getByText("answer in t-budget")).toBeVisible();
});

test("search, type filter and sort", async ({ page }) => {
  await mockBackend(page, [
    doc("Resume.pdf", "2026-12-12T10:00:00Z", { size: 9000 }),
    doc("budget.xlsx", "2026-12-14T10:00:00Z", { size: 3000 }),
    doc("photo.png", "2026-12-13T10:00:00Z", { size: 50000 }),
    doc("Annual report.pdf", "2026-12-11T10:00:00Z", { size: 1000 }),
  ]);
  await page.goto("/");
  await openSpace(page);
  expect(await names(page)).toEqual(["budget.xlsx", "photo.png", "Resume.pdf", "Annual report.pdf"]); // newest first
  await page.getByLabel("Sort").selectOption("oldest");
  expect(await names(page)).toEqual(["Annual report.pdf", "Resume.pdf", "photo.png", "budget.xlsx"]);
  await page.getByLabel("Sort").selectOption("name");
  expect(await names(page)).toEqual(["Annual report.pdf", "budget.xlsx", "photo.png", "Resume.pdf"]);
  await page.getByLabel("Sort").selectOption("size");
  expect(await names(page)).toEqual(["photo.png", "Resume.pdf", "budget.xlsx", "Annual report.pdf"]);
  await page.getByLabel("File type").selectOption("pdf");
  expect(await names(page)).toEqual(["Resume.pdf", "Annual report.pdf"]);
  await page.getByRole("searchbox", { name: "Search Space" }).fill("annual");
  expect(await names(page)).toEqual(["Annual report.pdf"]);
  await expect(page.getByText("1 of 4 files")).toBeVisible();
  await page.getByRole("searchbox", { name: "Search Space" }).fill("zzz");
  await expect(page.getByText("No files match.")).toBeVisible();
});

test("the same file uploaded twice is one entry", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await attach(page, "notes.txt", "identical");
  await expect(page.getByRole("button", { name: "Open notes.txt" })).toBeVisible();
  await page.getByRole("button", { name: "Remove notes.txt" }).click();
  await attach(page, "notes copy.txt", "identical");
  // The chip shows the entry already in Space.
  await expect(page.getByRole("button", { name: "Open notes.txt" })).toContainText("Already in Space");
  await openSpace(page);
  expect(await names(page)).toEqual(["notes.txt"]);
  // Uploading it again in Space says so too.
  const chooser = page.waitForEvent("filechooser");
  await page.getByTitle("Upload files").click();
  await (await chooser).setFiles([{ name: "third copy.txt", mimeType: "text/plain", buffer: Buffer.from("identical") }]);
  await expect(page.getByRole("status").filter({ hasText: "already in Space" })).toContainText('"third copy.txt" is already in Space as "notes.txt".');
  expect(await names(page)).toEqual(["notes.txt"]);
});

test("View in Space opens the viewer on top; closing returns to Space", async ({ page }) => {
  await mockBackend(page, [doc("notes.txt", "2026-12-10T10:00:00Z")]);
  await page.goto("/");
  await openSpace(page);
  await page.getByRole("button", { name: "View notes.txt" }).click();
  const viewer = page.getByRole("dialog", { name: "Viewing notes.txt" });
  await expect(viewer.frameLocator("iframe").getByText("file text")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(viewer).toHaveCount(0);
  await expect(page.getByRole("list", { name: "Files in Space" })).toBeVisible();
});

test("Space fits a 360 px screen", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await mockBackend(page, [doc("a very long file name for the quarterly budget review 2027.xlsx", "2026-12-10T10:00:00Z", { source_thread_id: "t1" })],
    [{ thread_id: "t1", title: "Budget" }]);
  await page.goto("/");
  // Below 720 px Home has no navigation (logged separately); use the chat menu.
  await page.getByRole("textbox", { name: "Message" }).fill("hello");
  await page.keyboard.press("Enter");
  await page.getByRole("button", { name: "Open menu" }).click();
  await page.getByRole("button", { name: "Space" }).click();
  await expect(page.getByRole("button", { name: /Start new chat with/ })).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});
