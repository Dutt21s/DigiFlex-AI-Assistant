import { expect, test, type Page } from "@playwright/test";

// Files in the composer:
// DFX-98  a file attached on Home is shown and sent with the first message
// DFX-99  attachments are sent as {file_id, filename}, not as [File: …] text
// DFX-100 a "+" button opens the file picker directly; drag-and-drop and paste
// DFX-101 one chip per file with upload status; Send waits; failed → retry/remove

const DOCX = { name: "Detailed Intimation (2).docx", mime: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" };
const FILES = [
  DOCX,
  { name: "resume.pdf", mime: "application/pdf" },
  { name: "budget.xlsx", mime: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" },
  { name: "sales.csv", mime: "text/csv" },
  { name: "notes.txt", mime: "text/plain" },
  { name: "photo.png", mime: "image/png" },
];

interface Sent { thread_id: string; message: string; attachments: { file_id: string; filename: string }[] }
interface MockOptions {
  delayMs?: Record<string, number>; // per local file name
  failTimes?: Record<string, number>; // fail this many uploads of a name first
  unreadable?: string[];
  savedAs?: (n: string) => string;
  chatError?: string;
}

const idFor = (name: string) => `id-${name}`;
const names = (body: Sent) => body.attachments.map((a) => a.filename);

async function mockBackend(page: Page, opts: MockOptions = {}) {
  const captured = { chatBodies: [] as Sent[], uploads: [] as string[] };
  const documents: { filename: string; file_id: string }[] = [];
  const failures: Record<string, number> = { ...(opts.failTimes ?? {}) };
  const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/documents" && req.method() === "POST") {
      const raw = req.postDataBuffer()?.toString("latin1") ?? "";
      const local = /filename="([^"]+)"/.exec(raw)?.[1] ?? "file";
      captured.uploads.push(local);
      if (opts.delayMs?.[local]) await new Promise((r) => setTimeout(r, opts.delayMs![local]));
      if (failures[local]) {
        failures[local] -= 1;
        return route.fulfill(json({ detail: `Couldn't read '${local}': file is corrupt` }, 400));
      }
      const filename = opts.savedAs ? opts.savedAs(local) : local;
      documents.push({ filename, file_id: idFor(filename) });
      return route.fulfill(json({ filename, file_id: idFor(filename), rag_chunks: 3, readable: !opts.unreadable?.includes(local) }));
    }
    if (path === "/api/chat/stream") {
      captured.chatBodies.push(req.postDataJSON());
      if (opts.chatError) return route.fulfill(json({ detail: opts.chatError }, 400));
      const events = [{ type: "token", text: "Here is the analysis." }, { type: "done", full_text: "Here is the analysis." }];
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") });
    }
    if (path === "/api/documents") return route.fulfill(json(documents));
    if (path === "/api/threads") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    return route.fulfill(json({}));
  });
  return captured;
}

const asPayload = (files: { name: string; mime: string }[]) =>
  files.map((f) => ({ name: f.name, mimeType: f.mime, buffer: Buffer.from("test content") }));

/** One click on "+" opens the picker (the filechooser event proves it). */
async function addFiles(page: Page, files: { name: string; mime: string }[]) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Add files" }).click();
  const fc = await chooser;
  expect(fc.isMultiple()).toBe(true);
  await fc.setFiles(asPayload(files));
}

const tray = (page: Page) => page.getByRole("list", { name: "Attached files" }).first();
const chip = (page: Page, name: string) => tray(page).getByRole("listitem").filter({ hasText: name });
const send = (page: Page) => page.getByRole("button", { name: "Send message" });
const box = (page: Page) => page.getByRole("textbox", { name: "Message" });

test("Home: + → pick a .docx → chip → send carries the file", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await addFiles(page, [DOCX]);
  await expect(chip(page, DOCX.name)).toContainText("12 B"); // ready: shows the size
  await expect(box(page)).toHaveValue("");

  await box(page).fill("analyse the file");
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].message).toBe("analyse the file");
  expect(captured.chatBodies[0].attachments).toEqual([{ file_id: idFor(DOCX.name), filename: DOCX.name }]);
  const bubble = page.locator(".chat-message.user");
  await expect(bubble.getByRole("list", { name: "Attached files" }).getByText(DOCX.name)).toBeVisible();
  await expect(bubble).not.toContainText("[File:");
  await expect(page.locator(".composer").getByRole("list", { name: "Attached files" })).toHaveCount(0);
});

test("no popover or Space tab in the composer; the picker accepts supported types", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await expect(page.getByRole("button", { name: /^Attach/ })).toHaveCount(0);
  await expect(page.getByText(/From Space|From Device|Choose files/)).toHaveCount(0);
  const accept = await page.locator('input[type="file"]').first().getAttribute("accept");
  for (const ext of [".pdf", ".docx", ".xlsx", ".pptx", ".csv", ".png", ".jpg"]) expect(accept).toContain(ext);
});

test("keyboard: Tab reaches +, Enter opens the picker", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await box(page).focus();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "Add files" })).toBeFocused();
  const chooser = page.waitForEvent("filechooser");
  await page.keyboard.press("Enter");
  await chooser;
});

test("two files: two chips, Send waits until both are ready", async ({ page }) => {
  const captured = await mockBackend(page, { delayMs: { "resume.pdf": 1500 } });
  await page.goto("/");
  await box(page).fill("compare these");
  await addFiles(page, FILES.slice(0, 2));
  await expect(tray(page).getByRole("listitem")).toHaveCount(2);
  await expect(chip(page, "resume.pdf")).toContainText(/Uploading|Reading file/);
  await expect(send(page)).toBeDisabled();
  await page.keyboard.press("Enter"); // Enter doesn't send either
  expect(captured.chatBodies).toHaveLength(0);
  await expect(chip(page, "resume.pdf")).toContainText("12 B");
  await expect(send(page)).toBeEnabled();
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(names(captured.chatBodies[0])).toEqual([DOCX.name, "resume.pdf"]);
});

test("a failed upload shows the server's error and can be retried", async ({ page }) => {
  const captured = await mockBackend(page, { failTimes: { "resume.pdf": 1 } });
  await page.goto("/");
  await addFiles(page, [FILES[1]]);
  await expect(chip(page, "resume.pdf")).toContainText("Couldn't read 'resume.pdf': file is corrupt");
  await box(page).fill("summarise");
  await expect(send(page)).toBeDisabled();
  await page.getByRole("button", { name: "Retry resume.pdf" }).click();
  await expect(chip(page, "resume.pdf")).toContainText("12 B");
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(names(captured.chatBodies[0])).toEqual(["resume.pdf"]);
});

test("a failed upload can be removed; removing during upload cancels it", async ({ page }) => {
  const captured = await mockBackend(page, { failTimes: { "resume.pdf": 1 }, delayMs: { "notes.txt": 3000 } });
  await page.goto("/");
  await addFiles(page, [FILES[1], FILES[4]]);
  await expect(chip(page, "resume.pdf")).toContainText("file is corrupt");
  await page.getByRole("button", { name: "Remove resume.pdf" }).click();
  await page.getByRole("button", { name: "Remove notes.txt" }).click(); // still uploading
  await expect(tray(page)).toHaveCount(0);
  await box(page).fill("hello");
  await expect(send(page)).toBeEnabled();
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].attachments).toEqual([]);
});

test("PDF, DOCX, XLSX, CSV, TXT and images all attach", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await addFiles(page, FILES);
  for (const f of FILES) await expect(chip(page, f.name)).toContainText("12 B");
  await box(page).fill("compare these");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(names(captured.chatBodies[0])).toEqual(FILES.map((f) => f.name));
});

test("the name the server saved the file under is used", async ({ page }) => {
  const captured = await mockBackend(page, { savedAs: (n) => n.replace(".docx", " (2).docx") });
  await page.goto("/");
  await addFiles(page, [{ name: "report.docx", mime: DOCX.mime }]);
  await expect(chip(page, "report (2).docx")).toBeVisible();
  await box(page).fill("summarise");
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].attachments).toEqual([{ file_id: idFor("report (2).docx"), filename: "report (2).docx" }]);
});

test("a file with no readable text gets a warning on its chip", async ({ page }) => {
  await mockBackend(page, { unreadable: ["photo.png"] });
  await page.goto("/");
  await addFiles(page, [FILES[5]]);
  await expect(chip(page, "photo.png")).toContainText("No text found");
});

async function dropFiles(page: Page, selector: string, files: { name: string; mime: string }[]) {
  await page.evaluate(({ selector, files }) => {
    const dt = new DataTransfer();
    for (const f of files) dt.items.add(new File(["test content"], f.name, { type: f.mime }));
    const target = document.querySelector(selector)!;
    for (const type of ["dragenter", "dragover", "drop"])
      target.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: dt }));
  }, { selector, files });
}

async function pasteFiles(page: Page, selector: string, files: { name: string; mime: string }[]) {
  await page.evaluate(({ selector, files }) => {
    const dt = new DataTransfer();
    for (const f of files) dt.items.add(new File(["test content"], f.name, { type: f.mime }));
    document.querySelector(selector)!.dispatchEvent(new ClipboardEvent("paste", { bubbles: true, cancelable: true, clipboardData: dt }));
  }, { selector, files });
}

test("drag-and-drop and paste attach files on Home", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await dropFiles(page, ".lp-composer", [FILES[3]]);
  await expect(chip(page, "sales.csv")).toContainText("12 B");
  await pasteFiles(page, ".lp-composer-textarea", [FILES[5]]);
  await expect(chip(page, "photo.png")).toContainText("12 B");
  await expect(box(page)).toHaveValue("");
  await box(page).fill("what's in these?");
  await send(page).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(names(captured.chatBodies[0])).toEqual(["sales.csv", "photo.png"]);
});

test("chat screen: +, drop and paste attach to the next message in the same thread", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await box(page).fill("hello");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here is the analysis.")).toBeVisible();

  await addFiles(page, [FILES[3]]);
  await dropFiles(page, ".composer-input", [FILES[4]]);
  await pasteFiles(page, "#chat-message-input", [FILES[5]]);
  const composerTray = page.locator(".composer").getByRole("list", { name: "Attached files" });
  for (const n of ["sales.csv", "notes.txt", "photo.png"]) await expect(composerTray.getByRole("listitem").filter({ hasText: n })).toContainText("12 B");
  await expect(page.locator("#chat-message-input")).toHaveValue("");
  await page.locator("#chat-message-input").fill("totals?");
  await send(page).click();
  await expect.poll(() => captured.chatBodies.length).toBe(2);
  expect(names(captured.chatBodies[1])).toEqual(["sales.csv", "notes.txt", "photo.png"]);
  expect(captured.chatBodies[1].thread_id).toBe(captured.chatBodies[0].thread_id);
});

test("uploading in the Space dialog adds to Space only, not to the message", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Space" }).first().click();
  const chooser = page.waitForEvent("filechooser");
  await page.getByTitle("Upload files").click();
  await (await chooser).setFiles(asPayload([FILES[4]]));
  await expect.poll(() => captured.uploads).toEqual(["notes.txt"]);
  await page.keyboard.press("Escape");
  await expect(page.locator(".lp-composer").getByRole("list", { name: "Attached files" })).toHaveCount(0);
});

test("a send rejected by the server shows its message", async ({ page }) => {
  await mockBackend(page, { chatError: "'gone.docx' is no longer in Space. Remove it and attach it again." });
  await page.goto("/");
  await addFiles(page, [DOCX]);
  await expect(chip(page, DOCX.name)).toContainText("12 B");
  await box(page).fill("analyse");
  await send(page).click();
  await expect(page.getByText("'gone.docx' is no longer in Space.")).toBeVisible();
});

test("reopened chats show files as chips, including old [File: …] messages", async ({ page }) => {
  await mockBackend(page);
  await page.route("**/api/threads", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([{ thread_id: "t-old", title: "Claim review" }]) }));
  await page.route("**/api/threads/t-old/messages", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([
      { role: "user", content: "analyse the file", attachments: [{ file_id: "x", filename: "claim.docx" }] },
      { role: "assistant", content: "It is a claim." },
      { role: "user", content: "Analyse the file [File: legacy report.pdf]" },
    ]) }));
  await page.goto("/");
  await page.getByRole("button", { name: "Claim review" }).first().click();
  const bubbles = page.locator(".chat-message.user");
  await expect(bubbles.nth(0).getByText("claim.docx")).toBeVisible();
  await expect(bubbles.nth(1).getByRole("list", { name: "Attached files" }).getByText("legacy report.pdf")).toBeVisible();
  await expect(bubbles.nth(1)).toHaveText(/^\s*legacy report\.pdf\s*Analyse the file\s*$/);
});

test("360 px wide: chips wrap inside the screen", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 });
  await mockBackend(page);
  await page.goto("/");
  await addFiles(page, [DOCX, { name: "quarterly-budget-forecast-2027-final-version.xlsx", mime: FILES[2].mime }, FILES[5]]);
  await expect(tray(page).getByRole("listitem")).toHaveCount(3);
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  for (const item of await tray(page).getByRole("listitem").all()) {
    const b = await item.boundingBox();
    expect(b!.x).toBeGreaterThanOrEqual(0);
    expect(b!.x + b!.width).toBeLessThanOrEqual(360);
  }
});
