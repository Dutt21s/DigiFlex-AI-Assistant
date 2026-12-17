import { expect, test, type Page } from "@playwright/test";

// DFX-98: a file attached on the Home screen must show in the composer and be
// sent with the first message.
// DFX-99: attachments are sent as structured data ({file_id, filename}), not as
// [File: …] text, and show as chips on the sent message.

const FILES = [
  { name: "Detailed Intimation (2).docx", mime: "application/vnd.openxmlformats-officedocument.wordprocessingml.document" },
  { name: "resume.pdf", mime: "application/pdf" },
  { name: "budget.xlsx", mime: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" },
  { name: "sales.csv", mime: "text/csv" },
  { name: "notes.txt", mime: "text/plain" },
  { name: "photo.png", mime: "image/png" },
];

interface Sent { thread_id: string; message: string; attachments: { file_id: string; filename: string }[] }
interface Captured { chatBodies: Sent[]; uploads: number }

const idFor = (name: string) => `id-${name}`;
const names = (body: Sent) => body.attachments.map((a) => a.filename);

async function mockBackend(page: Page, opts: { uploadDelayMs?: number; savedAs?: (n: string) => string; chatError?: string } = {}) {
  const captured: Captured = { chatBodies: [], uploads: 0 };
  const documents: { filename: string; file_id: string }[] = [{ filename: "old resume.pdf", file_id: idFor("old resume.pdf") }];
  const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/documents" && req.method() === "POST") {
      captured.uploads += 1;
      const raw = req.postDataBuffer()?.toString("latin1") ?? "";
      const local = /filename="([^"]+)"/.exec(raw)?.[1] ?? "file";
      const filename = opts.savedAs ? opts.savedAs(local) : local;
      if (opts.uploadDelayMs) await new Promise((r) => setTimeout(r, opts.uploadDelayMs));
      documents.push({ filename, file_id: idFor(filename) });
      return route.fulfill(json({ filename, file_id: idFor(filename), rag_chunks: 3 }));
    }
    if (path === "/api/chat/stream") {
      captured.chatBodies.push(req.postDataJSON());
      if (opts.chatError) return route.fulfill({ status: 400, contentType: "application/json", body: JSON.stringify({ detail: opts.chatError }) });
      const events = [
        { type: "token", text: "Here is the analysis." },
        { type: "done", full_text: "Here is the analysis." },
      ];
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
      });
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

async function attachFromDevice(page: Page, files: { name: string; mime: string }[]) {
  await page.getByRole("button", { name: "Attach" }).click();
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Choose files…" }).click();
  await (await chooser).setFiles(files.map((f) => ({ name: f.name, mimeType: f.mime, buffer: Buffer.from("test content") })));
}

test("Home → attach a .docx → send: chip shows and the first message carries the file", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "What are we exploring?" })).toBeVisible();

  await attachFromDevice(page, [FILES[0]]);
  const chips = page.getByRole("list", { name: "Attached files" });
  await expect(chips.getByText("Detailed Intimation (2).docx")).toBeVisible();
  // The prompt box stays free for the user's own text.
  await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue("");

  await page.getByRole("textbox", { name: "Message" }).fill("analyse the file");
  await page.getByRole("button", { name: "Send message" }).click();

  // The chat opens with the user's message and the reply.
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies).toHaveLength(1);
  expect(captured.chatBodies[0].message).toBe("analyse the file");
  expect(captured.chatBodies[0].attachments).toEqual([
    { file_id: idFor("Detailed Intimation (2).docx"), filename: "Detailed Intimation (2).docx" },
  ]);
  // The sent message shows the file as a chip, not as [File: …] text.
  const bubble = page.locator(".chat-message.user");
  await expect(bubble.getByRole("list", { name: "Attached files" }).getByText("Detailed Intimation (2).docx")).toBeVisible();
  await expect(bubble).not.toContainText("[File:");
  expect(captured.chatBodies[0].thread_id).toMatch(/^[0-9a-f-]{36}$/);
  // The composer's attachments are cleared once sent.
  await expect(page.locator(".composer").getByRole("list", { name: "Attached files" })).toHaveCount(0);
});

test("Home attachments work for PDF, DOCX, XLSX, CSV, TXT and images", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await attachFromDevice(page, FILES);
  const chips = page.getByRole("list", { name: "Attached files" });
  for (const f of FILES) await expect(chips.getByText(f.name, { exact: true })).toBeVisible();

  await page.getByRole("textbox", { name: "Message" }).fill("compare these");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].message).toBe("compare these");
  expect(names(captured.chatBodies[0])).toEqual(FILES.map((f) => f.name));
});

test("uses the name the server saved the file under", async ({ page }) => {
  const captured = await mockBackend(page, { savedAs: (n) => n.replace(".docx", " (2).docx") });
  await page.goto("/");
  await attachFromDevice(page, [{ name: "report.docx", mime: FILES[0].mime }]);
  await expect(page.getByText("report (2).docx")).toBeVisible();
  await page.getByRole("textbox", { name: "Message" }).fill("summarise");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].attachments).toEqual([{ file_id: idFor("report (2).docx"), filename: "report (2).docx" }]);
});

test("send waits for the upload to finish", async ({ page }) => {
  const captured = await mockBackend(page, { uploadDelayMs: 1500 });
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("analyse the file");
  await attachFromDevice(page, [FILES[0]]);
  await expect(page.getByText("Uploading…")).toBeVisible();
  await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();
  await expect(page.getByText("Detailed Intimation (2).docx")).toBeVisible();
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(names(captured.chatBodies[0])).toEqual(["Detailed Intimation (2).docx"]);
});

test("a removed attachment is not sent; a Space file can be attached", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await attachFromDevice(page, [FILES[0]]);
  await page.getByRole("button", { name: "Remove Detailed Intimation (2).docx" }).click();
  await page.getByRole("button", { name: "Attach" }).click();
  await page.getByRole("button", { name: "🗂️ Space" }).click();
  await page.getByRole("button", { name: "📄 old resume.pdf" }).click();
  await expect(page.getByRole("list", { name: "Attached files" }).getByText("old resume.pdf")).toBeVisible();
  await page.getByRole("textbox", { name: "Message" }).fill("what is this?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  expect(captured.chatBodies[0].message).toBe("what is this?");
  expect(captured.chatBodies[0].attachments).toEqual([{ file_id: idFor("old resume.pdf"), filename: "old resume.pdf" }]);
});

test("chat screen: an attachment shows as a chip and is sent", async ({ page }) => {
  const captured = await mockBackend(page);
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("hello");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here is the analysis.")).toBeVisible();

  await attachFromDevice(page, [FILES[3]]);
  await expect(page.locator(".composer").getByRole("list", { name: "Attached files" }).getByText("sales.csv")).toBeVisible();
  await expect(page.locator("#chat-message-input")).toHaveValue("");
  await page.locator("#chat-message-input").fill("totals?");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect.poll(() => captured.chatBodies.length).toBe(2);
  expect(captured.chatBodies[1].message).toBe("totals?");
  expect(names(captured.chatBodies[1])).toEqual(["sales.csv"]);
  expect(captured.chatBodies[1].thread_id).toBe(captured.chatBodies[0].thread_id);
});

test("a file that is no longer in Space shows the server's message", async ({ page }) => {
  await mockBackend(page, { chatError: "'gone.docx' is no longer in Space. Remove it and attach it again." });
  await page.goto("/");
  await attachFromDevice(page, [FILES[0]]);
  await page.getByRole("textbox", { name: "Message" }).fill("analyse");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("'gone.docx' is no longer in Space.")).toBeVisible();
});

test("reopened chats show attachments from history", async ({ page }) => {
  await mockBackend(page);
  await page.route("**/api/threads", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([{ thread_id: "t-old", title: "Claim review" }]) }));
  await page.route("**/api/threads/t-old/messages", (route) =>
    route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify([
      { role: "user", content: "analyse the file", attachments: [{ file_id: "x", filename: "claim.docx" }] },
      { role: "assistant", content: "It is a claim." },
    ]) }));
  await page.goto("/");
  await page.getByRole("button", { name: "Claim review" }).first().click();
  await expect(page.locator(".chat-message.user").getByText("claim.docx")).toBeVisible();
});
