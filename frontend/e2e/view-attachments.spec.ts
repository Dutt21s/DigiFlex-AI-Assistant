import { expect, test, type Page } from "@playwright/test";

// DFX-107: click an attached file to view it (composer chips, message chips,
// Activity panel), never as a download.

const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEklEQVR4nGP4z8DAwMDAwMAAAA0EAQAbqGo5AAAAAElFTkSuQmCC",
  "base64",
);
const idFor = (name: string) => `id-${name.replace(/[^a-z0-9]/gi, "_")}`;

interface MockOptions { streamDelayMs?: number; history?: unknown[]; activityFiles?: string[]; inSpace?: string[] }

async function mockBackend(page: Page, opts: MockOptions = {}) {
  const documents = (opts.inSpace ?? []).map((filename) => ({ filename, file_id: idFor(filename) }));
  const fileRequests: string[] = [];
  const json = (body: unknown, status = 200) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    if (path.startsWith("/api/files/")) {
      fileRequests.push(path + url.search);
      if (path.endsWith("/text")) return route.fulfill({ status: 200, contentType: "text/plain", body: "## Page 1\n\nScanned registration MH02 4471" });
      if (path.endsWith("/preview")) return route.fulfill({ status: 200, contentType: "text/html", body: "<h1>Sheet: Jan</h1><table><tr><td>Rent</td></tr></table>" });
      if (path.includes("png")) return route.fulfill({ status: 200, contentType: "image/png", body: PNG });
      if (path.includes("txt")) return route.fulfill({ status: 200, contentType: "text/plain", body: "Meeting notes: launch in March" });
      return route.fulfill({ status: 200, contentType: "application/pdf", body: "%PDF-1.4" });
    }
    if (path === "/api/documents" && req.method() === "POST") {
      const raw = req.postDataBuffer()?.toString("latin1") ?? "";
      const filename = /filename="([^"]+)"/.exec(raw)?.[1] ?? "file";
      documents.push({ filename, file_id: idFor(filename) });
      return route.fulfill(json({ filename, file_id: idFor(filename), rag_chunks: 2, readable: true }));
    }
    if (path === "/api/chat/stream") {
      if (opts.streamDelayMs) await new Promise((r) => setTimeout(r, opts.streamDelayMs));
      const events = [{ type: "token", text: "Here is the analysis." }, { type: "done", full_text: "Here is the analysis." }];
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") });
    }
    if (path === "/api/documents") return route.fulfill(json(documents));
    if (path === "/api/threads") return route.fulfill(json(opts.history ? [{ thread_id: "t-old", title: "Claim review" }] : []));
    if (path === "/api/threads/t-old/messages") return route.fulfill(json(opts.history ?? []));
    if (path.endsWith("/activity"))
      return route.fulfill(json({ skills: [], tools: [], input_files: opts.activityFiles ?? [], output_files: [] }));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json({}));
  });
  return { fileRequests };
}

async function addFiles(page: Page, files: { name: string; mime: string; body?: Buffer }[]) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Add files" }).click();
  await (await chooser).setFiles(files.map((f) => ({ name: f.name, mimeType: f.mime, buffer: f.body ?? Buffer.from("test content") })));
}

const viewer = (page: Page) => page.getByRole("dialog", { name: /^Viewing / });

test("Home: a ready chip opens the PDF inline in the viewer, not as a download", async ({ page }) => {
  const { fileRequests } = await mockBackend(page);
  await page.goto("/");
  await addFiles(page, [{ name: "Registration.pdf", mime: "application/pdf" }]);
  // Headless Chromium has no PDF viewer and saves any PDF, so this checks the
  // viewer asks for the inline URL; the API test checks it is served inline.
  await page.getByRole("button", { name: "Open Registration.pdf" }).click();
  await expect(viewer(page)).toBeVisible();
  await expect(viewer(page).getByText("Registration.pdf", { exact: true })).toBeVisible();
  await expect(viewer(page).locator("iframe")).toHaveAttribute("src", `/api/files/${idFor("Registration.pdf")}?inline=1`);
  await expect.poll(() => fileRequests).toContain(`/api/files/${idFor("Registration.pdf")}?inline=1`);
  await expect(page).toHaveURL(/127\.0\.0\.1:5174\/$/); // stayed in the app
  // The message being written is kept.
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Open Registration.pdf" })).toBeVisible();
});

test("keyboard: chip is a button, focus moves to Close, Esc closes", async ({ page }) => {
  await mockBackend(page);
  await page.goto("/");
  await addFiles(page, [{ name: "notes.txt", mime: "text/plain" }]);
  await page.getByRole("button", { name: "Open notes.txt" }).focus();
  await page.keyboard.press("Enter");
  await expect(viewer(page).getByRole("button", { name: "Close" })).toBeFocused();
  await expect(viewer(page).frameLocator("iframe").getByText("Meeting notes: launch in March")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
});

test("chat: a sent message's chip opens while the answer is still coming", async ({ page }) => {
  await mockBackend(page, { streamDelayMs: 4000 });
  await page.goto("/");
  await addFiles(page, [{ name: "photo.png", mime: "image/png", body: PNG }]);
  await page.getByRole("textbox", { name: "Message" }).fill("what is in this picture?");
  await page.getByRole("button", { name: "Send message" }).click();
  const bubble = page.locator(".chat-message.user");
  await bubble.getByRole("button", { name: "Open photo.png" }).click();
  await expect(viewer(page).getByRole("img", { name: "photo.png" })).toBeVisible();
  await expect.poll(() => viewer(page).getByRole("img", { name: "photo.png" }).evaluate((img: HTMLImageElement) => img.naturalWidth)).toBe(4);
  await expect(page.getByText("Here is the analysis.")).toHaveCount(0); // still streaming
  await expect(page.getByText("Here is the analysis.")).toBeVisible({ timeout: 8000 });
  await expect(viewer(page)).toBeVisible(); // the viewer stays open as the answer arrives
});

test("reloaded chat: chips open, old [File: …] messages too, and a removed file says so", async ({ page }) => {
  await mockBackend(page, {
    inSpace: ["budget.xlsx", "legacy report.pdf"],
    history: [
      { role: "user", content: "totals?", attachments: [{ file_id: idFor("budget.xlsx"), filename: "budget.xlsx" }] },
      { role: "assistant", content: "1,500" },
      { role: "user", content: "Analyse the file [File: legacy report.pdf]" },
      { role: "assistant", content: "Done" },
      { role: "user", content: "and this [File: gone.docx]" },
    ],
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Claim review" }).first().click();
  const bubbles = page.locator(".chat-message.user");

  await bubbles.nth(0).getByRole("button", { name: "Open budget.xlsx" }).click();
  await expect(viewer(page).locator("iframe")).toHaveAttribute("src", `/api/files/${idFor("budget.xlsx")}/preview`);
  await expect(viewer(page).frameLocator("iframe").getByText("Sheet: Jan")).toBeVisible();
  await page.keyboard.press("Escape");

  await bubbles.nth(1).getByRole("button", { name: "Open legacy report.pdf" }).click();
  await expect(viewer(page).locator("iframe")).toHaveAttribute("src", `/api/files/${idFor("legacy report.pdf")}?inline=1`);
  await page.keyboard.press("Escape");

  await bubbles.nth(2).getByRole("button", { name: "Open gone.docx" }).click();
  await expect(page.getByRole("alert")).toContainText('"gone.docx" is no longer in Space');
  await expect(viewer(page)).toHaveCount(0);
});

test("Activity panel: Your files open in the viewer", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await mockBackend(page, { inSpace: ["scan.tif"], activityFiles: ["scan.tif"] });
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("hello");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here is the analysis.")).toBeVisible();
  const panel = page.getByRole("complementary", { name: "Conversation activity" });
  await panel.getByRole("button", { name: "scan.tif" }).click();
  // TIFF can't be shown by browsers: its extracted text is shown instead.
  await expect(viewer(page).locator("iframe")).toHaveAttribute("src", `/api/files/${idFor("scan.tif")}/text`);
  await expect(viewer(page).frameLocator("iframe").getByText("Scanned registration MH02 4471")).toBeVisible();
});

test("uploading and failed chips are not clickable", async ({ page }) => {
  await mockBackend(page);
  await page.route("**/api/documents", async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    return route.fulfill({ status: 400, contentType: "application/json", body: JSON.stringify({ detail: "Couldn't read 'bad.pdf'" }) });
  });
  await page.goto("/");
  await addFiles(page, [{ name: "bad.pdf", mime: "application/pdf" }]);
  await expect(page.getByText("Couldn't read 'bad.pdf'")).toBeVisible();
  await expect(page.getByRole("button", { name: "Open bad.pdf" })).toHaveCount(0);
});
