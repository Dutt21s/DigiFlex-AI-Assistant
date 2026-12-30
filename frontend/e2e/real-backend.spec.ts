import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

// DFX-104: the attach-and-ask flow against the real backend (tests/e2e_server.py):
// real uploads, Markdown conversion, Space, attachments, retrieval and the
// LangGraph graph; only the chat model is faked. The fake model quotes and
// cites each attached file that reached it, so an answer shows which files
// were used.

const fixture = (name: string) => new URL(`./fixtures/${name}`, import.meta.url).pathname;
const answer = (page: Page) => page.locator(".chat-message.assistant").last();
const box = (page: Page) => page.getByRole("textbox", { name: "Message" });

async function addFiles(page: Page, names: string[]) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Add files" }).click();
  await (await chooser).setFiles(names.map(fixture));
  // Each file is uploaded and converted (OCR for images) before it is ready.
  for (const name of names) await expect(page.getByRole("button", { name: new RegExp(`^Open ${name.replace(".", "\\.")}`) })).toBeVisible({ timeout: 30_000 });
}

async function ask(page: Page, text: string) {
  await box(page).fill(text);
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(answer(page)).toContainText("From the attached files", { timeout: 30_000 });
}

async function uploadToSpace(page: Page, name: string, mimeType: string) {
  const r = await page.request.post("/api/documents", {
    multipart: { file: { name, mimeType, buffer: readFileSync(fixture(name)) } },
  });
  expect(r.ok()).toBe(true);
  return r.json();
}

test("1. Home → + → DOCX → chip ready → ask → the answer cites the DOCX", async ({ page }) => {
  await page.goto("/");
  await addFiles(page, ["claim.docx"]);
  await ask(page, "analyse the file");
  await expect(answer(page)).toContainText("claim.docx begins");
  await expect(answer(page)).toContainText("Claim DX-4471");
});

test("2. chat → attach two files → compare → both are cited", async ({ page }) => {
  await page.goto("/");
  await addFiles(page, ["claim.docx"]);
  await ask(page, "first question");
  await addFiles(page, ["sample.pdf", "budget.xlsx"]);
  await ask(page, "compare these two files");
  await expect(answer(page)).toContainText("sample.pdf begins");
  await expect(answer(page)).toContainText("PDF preview works");
  await expect(answer(page)).toContainText("budget.xlsx begins");
  await expect(answer(page)).toContainText("Rent");
});

test("3. a decoy in Space doesn't win over the attached file", async ({ page }) => {
  await page.goto("/");
  await uploadToSpace(page, "resume.txt", "text/plain"); // matches "claim", "insurance", "files" strongly
  await addFiles(page, ["claim.docx"]);
  await ask(page, "what does this insurance claim file say?");
  await expect(answer(page)).toContainText("claim.docx begins");
  await expect(answer(page)).not.toContainText("resume.txt");
  await expect(answer(page)).not.toContainText("Jane Doe");
});

test("4. an oversize upload shows the error on its chip and Send stays blocked", async ({ page }) => {
  await page.goto("/");
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Add files" }).click();
  await (await chooser).setFiles([{ name: "big.pdf", mimeType: "application/pdf", buffer: Buffer.alloc(2 * 1024 * 1024, 65) }]);
  const chip = page.getByRole("list", { name: "Attached files" }).getByRole("listitem").filter({ hasText: "big.pdf" });
  await expect(chip).toContainText("larger than the 1 MB upload limit", { timeout: 15_000 });
  await expect(page.getByRole("button", { name: "Retry big.pdf" })).toHaveCount(0); // retrying can't help
  await box(page).fill("summarise it");
  await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();
  await page.getByRole("button", { name: "Remove big.pdf" }).click();
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();
});

test("5. Space → New chat from a file → the answer uses it", async ({ page }) => {
  await page.goto("/");
  await uploadToSpace(page, "claim.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document");
  await page.reload();
  await page.getByRole("button", { name: "Space" }).first().click();
  await page.getByRole("button", { name: "Start new chat with claim.docx" }).click();
  await ask(page, "what is the claim number?");
  await expect(answer(page)).toContainText("Claim DX-4471");
});

test("every fixture type is read: PDF, DOCX, XLSX, CSV and an image (OCR)", async ({ page }) => {
  await page.goto("/");
  await addFiles(page, ["sample.pdf", "claim.docx", "budget.xlsx", "sales.csv", "scan.png"]);
  await ask(page, "summarise all of these");
  const a = answer(page);
  await expect(a).toContainText("PDF preview works");
  await expect(a).toContainText("Claim DX-4471");
  await expect(a).toContainText("Rent");
  await expect(a).toContainText("North");
  await expect(a).toContainText("Registration"); // read from the image by OCR
  await expect(a).toContainText("7731"); // (OCR may read the 0 in "MH02" as an O)
});

test("DFX-109: Search chats finds a chat by what was said in it and opens it", async ({ page }) => {
  await page.goto("/");
  await box(page).fill("Tell me what flamingos eat in the wild");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(answer(page)).toContainText("No attached files reached the model", { timeout: 30_000 });

  await page.goto("/"); // back to Home, a fresh page
  await page.keyboard.press("ControlOrMeta+k");
  const dialog = page.getByRole("dialog", { name: "Search chats" });
  await expect(dialog).toBeVisible();

  const input = dialog.getByRole("textbox", { name: "Search titles and messages" });
  await input.fill("zzqx-nothing-matches");
  await input.press("Enter");
  await expect(dialog.getByRole("status")).toHaveText("No matching chats. Try another word or phrase.");

  await input.fill("FLAMINGO"); // any case; a word prefix is enough
  await input.press("Enter");
  await expect(dialog.getByRole("status")).toHaveText("1 conversation on this page");
  const result = dialog.locator(".chat-search-result");
  await expect(result).toContainText("flamingos eat in the wild");
  await expect(result).toContainText(/Matched (title|message)/);

  await result.click();
  await expect(dialog).toBeHidden();
  await expect(page.locator(".chat-message.user").first()).toContainText("Tell me what flamingos eat in the wild");
});

test("DFX-105: #data-analysis with an attached CSV answers from that CSV", async ({ page }) => {
  await page.goto("/");
  await uploadToSpace(page, "resume.txt", "text/plain"); // a decoy in Space the skill must not use
  await addFiles(page, ["sales.csv"]);
  await ask(page, "#data-analysis what are the totals by region?");
  await expect(answer(page)).toContainText("sales.csv begins");
  await expect(answer(page)).toContainText("North");
  await expect(answer(page)).not.toContainText("resume.txt");
  // The answer came from the skill, not plain chat.
  const log = await (await page.request.get("/api/skills/routing-log?limit=1")).json();
  expect(log[0].chosen_skill_id).toBe("data-analysis");
  expect(log[0].trigger).toBe("explicit");
});

test("DFX-75: Tools & permissions still loads from the registry, and a policy change sticks", async ({ page }) => {
  // The real /api/tools: the old fields plus the registry's new ones.
  const tools = await (await page.request.get("/api/tools")).json();
  expect(tools.map((t: { name: string }) => t.name)).toEqual(["web_search", "retrieve_documents", "analyze_data", "generate_file", "current_time", "web_fetch", "ask_user_question", "todo_write", "todo_update", "todo_read"]);
  expect(tools[0]).toMatchObject({ label: "Web search", risk: "read", activation: "always", available: true });

  await page.goto("/");
  await page.getByRole("button", { name: "Tools & permissions" }).first().click();
  // Modal has no role="dialog" yet (logged separately), so find it by its title.
  const dialog = page.locator(".modal-overlay").filter({ hasText: "Choose which tools the assistant may run" });
  await expect(dialog.locator(".tools-row")).toHaveCount(10);
  for (const label of ["Web search", "Search your files", "Analyze data", "Create files", "Current time", "Read web pages",
                       "Ask you a question", "Plan with a checklist", "Tick off checklist items", "Read the checklist"]) {
    await expect(dialog.locator(".tools-row").filter({ hasText: label })).toBeVisible();
  }
  const files = dialog.getByRole("radiogroup", { name: "Policy for Create files" });
  await expect(files.getByRole("radio", { name: "Ask first" })).toHaveAttribute("aria-checked", "true");
  // DFX-79: current_time is a read tool, so it runs without asking; echo (dev-only) is not listed.
  await expect(dialog.getByRole("radiogroup", { name: "Policy for Current time" })
    .getByRole("radio", { name: "Always allow" })).toHaveAttribute("aria-checked", "true");
  await expect(dialog.locator(".tools-row").filter({ hasText: "Echo" })).toHaveCount(0);
  // DFX-76: web_fetch is read-only, so it starts as Always allow.
  await expect(dialog.getByRole("radiogroup", { name: "Policy for Read web pages" })
    .getByRole("radio", { name: "Always allow" })).toHaveAttribute("aria-checked", "true");
  await dialog.screenshot({ path: "test-results/dfx-76-tools-page.png" });
  await files.getByRole("radio", { name: "Always allow" }).click();
  await expect(files.getByRole("radio", { name: "Always allow" })).toHaveAttribute("aria-checked", "true");
  const saved = await (await page.request.get("/api/tools")).json();
  expect(saved.find((t: { name: string }) => t.name === "generate_file").policy).toBe("auto");
  await dialog.getByRole("button", { name: /Reset to default/ }).click();
  await expect(files.getByRole("radio", { name: "Ask first" })).toHaveAttribute("aria-checked", "true");
});

test("DFX-135: a skill's steps are still on its answer after switching chats", async ({ page }) => {
  await page.goto("/");
  // The fake model calls a tool the skill doesn't have once (tests/e2e_server.py):
  // a "blocked" step, run through the real graph and saved in the real checkpoint.
  await box(page).fill("#content-writing a short note on Kolkata concerts [e2e:blocked-tool]");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(answer(page)).toContainText("No attached files reached the model", { timeout: 30_000 });
  const steps = () => answer(page).locator("details.skill-steps-done");
  await expect(steps().locator("summary")).toHaveText("Used 1 tool · 1 not allowed");

  await page.getByRole("button", { name: /New chat/ }).first().click();
  await expect(page.locator(".chat-message.assistant")).toHaveCount(0);
  await page.getByRole("button", { name: /Kolkata|note/i }).first().click();

  await expect(answer(page)).toContainText("No attached files reached the model");
  await expect(steps().locator("summary")).toHaveText("Used 1 tool · 1 not allowed");
  await steps().locator("summary").click();
  await expect(steps().getByRole("listitem")).toHaveText([/e2e_unlisted_tool/]);
  await expect(steps().getByRole("listitem").first()).toContainText("query: Kolkata concerts");
});
