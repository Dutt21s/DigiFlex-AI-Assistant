import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

// DFX-12: PDF and text previews still work with the sandboxing, in Chromium
// (full browser, which has a PDF viewer). Firefox: see playwright.config.ts.

const PDF = readFileSync(new URL("./fixtures/sample.pdf", import.meta.url));

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    const json = (body: unknown) => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
    if (path === "/api/generated/report.pdf")
      return route.fulfill({ status: 200, contentType: "application/pdf", body: PDF,
        headers: { "Content-Disposition": 'inline; filename="report.pdf"', "X-Content-Type-Options": "nosniff" } });
    if (path === "/api/generated/notes.txt")
      return route.fulfill({ status: 200, contentType: "text/plain; charset=utf-8", body: "Plain text preview works",
        headers: { "Content-Security-Policy": "sandbox; default-src 'none'", "X-Content-Type-Options": "nosniff" } });
    if (path === "/api/chat/stream")
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: 'data: {"type":"done","full_text":"Done."}\n\n' });
    if (path.endsWith("/activity"))
      return json({ skills: [], tools: [], input_files: [], output_files: [
        { filename: "report.pdf", url: "/api/generated/report.pdf" }, { filename: "notes.txt", url: "/api/generated/notes.txt" }] });
    if (path === "/api/threads" || path === "/api/documents") return json([]);
    return json({});
  });
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto("/");
  await page.getByRole("textbox", { name: "Message" }).fill("make files");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Done.")).toBeVisible();
});

test("PDF preview displays instead of downloading", async ({ page }) => {
  let downloads = 0;
  page.on("download", () => (downloads += 1));
  await page.getByRole("complementary", { name: "Conversation activity" }).getByRole("button", { name: "report.pdf" }).click();
  const frame = page.getByRole("dialog", { name: "Viewing report.pdf" }).locator("iframe");
  await expect(frame).toHaveAttribute("src", "/api/generated/report.pdf?inline=1");
  await page.waitForTimeout(1500);
  expect(downloads).toBe(0);
  // The frame holds the browser's PDF viewer, not an error page.
  const box = await frame.boundingBox();
  expect(box!.height).toBeGreaterThan(300);
});

test("text preview displays its content", async ({ page }) => {
  await page.getByRole("complementary", { name: "Conversation activity" }).getByRole("button", { name: "notes.txt" }).click();
  const viewer = page.getByRole("dialog", { name: "Viewing notes.txt" });
  await expect(viewer.frameLocator("iframe").getByText("Plain text preview works")).toBeVisible();
});
