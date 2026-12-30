import { expect, test, type Page } from "@playwright/test";

// DFX-135: a skill's tool steps are saved on its answer, so a reopened chat
// still shows the collapsed "Used N tools" section with the same statuses.
// Answers saved before that have no steps and simply show none.

const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
const STEPS = [
  { tool_call_id: "c1", index: 1, tool: "web_search", summary: "query: Kolkata concerts", status: "done" },
  { tool_call_id: "c2", index: 2, tool: "web_search", summary: "query: January gigs", status: "done" },
  { tool_call_id: "c3", index: 3, tool: "generate_file", summary: "file_type: pdf", status: "blocked" },
];

async function mockBackend(page: Page) {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") {
      return route.fulfill(json([{ thread_id: "t1", title: "Concerts" }, { thread_id: "t2", title: "Old research" }]));
    }
    if (path === "/api/threads/t1/messages") {
      return route.fulfill(json([
        { role: "user", content: "check upcoming concerts in Kolkata" },
        { role: "assistant", content: "Two concerts in January.", steps: STEPS },
      ]));
    }
    if (path === "/api/threads/t2/messages") {
      return route.fulfill(json([
        { role: "user", content: "research EV charging" },
        { role: "assistant", content: "An answer saved before steps were kept." },
      ]));
    }
    if (path === "/api/documents") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: ["Web Research"], tools: [], input_files: [], output_files: [] }));
    return route.fulfill(json({}));
  });
}

async function expectSteps(page: Page) {
  const answer = page.locator(".chat-message.assistant").filter({ hasText: "Two concerts in January." });
  const summary = answer.locator("details.skill-steps-done");
  await expect(summary.locator("summary")).toHaveText("Used 3 tools · 1 not allowed");
  await expect(summary.getByRole("listitem").first()).toBeHidden(); // collapsed
  await summary.locator("summary").click();
  const items = summary.getByRole("listitem");
  await expect(items).toHaveText([/web_search/, /web_search/, /generate_file/]);
  await expect(items.nth(0)).toContainText("query: Kolkata concerts");
  await expect(items.nth(2)).toContainText("Not allowed for this skill");
}

test("a reopened chat still shows the skill's steps, also after switching chats", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await mockBackend(page);
  await page.goto("/");

  await page.getByRole("button", { name: "Concerts" }).first().click();
  await expectSteps(page);

  // An answer saved before DFX-135 opens fine, with no steps section.
  await page.getByRole("button", { name: "Old research" }).first().click();
  await expect(page.getByText("An answer saved before steps were kept.")).toBeVisible();
  await expect(page.locator(".skill-steps")).toHaveCount(0);

  await page.getByRole("button", { name: "Concerts" }).first().click();
  await expectSteps(page);
});
