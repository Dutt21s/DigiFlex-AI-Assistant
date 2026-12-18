import { expect, test, type Page } from "@playwright/test";

// DFX-108: below 720 px Home hides its sidebar; a menu button opens the same
// navigation drawer the chat screen has, so Space, Search, Skill Library,
// Tools and recent chats can be reached on a phone.

const file = {
  filename: "budget.xlsx", file_id: "id-budget", type: "xlsx", size: 2048, uploaded_at: "2026-12-10T10:00:00Z",
  rag_chunks: 4, status: "ready", source_thread_id: null,
};
const threads = [
  { thread_id: "t1", title: "Budget review" },
  { thread_id: "t2", title: "Trip to Shimla" },
];

async function mockBackend(page: Page) {
  const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/threads") return route.fulfill(json(threads));
    const m = /^\/api\/threads\/([^/]+)\/messages$/.exec(path);
    if (m) return route.fulfill(json([{ role: "user", content: `question in ${m[1]}` }, { role: "assistant", content: `answer in ${m[1]}` }]));
    if (path.endsWith("/approval")) return route.fulfill(json(null));
    if (path.endsWith("/activity")) return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [] }));
    if (path === "/api/documents") return route.fulfill(json([file]));
    if (path.startsWith("/api/tools") || path === "/api/skills") return route.fulfill(json([]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: false }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: [] }));
    return route.fulfill(json({}));
  });
}

const drawer = (page: Page) => page.getByRole("dialog", { name: "Navigation" });

async function openMenu(page: Page) {
  await page.getByRole("button", { name: "Open menu" }).click();
  await expect(drawer(page)).toBeVisible();
}

test.describe("at 360 px", () => {
  test.beforeEach(async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 });
    await mockBackend(page);
    await page.goto("/");
  });

  test("Home has a menu button; the drawer lists navigation and recent chats", async ({ page }) => {
    const button = page.getByRole("button", { name: "Open menu" });
    await expect(button).toBeVisible();
    const box = await button.boundingBox();
    expect(box!.width).toBeGreaterThanOrEqual(44); // touch target
    expect(box!.height).toBeGreaterThanOrEqual(44);
    await openMenu(page);
    const nav = drawer(page);
    for (const name of ["New chat", "Search chats", "Space", "Skill Library", "Tools & permissions", "Budget review", "Trip to Shimla"]) {
      await expect(nav.getByRole("button", { name, exact: true })).toBeVisible();
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    await nav.getByRole("button", { name: "Close menu" }).click();
    await expect(drawer(page)).toBeHidden();
    await openMenu(page);
    await page.keyboard.press("Escape");
    await expect(drawer(page)).toBeHidden();
  });

  test("Space opens from the drawer", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "Space", exact: true }).click();
    await expect(drawer(page)).toBeHidden();
    await expect(page.getByRole("list", { name: "Files in Space" })).toContainText("budget.xlsx");
  });

  test("Search chats opens from the drawer", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "Search chats" }).click();
    await expect(drawer(page)).toBeHidden();
    await expect(page.getByRole("dialog", { name: "Search chats" })).toBeVisible();
  });

  test("Tools & permissions opens from the drawer", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "Tools & permissions" }).click();
    await expect(drawer(page)).toBeHidden();
    await expect(page.getByText("Choose which tools the assistant may run on its own.")).toBeVisible();
  });

  test("Skill Library opens from the drawer", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "Skill Library" }).click();
    await expect(page.getByRole("heading", { name: "Skill Library", level: 1 })).toBeVisible();
  });

  test("a recent chat opens from the drawer, and the drawer stays closed", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "Trip to Shimla", exact: true }).click();
    await expect(page.locator(".chat-message.user").first()).toContainText("question in t2");
    await expect(page.getByRole("dialog", { name: /navigation/i })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Open menu" })).toBeVisible(); // the chat screen's own menu
  });

  test("New chat in the drawer closes it and stays on Home", async ({ page }) => {
    await openMenu(page);
    await drawer(page).getByRole("button", { name: "New chat", exact: true }).click();
    await expect(drawer(page)).toBeHidden();
    await expect(page.locator(".lp-main")).toBeVisible();
  });
});

test("on a desktop Home keeps its sidebar and shows no menu button", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  await mockBackend(page);
  await page.goto("/");
  await expect(page.locator(".lp-sidebar")).toBeVisible();
  await expect(page.getByRole("button", { name: "Open menu" })).toBeHidden();
});
