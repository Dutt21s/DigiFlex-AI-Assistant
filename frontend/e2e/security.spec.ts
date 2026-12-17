import { readFileSync } from "node:fs";
import { expect, test, type Page, type Request } from "@playwright/test";

// DFX-12: generated HTML and knowledge-graph pages must not be able to act as
// the app. Hostile fixtures run in the real viewer; the generated-HTML policy
// comes from fixtures/generated-html-csp.txt, which the backend test pins to
// api.GENERATED_HTML_CSP.

const fixture = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8");
const CSP = fixture("generated-html-csp.txt").trim();
const SECRET = "SECRET-THREAD-TITLE";

interface Seen { apiFromFrames: string[]; documentPosts: number }

const VIS = readFileSync(new URL("../../lib/vis-9.1.2/vis-network.min.js", import.meta.url));

async function mockBackend(page: Page, opts: { kgHtml?: string } = {}) {
  const seen: Seen = { apiFromFrames: [], documentPosts: 0 };
  page.on("request", (req: Request) => {
    const url = new URL(req.url());
    if (url.pathname === "/api/documents" && req.method() === "POST") seen.documentPosts += 1;
    if (url.pathname.startsWith("/api/threads") && req.frame() !== page.mainFrame()) seen.apiFromFrames.push(url.pathname);
  });
  const json = (body: unknown) => ({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  const generated = (body: string) => ({
    status: 200, contentType: "text/html; charset=utf-8", body,
    headers: { "Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff" },
  });
  // A CDN script for the chart page, so the test needs no network.
  await page.route("https://cdn.jsdelivr.net/**", (r) =>
    r.fulfill({ status: 200, contentType: "application/javascript", body: "window.Chart = function () {};" }));
  await page.route("**/api/**", (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/vendor/vis-network-9.1.2.min.js")
      return route.fulfill({ status: 200, contentType: "application/javascript", body: VIS });
    if (path === "/api/generated/hostile.html") return route.fulfill(generated(fixture("hostile.html")));
    if (path === "/api/generated/chart.html") return route.fulfill(generated(fixture("chart.html")));
    if (path === "/api/chat/stream")
      return route.fulfill({ status: 200, contentType: "text/event-stream", body: 'data: {"type":"done","full_text":"Here you go."}\n\n' });
    if (path === "/api/threads") return route.fulfill(json([{ thread_id: "t1", title: SECRET }]));
    if (path.endsWith("/activity"))
      return route.fulfill(json({ skills: [], tools: [], input_files: [], output_files: [
        { filename: "hostile.html", url: "/api/generated/hostile.html" },
        { filename: "chart.html", url: "/api/generated/chart.html" },
      ] }));
    if (path === "/api/documents") return route.fulfill(json([{ filename: "a.txt", file_id: "a", uploaded_at: "2026-12-01T00:00:00Z", rag_chunks: 1, status: "ready" }]));
    if (path === "/api/kg-config") return route.fulfill(json({ configured: Boolean(opts.kgHtml) }));
    if (path === "/api/kg") return route.fulfill(json({ filenames: opts.kgHtml ? ["a.txt"] : [] }));
    if (path === "/api/kg/a.txt") return route.fulfill(json({ html: opts.kgHtml, node_count: 1, rel_count: 0 }));
    return route.fulfill(json({}));
  });
  return seen;
}

async function openGeneratedFile(page: Page, name: string) {
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.goto("/");
  await page.evaluate(() => localStorage.setItem("secret", "APP-SECRET"));
  await page.getByRole("textbox", { name: "Message" }).fill("make a report");
  await page.keyboard.press("Enter");
  await expect(page.getByText("Here you go.")).toBeVisible();
  await page.getByRole("complementary", { name: "Conversation activity" }).getByRole("button", { name }).click();
  return page.getByRole("dialog", { name: `Viewing ${name}` });
}

test("a hostile generated page can't read app data or act as the app", async ({ page }) => {
  const seen = await mockBackend(page);
  const viewer = await openGeneratedFile(page, "hostile.html");
  const frame = viewer.locator("iframe");
  await expect(frame).toHaveAttribute("sandbox", "allow-scripts");
  const out = viewer.frameLocator("iframe").locator("#out");
  await expect(out).toContainText("scripts=ran"); // its own scripts still run
  await expect(out).toContainText("fetch=blocked");
  await expect(out).toContainText("parent=blocked");
  await expect(out).toContainText("frameElement=null");
  await expect(out).toContainText("localStorage=blocked");
  await expect(out).toContainText("cookie=blocked");
  await page.waitForTimeout(500); // give a form post or navigation time to happen
  await expect(out).not.toContainText(SECRET);
  await expect(out).not.toContainText("APP-SECRET");
  expect(seen.apiFromFrames).toEqual([]); // the fetch never left the frame
  expect(seen.documentPosts).toBe(0); // the form post was blocked
  expect(new URL(page.url()).hostname).toBe("127.0.0.1"); // top navigation blocked
  await expect(page).not.toHaveTitle("pwned");
});

test("a chart page with a CDN library and inline data still renders", async ({ page }) => {
  await mockBackend(page);
  const viewer = await openGeneratedFile(page, "chart.html");
  await expect(viewer.frameLocator("iframe").locator("#status")).toHaveText("chart rendered");
});

test("opening a generated page directly doesn't run it as the app", async ({ page }) => {
  const seen = await mockBackend(page);
  await page.goto("/");
  await page.evaluate(() => localStorage.setItem("secret", "APP-SECRET"));
  await page.goto("/api/generated/hostile.html");
  const out = page.locator("#out");
  await expect(out).toContainText("scripts=ran");
  await expect(out).toContainText("localStorage=blocked");
  await expect(out).toContainText("fetch=blocked");
  await expect(out).not.toContainText(SECRET);
  expect(seen.documentPosts).toBe(0);
});

test("a hostile knowledge-graph page runs sandboxed", async ({ page }) => {
  await mockBackend(page, { kgHtml: fixture("hostile-kg.html") });
  await page.goto("/");
  await page.evaluate(() => localStorage.setItem("secret", "APP-SECRET"));
  const title = await page.title();
  await page.getByRole("button", { name: "Space" }).first().click();
  await page.getByRole("button", { name: "More for a.txt" }).click();
  await page.getByRole("button", { name: "View graph" }).click();
  const frame = page.locator("iframe.kg-frame");
  await expect(frame).toHaveAttribute("sandbox", "allow-scripts");
  const out = page.frameLocator("iframe.kg-frame").locator("#out");
  await expect(out).toContainText("scripts=ran");
  await expect(out).toContainText("parent=blocked");
  await expect(out).toContainText("localStorage=blocked");
  await expect(out).toContainText("fetch=blocked"); // no CORS for an opaque origin
  await expect(out).not.toContainText(SECRET);
  await expect(page).toHaveTitle(title);
});

async function openGraph(page: Page) {
  await page.getByRole("button", { name: "Space" }).first().click();
  await page.getByRole("button", { name: "More for a.txt" }).click();
  await page.getByRole("button", { name: "View graph" }).click();
  return page.frameLocator("iframe.kg-frame");
}

test("a real graph page still renders under the sandbox and policy", async ({ page }) => {
  // fixtures/graph.html comes from kg_backend._graph_documents_to_html with a
  // hostile entity name (the backend test keeps it up to date).
  await mockBackend(page, { kgHtml: fixture("graph.html") });
  const errors: string[] = [];
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto("/");
  const title = await page.title();
  const graph = await openGraph(page);
  await expect(graph.locator("#graph canvas, canvas").first()).toBeVisible(); // vis-network drew
  await expect(graph.getByText("<img src=x onerror=alert(1)>")).toBeVisible(); // legend shows it as text
  await expect(page).toHaveTitle(title);
  expect(errors.filter((e) => /Content Security Policy/.test(e))).toEqual([]);
});
