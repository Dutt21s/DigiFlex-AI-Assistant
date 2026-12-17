import { defineConfig, devices } from "@playwright/test";

// Browser tests run against the Vite dev server with the backend mocked per
// test (page.route), so no API keys or Python server are needed.
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  use: { baseURL: "http://127.0.0.1:5174", trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] }, testIgnore: /viewer-browsers\.spec\.ts/ },
    // Preview checks in a full browser (DFX-12): the headless shell has no PDF
    // viewer. Playwright's Firefox (162) can't start on this macOS version
    // ("Could not find profile folder"), so Firefox is checked by hand for now.
    { name: "chromium-full", use: { ...devices["Desktop Chrome"], channel: "chromium" }, testMatch: /viewer-browsers\.spec\.ts/ },
  ],
  webServer: {
    command: "npx vite --host 127.0.0.1 --port 5174 --strictPort",
    url: "http://127.0.0.1:5174",
    reuseExistingServer: !process.env.CI,
  },
});
