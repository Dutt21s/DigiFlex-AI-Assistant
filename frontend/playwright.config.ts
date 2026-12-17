import { defineConfig, devices } from "@playwright/test";

// Browser tests run against the Vite dev server with the backend mocked per
// test (page.route), so no API keys or Python server are needed.
export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  use: { baseURL: "http://127.0.0.1:5174", trace: "retain-on-failure" },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] }, testIgnore: /(viewer-browsers|real-backend)\.spec\.ts/ },
    // The real FastAPI app with only the chat model faked (tests/e2e_server.py), DFX-104.
    { name: "real-backend", use: { ...devices["Desktop Chrome"], baseURL: "http://127.0.0.1:5175" }, testMatch: /real-backend\.spec\.ts/ },
    // Preview checks in a full browser (DFX-12): the headless shell has no PDF
    // viewer. Playwright's Firefox (162) can't start on this macOS version
    // ("Could not find profile folder"), so Firefox is checked by hand for now.
    { name: "chromium-full", use: { ...devices["Desktop Chrome"], channel: "chromium" }, testMatch: /viewer-browsers\.spec\.ts/ },
  ],
  webServer: [
    {
      command: "npx vite --host 127.0.0.1 --port 5174 --strictPort",
      url: "http://127.0.0.1:5174",
      reuseExistingServer: !process.env.CI,
    },
    {
      // Fresh temp folder each run; the model is faked, nothing goes online.
      command: "uv run python ../tests/e2e_server.py --port 8765",
      url: "http://127.0.0.1:8765/api/health",
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: "npx vite --host 127.0.0.1 --port 5175 --strictPort",
      url: "http://127.0.0.1:5175",
      env: { API_TARGET: "http://127.0.0.1:8765" },
      reuseExistingServer: false,
    },
  ],
});
