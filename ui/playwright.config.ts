import { defineConfig } from "@playwright/test"

export default defineConfig({
  testDir: "./tests",
  testMatch: "*.spec.ts",
  workers: 1,
  timeout: 30_000,
  use: {
    baseURL: process.env.ONKOLOOP_UI_URL ?? "http://127.0.0.1:4175",
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
    launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH },
  },
  webServer: process.env.ONKOLOOP_UI_URL
    ? undefined
    : { command: "bun run dev --port 4175", url: "http://127.0.0.1:4175", reuseExistingServer: false },
})
