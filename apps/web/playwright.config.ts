import { defineConfig, devices } from "@playwright/test";

const PORT = 3100;

/**
 * Click-through tests on the fixture data, at desktop and phone width. Needs the local
 * Postgres (`make db-up`); global setup migrates and seeds it. Run with `make e2e`.
 */
export default defineConfig({
  testDir: "./e2e",
  globalSetup: "./e2e/global-setup.ts",
  fullyParallel: true,
  reporter: [["list"]],
  use: { baseURL: `http://localhost:${PORT}`, trace: "retain-on-failure" },
  projects: [
    {
      name: "desktop",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1280, height: 800 } },
    },
    { name: "phone", use: { ...devices["Pixel 7"] } },
  ],
  webServer: {
    command: `pnpm build && pnpm start --port ${PORT}`,
    url: `http://localhost:${PORT}/api/v1/openapi.json`,
    reuseExistingServer: false,
    timeout: 180_000,
  },
});
