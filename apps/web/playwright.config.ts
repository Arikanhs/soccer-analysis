import { defineConfig, devices } from "@playwright/test";

import { loadRootEnv } from "./src/lib/load-env";

const PORT = 3100;

// The tests' own database beside the site's (`<name>_e2e`), so real matches published to the
// local site never change what the tests see; global setup creates, migrates and seeds it.
loadRootEnv();
if (process.env.DATABASE_URL && !process.env.E2E_DATABASE_URL) {
  const url = new URL(process.env.DATABASE_URL);
  url.pathname = `${url.pathname.replace(/^\//, "")}_e2e`;
  process.env.SITE_DATABASE_URL = process.env.DATABASE_URL;
  process.env.E2E_DATABASE_URL = url.toString();
}
process.env.DATABASE_URL = process.env.E2E_DATABASE_URL ?? process.env.DATABASE_URL;

/**
 * Click-through tests on the fixture data, at desktop and phone width. Needs the local
 * Postgres (`make db-up`); global setup creates, migrates and seeds the tests' own database
 * (the site's name + `_e2e`). Run with `make e2e`.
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
    env: { DATABASE_URL: process.env.DATABASE_URL ?? "" },
    timeout: 180_000,
  },
});
