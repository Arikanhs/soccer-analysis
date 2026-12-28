import { readFileSync } from "node:fs";
import path from "node:path";

import { expect, test, type Page } from "@playwright/test";

import { repoRoot } from "../src/lib/load-env";

/** The first demo match's score, from its fixture: `make fixtures` can change it. */
const demoScore = (() => {
  const file = path.join(repoRoot(), "packages/contract/fixtures/fixture-demo-001/match.json");
  const { score } = JSON.parse(readFileSync(file, "utf8")) as {
    score: { us: number; opponent: number };
  };
  return `${score.us}–${score.opponent}`;
})();

const shots = (page: Page, name: string) =>
  page.screenshot({
    path: `test-results/screens/${test.info().project.name}-${name}.png`,
    fullPage: true,
  });

async function login(page: Page, role: "player" | "admin", locale: "en" | "tr" = "en") {
  await page.goto(locale === "tr" ? "/tr/login" : "/login");
  const label = {
    tr: { player: "Oyuncu olarak gir", admin: "Yönetici olarak gir" },
    en: { player: "Log in as a player", admin: "Log in as an admin" },
  };
  await page.getByRole("button", { name: label[locale][role] }).click();
  await page.waitForURL((url) => !url.pathname.endsWith("/login"));
}

/** The page must not scroll sideways (tables scroll inside their own box). */
async function noSidewaysScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
  );
  expect(overflow).toBeLessThanOrEqual(1);
}

test("signed-out visitors only see the login page", async ({ page }) => {
  await page.goto("/matches");
  await expect(page).toHaveURL(/\/login\?next=%2Fmatches$/);
  await expect(page.getByRole("heading", { name: "Log in" })).toBeVisible();
  await expect(page.getByRole("navigation")).toHaveCount(0);
  const api = await page.request.get("/api/v1/matches");
  expect(api.status()).toBe(401);
  await shots(page, "login");
});

test("click through matches and players in English", async ({ page }) => {
  await login(page, "player");
  await expect(page.getByRole("note")).toContainText("Showing demo (synthetic) data");
  await expect(page.getByText("Season")).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "home");

  await page.getByRole("navigation").getByRole("link", { name: "Matches" }).click();
  await expect(page.getByRole("heading", { name: "Matches" })).toBeVisible();
  const rows = page.getByRole("main").getByRole("listitem");
  await expect(rows).toHaveCount(3);
  await noSidewaysScroll(page);
  await shots(page, "matches");

  await rows.first().getByRole("link").click();
  await expect(page).toHaveURL(/\/matches\/fixture-demo-001$/);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Demo Opponents FC");
  await expect(page.getByText(demoScore)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Team stats" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Lineup" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "match");

  // a lineup row opens the player's panel for this match, under their name
  const firstPlayer = page
    .getByRole("main")
    .getByRole("listitem")
    .first()
    .getByRole("link")
    .first();
  const name = (await firstPlayer.locator("span").nth(1).textContent())!.trim();
  await firstPlayer.click();
  await expect(page).toHaveURL(/\/matches\/fixture-demo-001\?player=/);
  await expect(firstPlayer).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByText("In this match")).toBeVisible();
  await expect(page.getByText("We attack").first()).toBeVisible();
  await page.getByRole("button", { name: "Turf" }).first().click();
  await expect(page.locator("html")).toHaveAttribute("data-heat", "turf");
  await noSidewaysScroll(page);
  await shots(page, "match-player");
  await page.getByRole("link", { name: /All their matches/ }).click();
  await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Match by match" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "player");

  await page.getByRole("navigation").getByRole("link", { name: "Players" }).click();
  await expect(page.getByRole("row")).toHaveCount(13); // header + 12 players
  await noSidewaysScroll(page);
  await shots(page, "players");
});

test("switches to Turkish and keeps the page", async ({ page }) => {
  await login(page, "player");
  await page.goto("/matches/fixture-demo-002");
  await page.getByRole("group", { name: "Language" }).getByRole("link", { name: "tr" }).click();
  await expect(page).toHaveURL(/\/tr\/matches\/fixture-demo-002$/);
  await expect(page.getByRole("heading", { name: "Takım istatistikleri" })).toBeVisible();
  await expect(page.getByRole("navigation").getByRole("link", { name: "Oyuncular" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "match-tr");
  await page.getByRole("navigation").getByRole("link", { name: "Oyuncular" }).click();
  await expect(page).toHaveURL(/\/tr\/players$/);
  await expect(page.getByRole("columnheader", { name: "Maç" })).toBeVisible();
});

test("only admins see the admin page", async ({ page }) => {
  await login(page, "player");
  await expect(page.getByRole("navigation").getByRole("link", { name: "Admin" })).toHaveCount(0);
  await page.goto("/admin");
  await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();

  await page.getByRole("button", { name: "Log out" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await login(page, "admin");
  await page.getByRole("navigation").getByRole("link", { name: "Admin" }).click();
  await expect(page.getByRole("heading", { name: "Published matches" })).toBeVisible();
  await expect(page.getByRole("row")).toHaveCount(4);
  await shots(page, "admin");
});

test("unknown pages get a localized 404", async ({ page }) => {
  await login(page, "player", "tr");
  await page.goto("/tr/no-such-page");
  await expect(page.getByRole("heading", { name: "Sayfa bulunamadı" })).toBeVisible();
});
