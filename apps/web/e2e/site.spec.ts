import { expect, test, type Page } from "@playwright/test";

const shots = (page: Page, name: string) =>
  page.screenshot({
    path: `test-results/screens/${test.info().project.name}-${name}.png`,
    fullPage: true,
  });

async function login(page: Page, role: "player" | "admin", locale: "tr" | "en" = "tr") {
  await page.goto(locale === "en" ? "/en/login" : "/login");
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
  await expect(page.getByRole("heading", { name: "Giriş" })).toBeVisible();
  await expect(page.getByRole("navigation")).toHaveCount(0);
  const api = await page.request.get("/api/v1/matches");
  expect(api.status()).toBe(401);
  await shots(page, "login");
});

test("click through matches and players in Turkish", async ({ page }) => {
  await login(page, "player");
  await expect(page.getByRole("note")).toContainText("Örnek (sentetik) veriler");
  await expect(page.getByText("Sezon")).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "home");

  await page.getByRole("navigation").getByRole("link", { name: "Maçlar" }).click();
  await expect(page.getByRole("heading", { name: "Maçlar" })).toBeVisible();
  const rows = page.getByRole("main").getByRole("listitem");
  await expect(rows).toHaveCount(3);
  await noSidewaysScroll(page);
  await shots(page, "matches");

  await rows.first().getByRole("link").click();
  await expect(page).toHaveURL(/\/matches\/fixture-demo-001$/);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Demo Rakip FC");
  await expect(page.getByText("3–1")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Takım istatistikleri" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Kadro" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "match");

  const firstPlayer = page.getByRole("main").getByRole("listitem").first().getByRole("link");
  const name = (await firstPlayer.textContent())!.trim();
  await firstPlayer.click();
  await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Maç maç" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "player");

  await page.getByRole("navigation").getByRole("link", { name: "Oyuncular" }).click();
  await expect(page.getByRole("row")).toHaveCount(13); // header + 12 players
  await noSidewaysScroll(page);
  await shots(page, "players");
});

test("switches to English and keeps the page", async ({ page }) => {
  await login(page, "player");
  await page.goto("/matches/fixture-demo-002");
  await page.getByRole("group", { name: "Dil" }).getByRole("link", { name: "en" }).click();
  await expect(page).toHaveURL(/\/en\/matches\/fixture-demo-002$/);
  await expect(page.getByRole("heading", { name: "Team stats" })).toBeVisible();
  await expect(page.getByRole("navigation").getByRole("link", { name: "Players" })).toBeVisible();
  await noSidewaysScroll(page);
  await shots(page, "match-en");
  await page.getByRole("navigation").getByRole("link", { name: "Players" }).click();
  await expect(page).toHaveURL(/\/en\/players$/);
  await expect(page.getByRole("columnheader", { name: "Matches" })).toBeVisible();
});

test("only admins see the admin page", async ({ page }) => {
  await login(page, "player");
  await expect(page.getByRole("navigation").getByRole("link", { name: "Yönetim" })).toHaveCount(0);
  await page.goto("/admin");
  await expect(page.getByRole("heading", { name: "Sayfa bulunamadı" })).toBeVisible();

  await page.getByRole("button", { name: "Çıkış" }).click();
  await expect(page).toHaveURL(/\/login$/);
  await login(page, "admin");
  await page.getByRole("navigation").getByRole("link", { name: "Yönetim" }).click();
  await expect(page.getByRole("heading", { name: "Yayınlanan maçlar" })).toBeVisible();
  await expect(page.getByRole("row")).toHaveCount(4);
  await shots(page, "admin");
});

test("unknown pages get a localized 404", async ({ page }) => {
  await login(page, "player", "en");
  await page.goto("/en/no-such-page");
  await expect(page.getByRole("heading", { name: "Page not found" })).toBeVisible();
});
