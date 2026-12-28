import { execFileSync } from "node:child_process";

import postgres from "postgres";

/** Create the tests' own database if it isn't there (playwright.config.ts names it), then
 * migrate and seed it (both are idempotent). */
export default async function globalSetup() {
  const site = process.env.SITE_DATABASE_URL;
  const own = process.env.E2E_DATABASE_URL;
  if (site && own) {
    const name = new URL(own).pathname.replace(/^\//, "");
    const sql = postgres(site, { max: 1, onnotice: () => {} });
    try {
      const [row] = await sql`select 1 as ok from pg_database where datname = ${name}`;
      if (!row) await sql.unsafe(`create database "${name.replace(/"/g, '""')}"`);
    } finally {
      await sql.end();
    }
  }
  for (const script of ["db:migrate", "db:seed"]) {
    execFileSync("pnpm", [script], { stdio: "inherit", env: process.env });
  }
}
