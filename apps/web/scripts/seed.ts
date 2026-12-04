/**
 * Load the synthetic fixture matches through the same import path that `saha publish` uses.
 * Safe to re-run: unchanged matches are skipped.
 */
import { drizzle } from "drizzle-orm/postgres-js";
import postgres from "postgres";

import type { Db } from "../src/db/client";
import { schema } from "../src/db/schema";
import { fixtureBundles } from "../src/lib/fixtures";
import { importBundle } from "../src/lib/import";
import { loadRootEnv } from "../src/lib/load-env";

loadRootEnv();
const url = process.env.DATABASE_URL;
if (!url) throw new Error("DATABASE_URL is not set (see .env.example)");
const client = postgres(url, { max: 1, onnotice: () => {} });
const db = drizzle(client, { schema }) as unknown as Db;
for (const bundle of fixtureBundles()) {
  const result = await importBundle(db, bundle);
  if (result.roster) console.log(`roster: ${result.roster.players} players`);
  if (result.match)
    console.log(`${result.match.match_id}: ${result.match.status} (v${result.match.version})`);
}
await client.end();
