/** Apply the SQL migrations in apps/web/drizzle to DATABASE_URL. */
import { drizzle } from "drizzle-orm/postgres-js";
import { migrate } from "drizzle-orm/postgres-js/migrator";
import postgres from "postgres";

import { loadRootEnv } from "../src/lib/load-env";

loadRootEnv();
const url = process.env.DATABASE_URL;
if (!url) throw new Error("DATABASE_URL is not set (see .env.example)");
const client = postgres(url, { max: 1, onnotice: () => {} });
await migrate(drizzle(client), {
  migrationsFolder: new URL("../drizzle", import.meta.url).pathname,
});
await client.end();
console.log("migrations applied");
