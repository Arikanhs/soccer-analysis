import type { PgDatabase, PgQueryResultHKT } from "drizzle-orm/pg-core";
import { drizzle } from "drizzle-orm/postgres-js";
import postgres from "postgres";

import { schema } from "./schema";

/** Any Drizzle Postgres database with our schema: postgres.js in the app, PGlite in tests. */
export type Db = PgDatabase<PgQueryResultHKT, typeof schema>;

const globalForDb = globalThis as unknown as { sahaDb?: Db; sahaTestDb?: Db };

export function getDb(): Db {
  if (globalForDb.sahaTestDb) return globalForDb.sahaTestDb;
  if (!globalForDb.sahaDb) {
    const url = process.env.DATABASE_URL;
    if (!url) throw new Error("DATABASE_URL is not set (see .env.example)");
    // Kept on globalThis so hot reloads in `next dev` reuse one connection pool.
    globalForDb.sahaDb = drizzle(postgres(url, { max: 5 }), { schema });
  }
  return globalForDb.sahaDb;
}

/** Tests swap in an in-memory database. */
export function setTestDb(db: Db | undefined): void {
  globalForDb.sahaTestDb = db;
}
