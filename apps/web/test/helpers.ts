import path from "node:path";

import { PGlite } from "@electric-sql/pglite";
import { drizzle } from "drizzle-orm/pglite";
import { migrate } from "drizzle-orm/pglite/migrator";
import { NextRequest } from "next/server";

import type { Db } from "@/db/client";
import { schema } from "@/db/schema";
import { newSession, SESSION_COOKIE, signSession, type Role } from "@/lib/auth";
import { fixtureBundles } from "@/lib/fixtures";
import { importBundle } from "@/lib/import";

/** A fresh in-memory Postgres with our migrations applied. */
export async function emptyDb(): Promise<Db> {
  const db = drizzle(new PGlite(), { schema });
  await migrate(db, { migrationsFolder: path.resolve(import.meta.dirname, "../drizzle") });
  return db as unknown as Db;
}

/** A database holding the three synthetic fixture matches. */
export async function fixtureDb(): Promise<Db> {
  const db = await emptyDb();
  for (const bundle of fixtureBundles()) await importBundle(db, bundle);
  return db;
}

export type Bundle = {
  roster?: { team_name: string; players: { player_id: string }[] };
  match: {
    match_id: string;
    synthetic: boolean;
    participants: { ref: string; player_id: string | null }[];
    [k: string]: unknown;
  };
  events: {
    match_id: string;
    events: { id: string; type: string; team: string; player: string | null }[];
  };
  stats: {
    match_id: string;
    players: { ref: string; player_id: string | null; counts: Record<string, number | null> }[];
  };
  positions?: { match_id: string };
};

export function bundles(): Bundle[] {
  return fixtureBundles() as Bundle[];
}

/** A copy of a fixture bundle under another id, e.g. to stand in for a real match. */
export function renamed(bundle: Bundle, matchId: string, synthetic: boolean): Bundle {
  const copy = structuredClone(bundle);
  delete copy.roster;
  copy.match.match_id = matchId;
  copy.match.synthetic = synthetic;
  copy.events.match_id = matchId;
  copy.stats.match_id = matchId;
  if (copy.positions) copy.positions.match_id = matchId;
  return copy;
}

export async function cookieFor(role: Role): Promise<string> {
  const token = await signSession(newSession(role), process.env.AUTH_SECRET!);
  return `${SESSION_COOKIE}=${token}`;
}

export function request(
  url: string,
  init: { cookie?: string; method?: string; body?: string; headers?: Record<string, string> } = {},
) {
  const headers: Record<string, string> = { ...init.headers };
  if (init.cookie) headers.cookie = init.cookie;
  return new NextRequest(new URL(url, "http://localhost"), {
    method: init.method ?? "GET",
    headers,
    body: init.body,
  });
}

export const params = <T extends Record<string, string>>(p: T) => ({ params: Promise.resolve(p) });
