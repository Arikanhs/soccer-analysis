import { count, eq } from "drizzle-orm";
import { beforeAll, describe, expect, it } from "vitest";
import { ZodError } from "zod";

import type { Db } from "@/db/client";
import { events, matches, players, team } from "@/db/schema";
import { ImportConflict, importBundle } from "@/lib/import";

import { bundles, emptyDb, renamed } from "./helpers";

async function rows(db: Db, table: typeof matches | typeof events | typeof players) {
  const [r] = await db.select({ n: count() }).from(table);
  return r!.n;
}

describe("importBundle", () => {
  let db: Db;
  beforeAll(async () => {
    db = await emptyDb();
  });

  it("imports the roster and every fixture match", async () => {
    const all = bundles();
    for (const b of all) {
      const res = await importBundle(db, b);
      expect(res.match).toEqual({ match_id: b.match.match_id, version: 1, status: "created" });
    }
    expect(await rows(db, matches)).toBe(all.length);
    expect(await rows(db, players)).toBe(all[0]!.roster!.players.length);
    const [t] = await db.select().from(team);
    expect(t?.name).toBe(all[0]!.roster!.team_name);
    const total = all.reduce((n, b) => n + b.events.events.length, 0);
    expect(await rows(db, events)).toBe(total);
  });

  it("changes nothing when the same files are imported again", async () => {
    const b = bundles()[0]!;
    const res = await importBundle(db, b);
    expect(res.match).toEqual({ match_id: b.match.match_id, version: 1, status: "unchanged" });
  });

  it("replaces a changed match and bumps its version", async () => {
    const b = bundles()[1]!;
    delete b.roster;
    const dropped = b.events.events.pop()!;
    const res = await importBundle(db, b);
    expect(res.match).toEqual({ match_id: b.match.match_id, version: 2, status: "updated" });
    const kept = await db
      .select({ n: count() })
      .from(events)
      .where(eq(events.matchId, b.match.match_id));
    expect(kept[0]!.n).toBe(b.events.events.length);
    const gone = await db.select().from(events).where(eq(events.id, dropped.id));
    expect(gone.filter((e) => e.matchId === b.match.match_id)).toHaveLength(0);
  });

  it("rejects documents that disagree on the match id, and writes nothing", async () => {
    const b = renamed(bundles()[0]!, "other-001", true);
    b.stats.match_id = "something-else";
    const before = await rows(db, matches);
    await expect(importBundle(db, b)).rejects.toBeInstanceOf(ZodError);
    expect(await rows(db, matches)).toBe(before);
  });

  it("rejects events that point at someone not in the match", async () => {
    const b = renamed(bundles()[0]!, "other-002", true);
    b.events.events[0]!.player = "us:nobody";
    await expect(importBundle(db, b)).rejects.toThrow(/not in match.participants: us:nobody/);
  });

  it("rejects duplicate event ids", async () => {
    const b = renamed(bundles()[0]!, "other-003", true);
    b.events.events[1]!.id = b.events.events[0]!.id;
    await expect(importBundle(db, b)).rejects.toThrow(/duplicate event id/);
  });

  it("refuses a match whose players aren't in the roster, and rolls back", async () => {
    const fresh = await emptyDb();
    const b = renamed(bundles()[0]!, "fixture-demo-001", true);
    await expect(importBundle(fresh, b)).rejects.toBeInstanceOf(ImportConflict);
    expect(await rows(fresh, matches)).toBe(0);
  });

  it("needs events and stats with a match", async () => {
    const { match } = bundles()[0]!;
    await expect(importBundle(db, { match })).rejects.toThrow(/needs its events and stats/);
    await expect(importBundle(db, {})).rejects.toThrow(/send a roster, a match, or both/);
  });
});
