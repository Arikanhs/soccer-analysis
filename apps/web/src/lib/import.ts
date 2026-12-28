/**
 * Import published contract files into Postgres. Used by `POST /api/v1/import` (which
 * `saha publish` calls from Phase W3) and by the seed script for the fixture matches.
 *
 * One call is one transaction: if any check fails, nothing is written. Importing the same
 * documents again changes nothing; importing changed documents replaces the match and bumps
 * its version.
 */
import { createHash } from "node:crypto";

import { EventsDoc, MatchDoc, PositionsDoc, RosterDoc, StatsDoc } from "@saha/contract";
import { eq, inArray, sql } from "drizzle-orm";
import { z } from "zod";

import type { Db } from "@/db/client";
import {
  events,
  matches,
  matchParticipants,
  matchPositions,
  playerMatchStats,
  players,
  team,
  teamMatchStats,
} from "@/db/schema";

export const ImportBody = z
  .strictObject({
    roster: RosterDoc.optional(),
    match: MatchDoc.optional(),
    events: EventsDoc.optional(),
    stats: StatsDoc.optional(),
    positions: PositionsDoc.optional(),
  })
  .superRefine((body, ctx) => {
    const issue = (message: string) => ctx.addIssue({ code: "custom", message });
    const { match, events: ev, stats, positions } = body;
    if (!body.roster && !match) issue("send a roster, a match, or both");
    if (!match) {
      if (ev || stats || positions) issue("events, stats and positions need their match");
      return;
    }
    if (!ev || !stats) {
      issue("a match needs its events and stats");
      return;
    }
    const id = match.match_id;
    for (const [name, doc] of [
      ["events", ev],
      ["stats", stats],
      ["positions", positions],
    ] as const) {
      if (doc && doc.match_id !== id) issue(`${name}.match_id is ${doc.match_id}, expected ${id}`);
    }
    const ids = new Set<string>();
    for (const e of ev.events) {
      if (ids.has(e.id)) issue(`duplicate event id ${e.id}`);
      ids.add(e.id);
    }
    const refs = new Set(match.participants.map((p) => p.ref));
    const unknown = new Set<string>();
    for (const e of ev.events) {
      for (const ref of [e.player, e.recipient, e.opponent]) {
        if (ref && !refs.has(ref)) unknown.add(ref);
      }
    }
    for (const p of stats.players) if (!refs.has(p.ref)) unknown.add(p.ref);
    if (unknown.size) issue(`not in match.participants: ${[...unknown].sort().join(", ")}`);
  });
export type ImportBody = z.infer<typeof ImportBody>;

export type MatchImportStatus = "created" | "updated" | "unchanged";

export interface ImportResult {
  roster: { team_name: string; players: number } | null;
  match: { match_id: string; version: number; status: MatchImportStatus } | null;
}

/** A problem with the data itself (as opposed to its shape): reported as 422. */
export class ImportConflict extends Error {}

export function contentHash(body: ImportBody): string {
  const { match, events: ev, stats, positions } = body;
  return createHash("sha256")
    .update(JSON.stringify([match, ev, stats, positions ?? null]))
    .digest("hex");
}

const CHUNK = 500;

function chunks<T>(rows: T[]): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < rows.length; i += CHUNK) out.push(rows.slice(i, i + CHUNK));
  return out;
}

export async function importBundle(db: Db, raw: unknown): Promise<ImportResult> {
  const body = ImportBody.parse(raw);
  return db.transaction(async (tx) => {
    const result: ImportResult = { roster: null, match: null };

    if (body.roster) {
      const { roster } = body;
      await tx
        .insert(team)
        .values({ id: 1, name: roster.team_name })
        .onConflictDoUpdate({
          target: team.id,
          set: { name: roster.team_name, updatedAt: sql`now()` },
        });
      for (const p of roster.players) {
        const row = {
          displayName: p.display_name,
          shirtNumber: p.shirt_number,
          positions: p.positions,
          active: p.active,
          synthetic: body.match?.synthetic ?? false,
        };
        await tx
          .insert(players)
          .values({ playerId: p.player_id, ...row })
          .onConflictDoUpdate({ target: players.playerId, set: { ...row, updatedAt: sql`now()` } });
      }
      result.roster = { team_name: roster.team_name, players: roster.players.length };
    }

    const { match, events: ev, stats, positions } = body;
    if (!match || !ev || !stats) return result;
    const matchId = match.match_id;
    const hash = contentHash(body);

    const [existing] = await tx
      .select({ version: matches.version, contentHash: matches.contentHash })
      .from(matches)
      .where(eq(matches.matchId, matchId));
    if (existing?.contentHash === hash) {
      result.match = { match_id: matchId, version: existing.version, status: "unchanged" };
      return result;
    }

    const ourIds = match.participants.flatMap((p) => (p.player_id ? [p.player_id] : []));
    if (ourIds.length) {
      const known = await tx
        .select({ id: players.playerId })
        .from(players)
        .where(inArray(players.playerId, ourIds));
      const missing = ourIds.filter((id) => !known.some((k) => k.id === id));
      if (missing.length) {
        throw new ImportConflict(
          `player_id not in the roster: ${missing.join(", ")}. Import roster.json first or with the match.`,
        );
      }
    }

    // Replace the match whole: children go with the old row (ON DELETE CASCADE).
    if (existing) await tx.delete(matches).where(eq(matches.matchId, matchId));
    const version = existing ? existing.version + 1 : 1;
    await tx.insert(matches).values({
      matchId,
      date: match.date,
      synthetic: match.synthetic,
      competition: match.competition,
      opponentName: match.opponent.name,
      scoreUs: match.score.us,
      scoreOpponent: match.score.opponent,
      coveragePct: match.coverage.coverage_pct,
      doc: match,
      statsDoc: stats,
      version,
      contentHash: hash,
    });
    await tx.insert(matchParticipants).values(
      match.participants.map((p) => ({
        matchId,
        ref: p.ref,
        team: p.team,
        playerId: p.player_id,
        shirtNumber: p.shirt_number,
        role: p.role,
      })),
    );
    for (const part of chunks(ev.events.map((e, seq) => ({ e, seq })))) {
      await tx.insert(events).values(
        part.map(({ e, seq }) => ({
          matchId,
          id: e.id,
          seq,
          type: e.type,
          team: e.team,
          player: e.player,
          doc: e,
        })),
      );
    }
    if (stats.players.length) {
      await tx.insert(playerMatchStats).values(
        stats.players.map((p) => ({
          matchId,
          ref: p.ref,
          team: p.team,
          playerId: p.player_id,
          observedMin: p.observed_min,
          counts: p.counts,
          per44: p.per44,
          distance: p.distance,
        })),
      );
    }
    if (stats.teams.length) {
      await tx.insert(teamMatchStats).values(
        stats.teams.map((t) => ({
          matchId,
          team: t.team,
          goals: t.goals,
          possessionPct: t.possession_pct,
          counts: t.counts,
        })),
      );
    }
    if (positions) await tx.insert(matchPositions).values({ matchId, doc: positions });

    result.match = { match_id: matchId, version, status: existing ? "updated" : "created" };
    return result;
  });
}
