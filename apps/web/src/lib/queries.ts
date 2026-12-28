/**
 * Read queries behind both the REST API and the pages (ADR 0006): every page shows only data
 * that the API also returns. Each function returns an API response shape (api-schemas.ts).
 *
 * Synthetic (fixture) matches and real ones are never mixed: once any real match exists, the
 * synthetic ones disappear from every query ("data mode").
 */
import {
  EventType,
  type CountStats,
  type MatchDoc,
  type MatchEvent,
  type PitchGeometry,
  type PositionsDoc,
  type RosterPlayer,
} from "@saha/contract";
import { and, asc, count, desc, eq, inArray } from "drizzle-orm";

import type { Db } from "@/db/client";
import {
  events,
  matches,
  matchParticipants,
  matchPositions,
  playerMatchStats,
  players,
  team,
} from "@/db/schema";

import type {
  DataMode,
  EventCount,
  EventListResponse,
  HeatGrid,
  ImportListResponse,
  LineupEntry,
  MatchHeatmapsResponse,
  MatchListResponse,
  MatchResponse,
  MatchSummary,
  PlayerListResponse,
  PlayerHeat,
  PlayerResponse,
  Result,
  TeamResponse,
  TouchPoint,
} from "./api-schemas";

const COUNT_KEYS = [
  "touches",
  "passes",
  "passes_completed",
  "shots",
  "shots_on_target",
  "goals",
  "dribbles",
  "dribbles_won",
  "tackles",
  "tackles_won",
  "dribbled_past",
  "saves",
] as const satisfies readonly (keyof CountStats)[];

export async function dataMode(db: Db): Promise<DataMode> {
  const [real] = await db
    .select({ id: matches.matchId })
    .from(matches)
    .where(eq(matches.synthetic, false))
    .limit(1);
  return real ? "real" : "demo";
}

const inMode = (mode: DataMode) => eq(matches.synthetic, mode === "demo");

export function result(us: number, opponent: number): Result {
  return us > opponent ? "win" : us < opponent ? "loss" : "draw";
}

type MatchRow = typeof matches.$inferSelect;

function summary(row: MatchRow): MatchSummary {
  return {
    match_id: row.matchId,
    date: row.date,
    synthetic: row.synthetic,
    competition: row.competition,
    opponent: { name: row.opponentName },
    score: { us: row.scoreUs, opponent: row.scoreOpponent, verified: row.doc.score.verified },
    result: result(row.scoreUs, row.scoreOpponent),
    coverage_pct: row.coveragePct,
  };
}

/** Sums each count over the matches; null where no match has a value. */
export function sumCounts(rows: CountStats[]): CountStats {
  const out = {} as CountStats;
  for (const key of COUNT_KEYS) {
    const values = rows.map((r) => r[key]).filter((v): v is number => v !== null);
    out[key] = values.length ? values.reduce((a, b) => a + b, 0) : null;
  }
  return out;
}

async function listRows(db: Db, mode: DataMode): Promise<MatchRow[]> {
  return db
    .select()
    .from(matches)
    .where(inMode(mode))
    .orderBy(desc(matches.date), asc(matches.matchId));
}

export async function getTeam(db: Db, siteName?: string): Promise<TeamResponse> {
  const mode = await dataMode(db);
  const rows = await listRows(db, mode);
  const [roster] = await db.select({ name: team.name }).from(team).limit(1);
  const results = rows.map((r) => result(r.scoreUs, r.scoreOpponent));
  const latest = rows[0];
  return {
    name: siteName || roster?.name || "",
    data_mode: mode,
    record: {
      played: rows.length,
      won: results.filter((r) => r === "win").length,
      drawn: results.filter((r) => r === "draw").length,
      lost: results.filter((r) => r === "loss").length,
      goals_for: rows.reduce((n, r) => n + r.scoreUs, 0),
      goals_against: rows.reduce((n, r) => n + r.scoreOpponent, 0),
    },
    latest_match: latest ? summary(latest) : null,
  };
}

export async function listMatches(db: Db): Promise<MatchListResponse> {
  const mode = await dataMode(db);
  return { data_mode: mode, matches: (await listRows(db, mode)).map(summary) };
}

async function matchRow(db: Db, matchId: string): Promise<MatchRow | null> {
  const mode = await dataMode(db);
  const [row] = await db
    .select()
    .from(matches)
    .where(and(eq(matches.matchId, matchId), inMode(mode)));
  return row ?? null;
}

export async function getMatch(db: Db, matchId: string): Promise<MatchResponse | null> {
  const row = await matchRow(db, matchId);
  if (!row) return null;
  const parts = await db
    .select({
      ref: matchParticipants.ref,
      team: matchParticipants.team,
      playerId: matchParticipants.playerId,
      shirtNumber: matchParticipants.shirtNumber,
      role: matchParticipants.role,
      displayName: players.displayName,
      observedMin: playerMatchStats.observedMin,
    })
    .from(matchParticipants)
    .leftJoin(players, eq(players.playerId, matchParticipants.playerId))
    .leftJoin(
      playerMatchStats,
      and(
        eq(playerMatchStats.matchId, matchParticipants.matchId),
        eq(playerMatchStats.ref, matchParticipants.ref),
      ),
    )
    .where(eq(matchParticipants.matchId, matchId));
  const order = new Map(row.doc.participants.map((p, i) => [p.ref, i]));
  const lineup: LineupEntry[] = parts
    .sort((a, b) => (order.get(a.ref) ?? 0) - (order.get(b.ref) ?? 0))
    .map((p) => ({
      ref: p.ref,
      team: p.team,
      player_id: p.playerId,
      display_name: p.displayName,
      shirt_number: p.shirtNumber,
      role: p.role,
      observed_min: p.observedMin,
    }));
  const perType = await db
    .select({ type: events.type, team: events.team, n: count() })
    .from(events)
    .where(eq(events.matchId, matchId))
    .groupBy(events.type, events.team);
  const typeOrder = EventType.options;
  const event_counts: EventCount[] = typeOrder
    .map((type) => ({
      type,
      us: perType.find((r) => r.type === type && r.team === "us")?.n ?? 0,
      opponent: perType.find((r) => r.type === type && r.team === "opponent")?.n ?? 0,
    }))
    .filter((c) => c.us + c.opponent > 0);
  return {
    match: row.doc,
    result: result(row.scoreUs, row.scoreOpponent),
    lineup,
    event_counts,
    version: row.version,
    imported_at: row.importedAt.toISOString(),
  };
}

export interface EventFilter {
  type?: string[];
  team?: string;
  player?: string;
}

export async function getMatchEvents(
  db: Db,
  matchId: string,
  filter: EventFilter = {},
): Promise<EventListResponse | null> {
  if (!(await matchRow(db, matchId))) return null;
  const where = [eq(events.matchId, matchId)];
  if (filter.type?.length) where.push(inArray(events.type, filter.type));
  if (filter.team) where.push(eq(events.team, filter.team));
  if (filter.player) where.push(eq(events.player, filter.player));
  const rows = await db
    .select({ doc: events.doc })
    .from(events)
    .where(and(...where))
    .orderBy(asc(events.seq));
  return { match_id: matchId, events: rows.map((r) => r.doc as MatchEvent) };
}

export async function getMatchStats(db: Db, matchId: string) {
  const row = await matchRow(db, matchId);
  return row ? row.statsDoc : null;
}

export async function listPlayers(db: Db): Promise<PlayerListResponse> {
  const mode = await dataMode(db);
  const roster = await db
    .select()
    .from(players)
    .orderBy(asc(players.shirtNumber), asc(players.displayName));
  const played = await db
    .select({ playerId: playerMatchStats.playerId, counts: playerMatchStats.counts })
    .from(playerMatchStats)
    .innerJoin(matches, eq(matches.matchId, playerMatchStats.matchId))
    .where(inMode(mode));
  // with real matches, the demo roster's made-up players are hidden (unless one played a real match)
  const real = new Set(
    (
      await db
        .select({ playerId: matchParticipants.playerId })
        .from(matchParticipants)
        .innerJoin(matches, eq(matches.matchId, matchParticipants.matchId))
        .where(eq(matches.synthetic, false))
    ).map((a) => a.playerId),
  );
  return {
    data_mode: mode,
    players: roster
      .filter((p) => mode === "demo" || !p.synthetic || real.has(p.playerId))
      .map((p) => {
        const mine = played.filter((r) => r.playerId === p.playerId);
        return {
          ...rosterPlayer(p),
          matches_played: mine.length,
          goals: sumCounts(mine.map((r) => r.counts)).goals,
        };
      }),
  };
}

function rosterPlayer(p: typeof players.$inferSelect): RosterPlayer {
  return {
    player_id: p.playerId,
    display_name: p.displayName,
    shirt_number: p.shirtNumber,
    positions: p.positions as RosterPlayer["positions"],
    active: p.active,
  };
}

/** Nominal heatmap cell: the pitch is split into cells of about this size. */
export const HEAT_CELL_M = 2;

export function heatSize(pitch: PitchGeometry): { cols: number; rows: number } {
  return {
    cols: Math.max(1, Math.round(pitch.length_m / HEAT_CELL_M)),
    rows: Math.max(1, Math.round(pitch.width_m / HEAT_CELL_M)),
  };
}

/** Seconds spent in each cell by `refs` (time-weighted, so matches at other rates add up). */
export class HeatCounter {
  readonly seconds: number[];
  total = 0;
  constructor(
    readonly pitch: PitchGeometry,
    readonly cols: number,
    readonly rows: number,
  ) {
    this.seconds = new Array<number>(cols * rows).fill(0);
  }

  add(doc: PositionsDoc, refs: Set<string>): this {
    const { length_m: L, width_m: W } = this.pitch;
    const dt = 1 / doc.fps;
    for (const period of doc.periods) {
      for (const track of period.tracks) {
        if (!refs.has(track.ref)) continue;
        for (let i = 0; i < track.x.length; i++) {
          const x = track.x[i];
          const y = track.y[i];
          if (x === null || y === null || x === undefined || y === undefined) continue;
          const c = Math.min(this.cols - 1, Math.max(0, Math.floor((x / L) * this.cols)));
          const r = Math.min(this.rows - 1, Math.max(0, Math.floor((y / W) * this.rows)));
          this.seconds[r * this.cols + c]! += dt;
          this.total += dt;
        }
      }
    }
    return this;
  }

  grid(): HeatGrid | null {
    if (this.total <= 0) return null;
    return {
      cols: this.cols,
      rows: this.rows,
      seconds: Math.round(this.total),
      cells: this.seconds.map((v) => Math.round((v / this.total) * 1e5) / 1e5),
    };
  }
}

/** A touch event as a dot on the map, linked to its YouTube moment (null: not placed, or its
 * period unknown). */
function touchPoint(matchId: string, doc: MatchDoc, e: MatchEvent): TouchPoint | null {
  const period = doc.periods.find((p) => p.period === e.period);
  if (e.x === null || e.y === null || !period) return null;
  return {
    match_id: matchId,
    x: e.x,
    y: e.y,
    period: e.period,
    t: e.t,
    youtube_id: period.youtube_id,
    youtube_t: e.youtube_t,
  };
}

export async function getMatchHeatmaps(
  db: Db,
  matchId: string,
): Promise<MatchHeatmapsResponse | null> {
  const row = await matchRow(db, matchId);
  if (!row) return null;
  const pitch = row.doc.pitch;
  const { cols, rows } = heatSize(pitch);
  const out: MatchHeatmapsResponse = {
    match_id: matchId,
    pitch,
    cell_m: HEAT_CELL_M,
    team: null,
    ball: null,
    players: [],
  };
  const [pos] = await db
    .select({ doc: matchPositions.doc })
    .from(matchPositions)
    .where(eq(matchPositions.matchId, matchId));
  if (!pos) return out;
  const ours = row.doc.participants.filter((p) => p.team === "us");
  const ids = ours.flatMap((p) => (p.player_id ? [p.player_id] : []));
  const names = new Map(
    (ids.length
      ? await db
          .select({ id: players.playerId, name: players.displayName })
          .from(players)
          .where(inArray(players.playerId, ids))
      : []
    ).map((r) => [r.id, r.name]),
  );
  const heat = (refs: string[]) => new HeatCounter(pitch, cols, rows).add(pos.doc, new Set(refs));
  out.team = heat(ours.map((p) => p.ref)).grid();
  out.ball = heat(["ball"]).grid();
  const touchesOf = new Map<string, TouchPoint[]>();
  const evs = await db
    .select({ doc: events.doc })
    .from(events)
    .where(and(eq(events.matchId, matchId), eq(events.type, "touch")))
    .orderBy(asc(events.seq));
  for (const { doc } of evs) {
    const e = doc as MatchEvent;
    const point = e.player ? touchPoint(matchId, row.doc, e) : null;
    if (point) touchesOf.set(e.player!, [...(touchesOf.get(e.player!) ?? []), point]);
  }
  const each: PlayerHeat[] = [];
  for (const p of ours) {
    const grid = heat([p.ref]).grid();
    if (grid)
      each.push({
        ref: p.ref,
        player_id: p.player_id,
        display_name: p.player_id ? (names.get(p.player_id) ?? null) : null,
        grid,
        touches: touchesOf.get(p.ref) ?? [],
      });
  }
  out.players = each.sort((a, b) => b.grid.seconds - a.grid.seconds);
  return out;
}

export async function getPlayer(db: Db, playerId: string): Promise<PlayerResponse | null> {
  const [p] = await db.select().from(players).where(eq(players.playerId, playerId));
  if (!p) return null;
  const mode = await dataMode(db);
  const rows = await db
    .select({ match: matches, stats: playerMatchStats, role: matchParticipants.role })
    .from(playerMatchStats)
    .innerJoin(matches, eq(matches.matchId, playerMatchStats.matchId))
    .innerJoin(
      matchParticipants,
      and(
        eq(matchParticipants.matchId, playerMatchStats.matchId),
        eq(matchParticipants.ref, playerMatchStats.ref),
      ),
    )
    .where(and(eq(playerMatchStats.playerId, playerId), inMode(mode)))
    .orderBy(desc(matches.date), asc(matches.matchId));
  const ids = rows.map((r) => r.match.matchId);
  const refOf = new Map(rows.map((r) => [r.match.matchId, r.stats.ref]));
  const pitch = rows[0]?.match.doc.pitch ?? null;
  let heatmap: HeatGrid | null = null;
  const perMatch = new Map<string, HeatGrid | null>();
  const touches: TouchPoint[] = [];
  if (pitch && ids.length) {
    const { cols, rows: nRows } = heatSize(pitch);
    const heat = new HeatCounter(pitch, cols, nRows);
    const docs = await db
      .select({ matchId: matchPositions.matchId, doc: matchPositions.doc })
      .from(matchPositions)
      .where(inArray(matchPositions.matchId, ids));
    for (const d of docs) {
      const refs = new Set([refOf.get(d.matchId)!]);
      heat.add(d.doc, refs);
      perMatch.set(d.matchId, new HeatCounter(pitch, cols, nRows).add(d.doc, refs).grid());
    }
    heatmap = heat.grid();
    const evs = await db
      .select({ matchId: events.matchId, doc: events.doc })
      .from(events)
      .where(
        and(
          inArray(events.matchId, ids),
          eq(events.type, "touch"),
          inArray(events.player, [...new Set(refOf.values())]),
        ),
      )
      .orderBy(asc(events.matchId), asc(events.seq));
    const docOf = new Map(rows.map((r) => [r.match.matchId, r.match.doc]));
    for (const { matchId, doc } of evs) {
      const e = doc as MatchEvent;
      const match = docOf.get(matchId);
      const point = match && e.player === refOf.get(matchId) ? touchPoint(matchId, match, e) : null;
      if (point) touches.push(point);
    }
  }
  return {
    data_mode: mode,
    player: rosterPlayer(p),
    totals: {
      matches: rows.length,
      observed_min: Math.round(rows.reduce((n, r) => n + r.stats.observedMin, 0) * 10) / 10,
      counts: sumCounts(rows.map((r) => r.stats.counts)),
    },
    matches: rows.map((r) => ({
      match: summary(r.match),
      ref: r.stats.ref,
      role: r.role,
      observed_min: r.stats.observedMin,
      counts: r.stats.counts,
      distance: r.stats.distance,
      heatmap: perMatch.get(r.match.matchId) ?? null,
    })),
    pitch,
    heatmap,
    touches,
  };
}

/** Admin: every imported match, real and synthetic, newest import first. */
export async function listImports(db: Db): Promise<ImportListResponse> {
  const rows = await db
    .select({
      matchId: matches.matchId,
      date: matches.date,
      synthetic: matches.synthetic,
      opponent: matches.opponentName,
      version: matches.version,
      importedAt: matches.importedAt,
    })
    .from(matches)
    .orderBy(desc(matches.importedAt), asc(matches.matchId));
  return {
    imports: rows.map((r) => ({
      match_id: r.matchId,
      date: r.date,
      synthetic: r.synthetic,
      opponent: r.opponent,
      version: r.version,
      imported_at: r.importedAt.toISOString(),
    })),
  };
}
