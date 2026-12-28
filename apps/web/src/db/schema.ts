/**
 * Postgres tables for published results. Each match is imported whole from the contract files
 * (match.json, events.json, stats.json, positions.json) by `importBundle`, so the contract stays
 * the source of truth: the full documents are kept in jsonb, and the columns beside them are
 * only what the API filters and sorts on.
 */
import type {
  CountStats,
  DistanceStats,
  MatchDoc,
  MatchEvent,
  PositionsDoc,
  RateStats,
  StatsDoc,
} from "@saha/contract";
import {
  boolean,
  date,
  index,
  integer,
  jsonb,
  pgTable,
  primaryKey,
  doublePrecision,
  smallint,
  text,
  timestamp,
} from "drizzle-orm/pg-core";

const updatedAt = () => timestamp("updated_at", { withTimezone: true }).notNull().defaultNow();

/** Our team: one row, from roster.json. */
export const team = pgTable("team", {
  id: smallint("id").primaryKey().default(1),
  name: text("name").notNull(),
  updatedAt: updatedAt(),
});

export const players = pgTable("players", {
  playerId: text("player_id").primaryKey(),
  displayName: text("display_name").notNull(),
  shirtNumber: smallint("shirt_number"),
  positions: text("positions").array().notNull(),
  active: boolean("active").notNull(),
  /** Came with the fixture matches' roster: hidden once real matches exist. */
  synthetic: boolean("synthetic").notNull().default(false),
  updatedAt: updatedAt(),
});

export const matches = pgTable(
  "matches",
  {
    matchId: text("match_id").primaryKey(),
    date: date("date").notNull(),
    /** Fixtures and demo data. Never shown next to real matches. */
    synthetic: boolean("synthetic").notNull(),
    competition: text("competition"),
    opponentName: text("opponent_name").notNull(),
    scoreUs: smallint("score_us").notNull(),
    scoreOpponent: smallint("score_opponent").notNull(),
    coveragePct: doublePrecision("coverage_pct").notNull(),
    doc: jsonb("doc").$type<MatchDoc>().notNull(),
    /** stats.json as published. The per-player rows below are copies, for cross-match queries. */
    statsDoc: jsonb("stats_doc").$type<StatsDoc>().notNull(),
    /** Bumped each time a changed version of the match is imported. */
    version: integer("version").notNull().default(1),
    /** sha256 of the imported documents, so re-importing the same files changes nothing. */
    contentHash: text("content_hash").notNull(),
    importedAt: timestamp("imported_at", { withTimezone: true }).notNull().defaultNow(),
  },
  (t) => [index("matches_date_idx").on(t.date)],
);

const matchRef = () =>
  text("match_id")
    .notNull()
    .references(() => matches.matchId, { onDelete: "cascade" });

export const matchParticipants = pgTable(
  "match_participants",
  {
    matchId: matchRef(),
    ref: text("ref").notNull(),
    team: text("team").$type<"us" | "opponent">().notNull(),
    playerId: text("player_id").references(() => players.playerId),
    shirtNumber: smallint("shirt_number"),
    role: text("role").$type<"outfield" | "goalkeeper">().notNull(),
  },
  (t) => [
    primaryKey({ columns: [t.matchId, t.ref] }),
    index("match_participants_player_idx").on(t.playerId),
  ],
);

export const events = pgTable(
  "events",
  {
    matchId: matchRef(),
    id: text("id").notNull(),
    /** Position in events.json (ordered by period, then time). */
    seq: integer("seq").notNull(),
    type: text("type").notNull(),
    team: text("team").notNull(),
    player: text("player"),
    doc: jsonb("doc").$type<MatchEvent>().notNull(),
  },
  (t) => [
    primaryKey({ columns: [t.matchId, t.id] }),
    index("events_match_seq_idx").on(t.matchId, t.seq),
    index("events_player_idx").on(t.player),
  ],
);

export const playerMatchStats = pgTable(
  "player_match_stats",
  {
    matchId: matchRef(),
    ref: text("ref").notNull(),
    team: text("team").$type<"us" | "opponent">().notNull(),
    playerId: text("player_id").references(() => players.playerId),
    observedMin: doublePrecision("observed_min").notNull(),
    counts: jsonb("counts").$type<CountStats>().notNull(),
    per44: jsonb("per44").$type<RateStats>().notNull(),
    distance: jsonb("distance").$type<DistanceStats>().notNull(),
  },
  (t) => [
    primaryKey({ columns: [t.matchId, t.ref] }),
    index("player_match_stats_player_idx").on(t.playerId),
  ],
);

export const teamMatchStats = pgTable(
  "team_match_stats",
  {
    matchId: matchRef(),
    team: text("team").$type<"us" | "opponent">().notNull(),
    goals: smallint("goals").notNull(),
    possessionPct: doublePrecision("possession_pct"),
    counts: jsonb("counts").$type<CountStats>().notNull(),
  },
  (t) => [primaryKey({ columns: [t.matchId, t.team] })],
);

/** Downsampled positions (heatmaps, minimap). Large, so kept apart from the match row. */
export const matchPositions = pgTable("match_positions", {
  matchId: matchRef().primaryKey(),
  doc: jsonb("doc").$type<PositionsDoc>().notNull(),
});

export const schema = {
  team,
  players,
  matches,
  matchParticipants,
  events,
  playerMatchStats,
  teamMatchStats,
  matchPositions,
};

export type MatchRow = typeof matches.$inferSelect;
