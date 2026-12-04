/**
 * Response shapes of the REST API. They type the query functions, generate the OpenAPI
 * document, and are checked against real responses in the tests. Contract documents
 * (MatchDoc, StatsDoc, MatchEvent, ...) are returned as published.
 */
import {
  CountStats,
  DistanceStats,
  EventType,
  MatchDoc,
  MatchEvent,
  PlayingPosition,
  Role,
  RosterPlayer,
  StatsDoc,
  Team,
} from "@saha/contract";
import { z } from "zod";

export const DataMode = z
  .enum(["real", "demo"])
  .describe(
    "`demo` while only synthetic (fixture) matches exist. The API never mixes synthetic and real matches.",
  );
export type DataMode = z.infer<typeof DataMode>;

export const Result = z.enum(["win", "draw", "loss"]);
export type Result = z.infer<typeof Result>;

export const MatchSummary = z.object({
  match_id: z.string(),
  date: z.iso.date(),
  synthetic: z.boolean(),
  competition: z.string().nullable(),
  opponent: z.object({ name: z.string() }),
  score: z.object({ us: z.number().int(), opponent: z.number().int(), verified: z.boolean() }),
  result: Result,
  coverage_pct: z.number(),
});
export type MatchSummary = z.infer<typeof MatchSummary>;

export const TeamRecord = z.object({
  played: z.number().int(),
  won: z.number().int(),
  drawn: z.number().int(),
  lost: z.number().int(),
  goals_for: z.number().int(),
  goals_against: z.number().int(),
});

export const TeamResponse = z.object({
  name: z.string().describe("Our team's name (the site setting, else roster.json)"),
  data_mode: DataMode,
  record: TeamRecord,
  latest_match: MatchSummary.nullable(),
});
export type TeamResponse = z.infer<typeof TeamResponse>;

export const MatchListResponse = z.object({
  data_mode: DataMode,
  matches: z.array(MatchSummary),
});
export type MatchListResponse = z.infer<typeof MatchListResponse>;

export const LineupEntry = z.object({
  ref: z.string(),
  team: Team,
  player_id: z.string().nullable(),
  display_name: z.string().nullable().describe("Roster name; null for opponents"),
  shirt_number: z.number().int().nullable(),
  role: Role,
  observed_min: z.number().nullable(),
});
export type LineupEntry = z.infer<typeof LineupEntry>;

export const EventCount = z.object({
  type: EventType,
  us: z.number().int(),
  opponent: z.number().int(),
});
export type EventCount = z.infer<typeof EventCount>;

export const MatchResponse = z.object({
  match: MatchDoc,
  result: Result,
  lineup: z.array(LineupEntry),
  event_counts: z.array(EventCount).describe("Events per type and team, for types that occur"),
  version: z.number().int(),
  imported_at: z.iso.datetime({ offset: true }),
});
export type MatchResponse = z.infer<typeof MatchResponse>;

export const EventListResponse = z.object({
  match_id: z.string(),
  events: z.array(MatchEvent),
});
export type EventListResponse = z.infer<typeof EventListResponse>;

export const StatsResponse = StatsDoc;

export const PlayerSummary = z.object({
  player_id: z.string(),
  display_name: z.string(),
  shirt_number: z.number().int().nullable(),
  positions: z.array(PlayingPosition),
  active: z.boolean(),
  matches_played: z.number().int(),
  goals: z.number().int().nullable(),
});
export type PlayerSummary = z.infer<typeof PlayerSummary>;

export const PlayerListResponse = z.object({
  data_mode: DataMode,
  players: z.array(PlayerSummary),
});
export type PlayerListResponse = z.infer<typeof PlayerListResponse>;

export const PlayerMatch = z.object({
  match: MatchSummary,
  ref: z.string(),
  role: Role,
  observed_min: z.number(),
  counts: CountStats,
  distance: DistanceStats,
});
export type PlayerMatch = z.infer<typeof PlayerMatch>;

export const PlayerResponse = z.object({
  data_mode: DataMode,
  player: RosterPlayer,
  totals: z.object({
    matches: z.number().int(),
    observed_min: z.number(),
    counts: CountStats.describe("Sums over the matches; null where no match has a value"),
  }),
  matches: z.array(PlayerMatch),
});
export type PlayerResponse = z.infer<typeof PlayerResponse>;

export const ImportResponse = z.object({
  roster: z.object({ team_name: z.string(), players: z.number().int() }).nullable(),
  match: z
    .object({
      match_id: z.string(),
      version: z.number().int(),
      status: z.enum(["created", "updated", "unchanged"]),
    })
    .nullable(),
});

export const ImportEntry = z.object({
  match_id: z.string(),
  date: z.iso.date(),
  synthetic: z.boolean(),
  opponent: z.string(),
  version: z.number().int(),
  imported_at: z.iso.datetime({ offset: true }),
});
export const ImportListResponse = z.object({ imports: z.array(ImportEntry) });
export type ImportListResponse = z.infer<typeof ImportListResponse>;

export const ErrorResponse = z.object({
  error: z.string(),
  issues: z.array(z.object({ path: z.string(), message: z.string() })).optional(),
});
export type ErrorResponse = z.infer<typeof ErrorResponse>;
