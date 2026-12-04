import { EventsDoc, MatchDoc, PositionsDoc, RosterDoc, StatsDoc } from "./generated/contract";

export * from "./generated/contract";
export * from "./helpers";

/** Validator for each published file, by file name. */
export const documents = {
  "roster.json": RosterDoc,
  "match.json": MatchDoc,
  "events.json": EventsDoc,
  "stats.json": StatsDoc,
  "positions.json": PositionsDoc,
} as const;
