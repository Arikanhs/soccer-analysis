/**
 * OpenAPI 3.1 description of the REST API, generated from the zod schemas the handlers use.
 * Served at /api/v1/openapi.json. A test checks that every route file is documented here.
 */
import { SCHEMA_VERSION } from "@saha/contract";
import { z } from "zod";

import * as S from "./api-schemas";
import { ImportBody } from "./import";

function jsonSchema(schema: z.ZodType): Record<string, unknown> {
  const out = z.toJSONSchema(schema, { unrepresentable: "any", io: "output" }) as Record<
    string,
    unknown
  >;
  delete out.$schema; // each schema sits inside the OpenAPI document, which sets the dialect
  return out;
}

const ref = (name: string) => ({ $ref: `#/components/schemas/${name}` });

function ok(name: string, description = "OK") {
  return { description, content: { "application/json": { schema: ref(name) } } };
}

const errors = {
  "401": { ...ok("ErrorResponse"), description: "Not logged in" },
};
const notFound = { "404": { ...ok("ErrorResponse"), description: "Not found" } };

const pathParam = (name: string, description: string) => ({
  name,
  in: "path",
  required: true,
  description,
  schema: { type: "string" },
});

const matchId = pathParam("matchId", "Match id, e.g. 2026-12-02");

export function openApiDocument() {
  const schemas = {
    TeamResponse: S.TeamResponse,
    MatchListResponse: S.MatchListResponse,
    MatchResponse: S.MatchResponse,
    EventListResponse: S.EventListResponse,
    StatsResponse: S.StatsResponse,
    MatchHeatmapsResponse: S.MatchHeatmapsResponse,
    PlayerListResponse: S.PlayerListResponse,
    PlayerResponse: S.PlayerResponse,
    ImportListResponse: S.ImportListResponse,
    ImportBody,
    ImportResponse: S.ImportResponse,
    ErrorResponse: S.ErrorResponse,
  };
  return {
    openapi: "3.1.0",
    info: {
      title: "Saha API",
      version: "1",
      description:
        "Read-only stats for the website (and later the mobile app), plus the import endpoint " +
        `that \`saha publish\` uses. Contract documents follow schema_version ${SCHEMA_VERSION}; ` +
        "see docs/data-contract.md. Synthetic (demo) and real matches are never mixed.",
    },
    servers: [{ url: "/api/v1" }],
    security: [{ session: [] }],
    paths: {
      "/team": {
        get: {
          summary: "Our team: name, record, latest match",
          responses: { "200": ok("TeamResponse"), ...errors },
        },
      },
      "/matches": {
        get: {
          summary: "Matches, newest first",
          responses: { "200": ok("MatchListResponse"), ...errors },
        },
      },
      "/matches/{matchId}": {
        get: {
          summary: "One match: match.json, lineup and event counts",
          parameters: [matchId],
          responses: { "200": ok("MatchResponse"), ...errors, ...notFound },
        },
      },
      "/matches/{matchId}/events": {
        get: {
          summary: "A match's events, in order, optionally filtered",
          parameters: [
            matchId,
            {
              name: "type",
              in: "query",
              description: "Comma-separated event types, e.g. pass,shot",
              schema: { type: "string" },
            },
            { name: "team", in: "query", schema: { type: "string", enum: ["us", "opponent"] } },
            {
              name: "player",
              in: "query",
              description: "Participant ref, e.g. us:pl06 or opp:4",
              schema: { type: "string" },
            },
          ],
          responses: {
            "200": ok("EventListResponse"),
            "400": ok("ErrorResponse", "Bad filter"),
            ...errors,
            ...notFound,
          },
        },
      },
      "/matches/{matchId}/stats": {
        get: {
          summary: "A match's stats.json as published",
          parameters: [matchId],
          responses: { "200": ok("StatsResponse"), ...errors, ...notFound },
        },
      },
      "/matches/{matchId}/heatmaps": {
        get: {
          summary: "Where our players and the ball were: a grid of time shares per player",
          parameters: [matchId],
          responses: { "200": ok("MatchHeatmapsResponse"), ...errors, ...notFound },
        },
      },
      "/players": {
        get: {
          summary: "The roster, with matches played and goals",
          responses: { "200": ok("PlayerListResponse"), ...errors },
        },
      },
      "/players/{playerId}": {
        get: {
          summary: "One player: totals, match-by-match stats, heatmap and touches",
          parameters: [pathParam("playerId", "Roster id, e.g. pl06")],
          responses: { "200": ok("PlayerResponse"), ...errors, ...notFound },
        },
      },
      "/imports": {
        get: {
          summary: "Admin: every imported match with its version",
          responses: {
            "200": ok("ImportListResponse"),
            ...errors,
            "403": ok("ErrorResponse", "Not an admin"),
          },
        },
      },
      "/import": {
        post: {
          summary: "Import roster.json and/or one match's files (used by saha publish)",
          description:
            "One transaction: nothing is written if any check fails. Importing the same files " +
            "again changes nothing (status unchanged); changed files replace the match and bump its version.",
          security: [{ importToken: [] }],
          requestBody: {
            required: true,
            content: { "application/json": { schema: ref("ImportBody") } },
          },
          responses: {
            "200": ok("ImportResponse", "Updated or unchanged"),
            "201": ok("ImportResponse", "Match created"),
            "400": ok("ErrorResponse", "Invalid documents"),
            "401": ok("ErrorResponse", "Bad or missing token"),
            "422": ok(
              "ErrorResponse",
              "Documents conflict with stored data, e.g. an unknown player_id",
            ),
            "503": ok("ErrorResponse", "Import not configured on this server"),
          },
        },
      },
      "/openapi.json": {
        get: {
          summary: "This document",
          security: [],
          responses: { "200": { description: "OpenAPI 3.1 document" } },
        },
      },
    },
    components: {
      securitySchemes: {
        session: {
          type: "apiKey",
          in: "cookie",
          name: "saha_session",
          description: "Website session",
        },
        importToken: { type: "http", scheme: "bearer", description: "SAHA_IMPORT_TOKEN" },
      },
      schemas: Object.fromEntries(Object.entries(schemas).map(([k, v]) => [k, jsonSchema(v)])),
    },
  };
}
