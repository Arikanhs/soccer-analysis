import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { z } from "zod";

import { GET as getImports } from "@/app/api/v1/imports/route";
import { POST as postImport } from "@/app/api/v1/import/route";
import { GET as getEvents } from "@/app/api/v1/matches/[matchId]/events/route";
import { GET as getMatchRoute } from "@/app/api/v1/matches/[matchId]/route";
import { GET as getStats } from "@/app/api/v1/matches/[matchId]/stats/route";
import { GET as getMatches } from "@/app/api/v1/matches/route";
import { GET as getOpenApi } from "@/app/api/v1/openapi.json/route";
import { GET as getPlayerRoute } from "@/app/api/v1/players/[playerId]/route";
import { GET as getPlayers } from "@/app/api/v1/players/route";
import { GET as getTeamRoute } from "@/app/api/v1/team/route";
import { setTestDb } from "@/db/client";
import * as S from "@/lib/api-schemas";

import { bundles, cookieFor, emptyDb, fixtureDb, params, renamed, request } from "./helpers";

async function body<T extends z.ZodType>(res: Response, schema: T): Promise<z.infer<T>> {
  return schema.parse(await res.json());
}

describe("REST API", () => {
  let player: string;
  let admin: string;
  const match = "fixture-demo-001";

  beforeAll(async () => {
    setTestDb(await fixtureDb());
    player = await cookieFor("player");
    admin = await cookieFor("admin");
  });
  afterAll(() => setTestDb(undefined));

  it("needs a session", async () => {
    const res = await getMatches(request("/api/v1/matches"));
    expect(res.status).toBe(401);
    await body(res, S.ErrorResponse);
    const forged = await getMatches(request("/api/v1/matches", { cookie: "saha_session=abc.def" }));
    expect(forged.status).toBe(401);
  });

  it("returns every read endpoint in its documented shape", async () => {
    const cookie = player;
    await body(await getTeamRoute(request("/api/v1/team", { cookie })), S.TeamResponse);
    const list = await body(
      await getMatches(request("/api/v1/matches", { cookie })),
      S.MatchListResponse,
    );
    expect(list.matches).toHaveLength(bundles().length);
    await body(
      await getMatchRoute(
        request(`/api/v1/matches/${match}`, { cookie }),
        params({ matchId: match }),
      ),
      S.MatchResponse,
    );
    await body(
      await getEvents(
        request(`/api/v1/matches/${match}/events`, { cookie }),
        params({ matchId: match }),
      ),
      S.EventListResponse,
    );
    await body(
      await getStats(
        request(`/api/v1/matches/${match}/stats`, { cookie }),
        params({ matchId: match }),
      ),
      S.StatsResponse,
    );
    await body(await getPlayers(request("/api/v1/players", { cookie })), S.PlayerListResponse);
    await body(
      await getPlayerRoute(
        request("/api/v1/players/pl06", { cookie }),
        params({ playerId: "pl06" }),
      ),
      S.PlayerResponse,
    );
  });

  it("answers 404 for unknown ids", async () => {
    const cookie = player;
    expect(
      (
        await getMatchRoute(
          request("/api/v1/matches/nope", { cookie }),
          params({ matchId: "nope" }),
        )
      ).status,
    ).toBe(404);
    expect(
      (
        await getPlayerRoute(
          request("/api/v1/players/nope", { cookie }),
          params({ playerId: "nope" }),
        )
      ).status,
    ).toBe(404);
  });

  it("filters events and rejects bad filters", async () => {
    const cookie = player;
    const res = await getEvents(
      request(`/api/v1/matches/${match}/events?type=shot,pass&team=opponent`, { cookie }),
      params({ matchId: match }),
    );
    const { events } = await body(res, S.EventListResponse);
    expect(events.length).toBeGreaterThan(0);
    expect(events.every((e) => ["shot", "pass"].includes(e.type) && e.team === "opponent")).toBe(
      true,
    );
    const bad = await getEvents(
      request(`/api/v1/matches/${match}/events?type=goalz`, { cookie }),
      params({ matchId: match }),
    );
    expect(bad.status).toBe(400);
  });

  it("keeps the import list for admins", async () => {
    expect((await getImports(request("/api/v1/imports", { cookie: player }))).status).toBe(403);
    const res = await getImports(request("/api/v1/imports", { cookie: admin }));
    const { imports } = await body(res, S.ImportListResponse);
    expect(imports).toHaveLength(bundles().length);
  });

  it("serves the OpenAPI document without a session", async () => {
    const doc = (await getOpenApi().json()) as { openapi: string };
    expect(doc.openapi).toBe("3.1.0");
  });
});

describe("POST /api/v1/import", () => {
  const token = () => process.env.SAHA_IMPORT_TOKEN!;
  const post = (payload: string, auth?: string) =>
    postImport(
      request("/api/v1/import", {
        method: "POST",
        body: payload,
        headers: { "content-type": "application/json", ...(auth ? { authorization: auth } : {}) },
      }),
    );

  beforeAll(async () => setTestDb(await emptyDb()));
  afterAll(() => setTestDb(undefined));

  it("needs the import token", async () => {
    const payload = JSON.stringify(bundles()[0]);
    expect((await post(payload)).status).toBe(401);
    expect((await post(payload, "Bearer wrong-token-wrong-token")).status).toBe(401);
  });

  it("creates, then reports unchanged", async () => {
    const payload = JSON.stringify(bundles()[0]);
    const created = await post(payload, `Bearer ${token()}`);
    expect(created.status).toBe(201);
    expect((await body(created, S.ImportResponse)).match?.status).toBe("created");
    const again = await post(payload, `Bearer ${token()}`);
    expect(again.status).toBe(200);
    expect((await body(again, S.ImportResponse)).match?.status).toBe("unchanged");
  });

  it("explains invalid documents and data conflicts", async () => {
    expect((await post("{not json", `Bearer ${token()}`)).status).toBe(400);
    const invalid = await post(JSON.stringify({ match: { match_id: "x" } }), `Bearer ${token()}`);
    expect(invalid.status).toBe(400);
    expect((await body(invalid, S.ErrorResponse)).issues?.length).toBeGreaterThan(0);
    const b = renamed(bundles()[1]!, "fixture-demo-009", true);
    b.match.participants.find((p) => p.player_id)!.player_id = "pl99";
    for (const p of b.stats.players) if (p.player_id === "pl99") p.player_id = "pl99";
    const conflict = await post(JSON.stringify(b), `Bearer ${token()}`);
    expect([400, 422]).toContain(conflict.status);
  });

  it("is off when no token is configured", async () => {
    const saved = process.env.SAHA_IMPORT_TOKEN;
    delete process.env.SAHA_IMPORT_TOKEN;
    try {
      expect((await post("{}", "Bearer anything-anything")).status).toBe(503);
    } finally {
      process.env.SAHA_IMPORT_TOKEN = saved;
    }
  });
});
