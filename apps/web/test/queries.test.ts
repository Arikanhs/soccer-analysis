import type { MatchEvent, PitchGeometry, PositionsDoc } from "@saha/contract";
import { beforeAll, describe, expect, it } from "vitest";

import type { Db } from "@/db/client";
import { players } from "@/db/schema";
import { importBundle } from "@/lib/import";
import {
  dataMode,
  getMatch,
  getMatchEvents,
  getMatchHeatmaps,
  getPlayer,
  HeatCounter,
  getTeam,
  listMatches,
  listPlayers,
  sumCounts,
} from "@/lib/queries";

import { bundles, fixtureDb, renamed } from "./helpers";

describe("queries on the fixture matches", () => {
  let db: Db;
  beforeAll(async () => {
    db = await fixtureDb();
  });

  it("lists matches newest first, in demo mode", async () => {
    const res = await listMatches(db);
    expect(res.data_mode).toBe("demo");
    const dates = res.matches.map((m) => m.date);
    expect(dates).toEqual([...dates].sort().reverse());
    for (const m of res.matches) {
      const b = bundles().find((x) => x.match.match_id === m.match_id)!;
      const score = b.match.score as { us: number; opponent: number };
      expect(m.score.us).toBe(score.us);
      expect(m.result).toBe(
        score.us > score.opponent ? "win" : score.us < score.opponent ? "loss" : "draw",
      );
    }
  });

  it("sums the team record from the scores", async () => {
    const res = await getTeam(db);
    const scores = bundles().map((b) => b.match.score as { us: number; opponent: number });
    expect(res.record.played).toBe(scores.length);
    expect(res.record.goals_for).toBe(scores.reduce((n, s) => n + s.us, 0));
    expect(res.record.goals_against).toBe(scores.reduce((n, s) => n + s.opponent, 0));
    expect(res.record.won + res.record.drawn + res.record.lost).toBe(scores.length);
    expect(res.name).toBe(bundles()[0]!.roster!.team_name);
    expect((await getTeam(db, "Site Name")).name).toBe("Site Name");
  });

  it("returns a match with its lineup and event counts", async () => {
    const b = bundles()[0]!;
    const res = (await getMatch(db, b.match.match_id))!;
    expect(res.lineup.map((p) => p.ref)).toEqual(b.match.participants.map((p) => p.ref));
    expect(res.lineup.find((p) => p.team === "us")?.display_name).toBeTruthy();
    const total = res.event_counts.reduce((n, c) => n + c.us + c.opponent, 0);
    expect(total).toBe(b.events.events.length);
    expect(await getMatch(db, "no-such-match")).toBeNull();
  });

  it("filters events by type, team and player", async () => {
    const b = bundles()[0]!;
    const shots = (await getMatchEvents(db, b.match.match_id, { type: ["shot"], team: "us" }))!;
    const expected = b.events.events.filter((e) => e.type === "shot" && e.team === "us");
    expect(shots.events.map((e) => e.id)).toEqual(expected.map((e) => e.id));
    const ref = "us:pl06";
    const mine = (await getMatchEvents(db, b.match.match_id, { player: ref }))!;
    expect(mine.events.every((e) => e.player === ref)).toBe(true);
  });

  it("totals a player's counts over the matches they played", async () => {
    const id = "pl06";
    const res = (await getPlayer(db, id))!;
    const rows = bundles().flatMap((b) => b.stats.players.filter((p) => p.player_id === id));
    expect(res.totals.matches).toBe(rows.length);
    expect(res.totals.counts.passes).toBe(rows.reduce((n, r) => n + (r.counts.passes ?? 0), 0));
    expect(res.matches).toHaveLength(rows.length);
    expect(await getPlayer(db, "nobody")).toBeNull();
  });

  it("maps where each of our players and the ball were", async () => {
    const b = bundles()[0]!;
    const res = (await getMatchHeatmaps(db, b.match.match_id))!;
    const sum = (cells: number[]) => cells.reduce((n, v) => n + v, 0);
    expect(res.team).not.toBeNull();
    expect(res.ball).not.toBeNull();
    expect(sum(res.team!.cells)).toBeCloseTo(1, 3);
    expect(res.team!.cells).toHaveLength(res.team!.cols * res.team!.rows);
    expect(res.players.length).toBeGreaterThan(0);
    for (const p of res.players) {
      expect(p.ref.startsWith("us:")).toBe(true);
      expect(sum(p.grid.cells)).toBeCloseTo(1, 3);
      const theirs = (b.events.events as unknown as MatchEvent[]).filter(
        (e) => e.type === "touch" && e.player === p.ref && e.x !== null && e.y !== null,
      );
      expect(p.touches).toHaveLength(theirs.length);
      expect(p.touches.every((tp) => tp.match_id === b.match.match_id)).toBe(true);
    }
    expect(res.players.some((p) => p.touches.length > 0)).toBe(true);
    const seconds = res.players.map((p) => p.grid.seconds);
    expect(seconds).toEqual([...seconds].sort((x, y) => y - x));
    expect(await getMatchHeatmaps(db, "no-such-match")).toBeNull();
  });

  it("gives a player's heatmap over their matches and every touch credited to them", async () => {
    const id = bundles()[0]!.stats.players.find((p) => p.player_id)!.player_id!;
    const res = (await getPlayer(db, id))!;
    expect(res.pitch).not.toBeNull();
    expect(res.heatmap!.cells.reduce((n, v) => n + v, 0)).toBeCloseTo(1, 3);
    const touches = bundles().flatMap((b) => {
      const ref = b.stats.players.find((p) => p.player_id === id)?.ref;
      return b.events.events.filter((e) => e.type === "touch" && ref && e.player === ref);
    });
    expect(res.touches).toHaveLength(touches.length);
    for (const m of res.matches) {
      expect(m.heatmap!.cells.reduce((n, v) => n + v, 0)).toBeCloseTo(1, 3);
    }
    const perMatch = res.matches.reduce((n, m) => n + m.heatmap!.seconds, 0);
    expect(Math.abs(perMatch - res.heatmap!.seconds)).toBeLessThanOrEqual(res.matches.length);
  });

  it("bins positions by where they are on the pitch, weighted by time", () => {
    const pitch = bundles()[0]!.match.pitch as PitchGeometry;
    const heat = new HeatCounter(pitch, 2, 1);
    const doc = {
      schema_version: "0.1.0",
      match_id: "m",
      fps: 2,
      periods: [
        {
          period: 1,
          t0: 0,
          n_samples: 3,
          tracks: [
            { ref: "us:a", start: 0, x: [1, null, pitch.length_m - 1], y: [1, null, 1] },
            { ref: "us:b", start: 0, x: [1], y: [1] },
          ],
        },
      ],
    } as PositionsDoc;
    const grid = heat.add(doc, new Set(["us:a"])).grid()!;
    expect(grid.cells).toEqual([0.5, 0.5]);
    expect(grid.seconds).toBe(1);
  });

  it("counts matches and goals for every roster player", async () => {
    const res = await listPlayers(db);
    expect(res.players).toHaveLength(bundles()[0]!.roster!.players.length);
    for (const p of res.players) {
      const rows = bundles().flatMap((b) =>
        b.stats.players.filter((s) => s.player_id === p.player_id),
      );
      expect(p.matches_played).toBe(rows.length);
    }
  });
});

describe("data mode", () => {
  it("hides synthetic matches once a real one exists", async () => {
    const db = await fixtureDb();
    const real = renamed(bundles()[0]!, "2026-12-02", false);
    await importBundle(db, real);
    expect(await dataMode(db)).toBe("real");
    const list = await listMatches(db);
    expect(list.matches.map((m) => m.match_id)).toEqual(["2026-12-02"]);
    expect(await getMatch(db, "fixture-demo-001")).toBeNull();
    const player = (await getPlayer(db, "pl06"))!;
    expect(player.matches.map((m) => m.match.match_id)).toEqual(["2026-12-02"]);
    expect((await getTeam(db)).record.played).toBe(1);
    // the demo roster's players are hidden unless they played a real match; a real roster
    // player who hasn't played yet isn't
    const extra = { positions: [] as string[], active: true, shirtNumber: null };
    await db.insert(players).values([
      { playerId: "demo-bench", displayName: "Demo Bench", synthetic: true, ...extra },
      { playerId: "bench", displayName: "On The Bench", ...extra },
    ]);
    const listed = (await listPlayers(db)).players.map((p) => p.player_id);
    expect(listed).not.toContain("demo-bench");
    expect(listed).toContain("bench");
    expect(listed).toContain("pl06");
  });
});

describe("sumCounts", () => {
  it("sums what was measured and keeps unmeasured counts null", () => {
    const zero = {
      touches: 1,
      passes: 2,
      passes_completed: 1,
      shots: null,
      shots_on_target: null,
      goals: 0,
      dribbles: 1,
      dribbles_won: 0,
      tackles: 0,
      tackles_won: 0,
      dribbled_past: 0,
      saves: null,
    };
    const more = { ...zero, shots: 3, goals: 1 };
    const sum = sumCounts([zero, more]);
    expect(sum.passes).toBe(4);
    expect(sum.shots).toBe(3);
    expect(sum.goals).toBe(1);
    expect(sum.saves).toBeNull();
    expect(sumCounts([]).goals).toBeNull();
  });
});
