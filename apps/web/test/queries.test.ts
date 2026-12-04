import { beforeAll, describe, expect, it } from "vitest";

import type { Db } from "@/db/client";
import { importBundle } from "@/lib/import";
import {
  dataMode,
  getMatch,
  getMatchEvents,
  getPlayer,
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
