import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  documents,
  EventsDoc,
  MatchDoc,
  mirror,
  normalize,
  SCHEMA_VERSION,
  youtubeMoment,
} from "../src/index";

const fixturesDir = fileURLToPath(new URL("../fixtures/", import.meta.url));
const matchDirs = readdirSync(fixturesDir).filter((name) =>
  statSync(join(fixturesDir, name)).isDirectory(),
);
const readJson = (...parts: string[]): unknown =>
  JSON.parse(readFileSync(join(fixturesDir, ...parts), "utf8"));

function issues(result: { success: boolean; error?: { issues: unknown[] } }): string {
  return result.success ? "" : JSON.stringify(result.error?.issues.slice(0, 3), null, 2);
}

describe("fixtures validate against the generated zod schemas", () => {
  it("has at least one fixture match", () => {
    expect(matchDirs.length).toBeGreaterThan(0);
  });

  it("roster.json", () => {
    const result = documents["roster.json"].safeParse(readJson("roster.json"));
    expect(result.success, issues(result)).toBe(true);
  });

  for (const dir of matchDirs) {
    for (const file of ["match.json", "events.json", "stats.json", "positions.json"] as const) {
      it(`${dir}/${file}`, () => {
        const result = documents[file].safeParse(readJson(dir, file));
        expect(result.success, issues(result)).toBe(true);
      });
    }
  }
});

describe("the schemas are strict", () => {
  const dir = matchDirs[0] ?? "";
  const match = readJson(dir, "match.json") as Record<string, unknown>;
  const events = readJson(dir, "events.json") as { events: Record<string, unknown>[] };

  it("rejects unknown fields", () => {
    expect(MatchDoc.safeParse({ ...match, surprise: 1 }).success).toBe(false);
  });

  it("rejects another schema version", () => {
    expect(SCHEMA_VERSION).toBe("0.1.0");
    expect(MatchDoc.safeParse({ ...match, schema_version: "9.0.0" }).success).toBe(false);
  });

  it("rejects an unknown outcome and a malformed player ref", () => {
    const [first, ...rest] = events.events;
    const bad = (change: Record<string, unknown>) =>
      EventsDoc.safeParse({ ...events, events: [{ ...first, ...change }, ...rest] }).success;
    expect(bad({})).toBe(true);
    expect(bad({ outcome: "banana" })).toBe(false);
    expect(bad({ player: "Ahmet" })).toBe(false);
  });
});

describe("helpers", () => {
  const pitch = { length_m: 50, width_m: 29 };

  it("mirror turns a point around the centre spot", () => {
    expect(mirror({ x: 10, y: 4 }, pitch)).toEqual({ x: 40, y: 25 });
    expect(mirror(mirror({ x: 3, y: 7 }, pitch), pitch)).toEqual({ x: 3, y: 7 });
  });

  it("normalize gives fractions of the pitch", () => {
    expect(normalize({ x: 25, y: 14.5 }, pitch)).toEqual({ x: 0.5, y: 0.5 });
  });

  it("youtubeMoment adds the period offset", () => {
    const match = MatchDoc.parse(readJson(matchDirs[0] ?? "", "match.json"));
    const second = match.periods[1];
    expect(second).toBeDefined();
    expect(youtubeMoment(match, 2, 60)).toEqual({
      videoId: second?.youtube_id,
      seconds: (second?.youtube_offset_s ?? 0) + 60,
    });
    expect(() => youtubeMoment(match, 9, 0)).toThrow();
  });
});
