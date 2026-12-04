import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { repoRoot } from "./load-env";

/** The synthetic fixture matches in packages/contract/fixtures, as import bodies. */
export function fixtureBundles(): unknown[] {
  const dir = path.join(repoRoot(), "packages/contract/fixtures");
  const read = (...parts: string[]) => JSON.parse(readFileSync(path.join(dir, ...parts), "utf8"));
  const roster = read("roster.json");
  const matchDirs = readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  return matchDirs.map((name, i) => ({
    ...(i === 0 ? { roster } : {}),
    match: read(name, "match.json"),
    events: read(name, "events.json"),
    stats: read(name, "stats.json"),
    positions: read(name, "positions.json"),
  }));
}
