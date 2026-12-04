import { existsSync } from "node:fs";
import path from "node:path";

/** The repo root: the nearest folder above `from` that holds pnpm-workspace.yaml. */
export function repoRoot(from: string = process.cwd()): string {
  let dir = path.resolve(from);
  while (!existsSync(path.join(dir, "pnpm-workspace.yaml"))) {
    const parent = path.dirname(dir);
    if (parent === dir) throw new Error(`no pnpm-workspace.yaml above ${from}`);
    dir = parent;
  }
  return dir;
}

/**
 * The repo keeps one `.env` at its root (`make setup` creates it). Next.js only reads env files
 * from apps/web, so load the root one here. Variables already set in the environment win.
 */
export function loadRootEnv(): void {
  const file = path.join(repoRoot(), ".env");
  if (!existsSync(file)) return;
  const before = { ...process.env };
  process.loadEnvFile(file);
  Object.assign(process.env, before);
}
