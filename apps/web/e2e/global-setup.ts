import { execFileSync } from "node:child_process";

/** Migrate and seed the local database before the browser tests (both are idempotent). */
export default function globalSetup() {
  for (const script of ["db:migrate", "db:seed"]) {
    execFileSync("pnpm", [script], { stdio: "inherit" });
  }
}
