import js from "@eslint/js";
import nextPlugin from "@next/eslint-plugin-next";
import { defineConfig, globalIgnores } from "eslint/config";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

export default defineConfig([
  globalIgnores(["**/node_modules/", "**/generated/", "**/.next/", "ml/", "data/", "models/"]),
  js.configs.recommended,
  tseslint.configs.recommended,
  {
    files: ["apps/web/**/*.{ts,tsx}"],
    extends: [nextPlugin.configs["core-web-vitals"], reactHooks.configs.flat.recommended],
    settings: { next: { rootDir: "apps/web/" } },
  },
  {
    // ADR 0006: pages read only through lib/queries.ts, the same functions behind the REST API.
    files: ["apps/web/src/app/\\[locale\\]/**/*.{ts,tsx}", "apps/web/src/components/**/*.{ts,tsx}"],
    rules: {
      "no-restricted-imports": [
        "error",
        {
          paths: [
            { name: "drizzle-orm", message: "Pages read through @/lib/queries (ADR 0006)." },
            { name: "postgres", message: "Pages read through @/lib/queries (ADR 0006)." },
            { name: "@/db/schema", message: "Pages read through @/lib/queries (ADR 0006)." },
            { name: "@/lib/import", message: "Only the import API route writes data." },
          ],
        },
      ],
    },
  },
]);
