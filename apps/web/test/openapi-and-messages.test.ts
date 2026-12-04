import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";

import { EventType, PlayingPosition } from "@saha/contract";
import { describe, expect, it } from "vitest";

import { openApiDocument } from "@/lib/openapi";

const apiDir = path.resolve(import.meta.dirname, "../src/app/api/v1");

function routeFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) return routeFiles(full);
    return name === "route.ts" ? [full] : [];
  });
}

describe("OpenAPI document", () => {
  const doc = openApiDocument();

  it("documents every route and method", () => {
    for (const file of routeFiles(apiDir)) {
      const route = "/" + path.relative(apiDir, path.dirname(file)).replace(/\[(\w+)\]/g, "{$1}");
      const methods = [
        ...readFileSync(file, "utf8").matchAll(
          /export (?:async )?function (GET|POST|PUT|PATCH|DELETE)/g,
        ),
      ].map((m) => m[1]!.toLowerCase());
      const documented = doc.paths[route as keyof typeof doc.paths] as
        Record<string, unknown> | undefined;
      expect(documented, `${route} is not documented`).toBeDefined();
      for (const method of methods)
        expect(documented?.[method], `${method} ${route}`).toBeDefined();
    }
  });

  it("only references schemas it defines", () => {
    const refs = [...JSON.stringify(doc).matchAll(/#\/components\/schemas\/(\w+)/g)].map(
      (m) => m[1]!,
    );
    for (const name of refs) expect(doc.components.schemas).toHaveProperty(name);
  });
});

describe("messages", () => {
  const load = (l: string) =>
    JSON.parse(readFileSync(path.resolve(import.meta.dirname, `../messages/${l}.json`), "utf8"));
  const keys = (obj: Record<string, unknown>, prefix = ""): string[] =>
    Object.entries(obj).flatMap(([k, v]) =>
      v && typeof v === "object"
        ? keys(v as Record<string, unknown>, `${prefix}${k}.`)
        : [`${prefix}${k}`],
    );

  it("has the same keys in Turkish and English", () => {
    expect(keys(load("tr")).sort()).toEqual(keys(load("en")).sort());
  });

  it("names every event type and position in the contract", () => {
    for (const l of ["tr", "en"]) {
      const m = load(l);
      expect(Object.keys(m.eventType).sort()).toEqual([...EventType.options].sort());
      expect(Object.keys(m.positions).sort()).toEqual([...PlayingPosition.options].sort());
    }
  });
});
