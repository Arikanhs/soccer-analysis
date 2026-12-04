import { timingSafeEqual } from "node:crypto";

import type { NextRequest } from "next/server";

import { getDb } from "@/db/client";
import { apiError, handle, json } from "@/lib/api";
import { importBundle } from "@/lib/import";

/** True if the request carries `Authorization: Bearer <SAHA_IMPORT_TOKEN>`. */
function authorized(request: NextRequest, token: string): boolean {
  const header = request.headers.get("authorization") ?? "";
  const given = Buffer.from(header.replace(/^Bearer\s+/i, ""));
  const expected = Buffer.from(token);
  return given.length === expected.length && timingSafeEqual(given, expected);
}

/** Used by `saha publish` (Phase W3): roster and/or one match's files, all or nothing. */
export async function POST(request: NextRequest) {
  return handle(async () => {
    const token = process.env.SAHA_IMPORT_TOKEN;
    if (!token || token.length < 16) return apiError(503, "import is not configured");
    if (!authorized(request, token)) return apiError(401, "bad or missing import token");
    let body: unknown;
    try {
      body = await request.json();
    } catch {
      return apiError(400, "body is not valid JSON");
    }
    const result = await importBundle(getDb(), body);
    return json(result, result.match?.status === "created" ? 201 : 200);
  });
}
