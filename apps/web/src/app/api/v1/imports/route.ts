import type { NextRequest } from "next/server";

import { getDb } from "@/db/client";
import { handle, json, requireApiSession } from "@/lib/api";
import { listImports } from "@/lib/queries";

/** Admin: every imported match (real and synthetic), with its version. */
export async function GET(request: NextRequest) {
  return handle(async () => {
    const auth = await requireApiSession(request, "admin");
    if (auth instanceof Response) return auth;
    return json(await listImports(getDb()));
  });
}
