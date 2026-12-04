import type { NextRequest } from "next/server";

import { getDb } from "@/db/client";
import { handle, json, requireApiSession } from "@/lib/api";
import { listPlayers } from "@/lib/queries";

export async function GET(request: NextRequest) {
  return handle(async () => {
    const auth = await requireApiSession(request);
    if (auth instanceof Response) return auth;
    return json(await listPlayers(getDb()));
  });
}
