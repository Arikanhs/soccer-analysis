import type { NextRequest } from "next/server";

import { getDb } from "@/db/client";
import { apiError, handle, json, requireApiSession } from "@/lib/api";
import { getPlayer } from "@/lib/queries";

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ playerId: string }> },
) {
  return handle(async () => {
    const auth = await requireApiSession(request);
    if (auth instanceof Response) return auth;
    const { playerId } = await params;
    const player = await getPlayer(getDb(), playerId);
    return player ? json(player) : apiError(404, "player not found");
  });
}
