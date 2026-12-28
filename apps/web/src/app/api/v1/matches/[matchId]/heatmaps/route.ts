import type { NextRequest } from "next/server";

import { getDb } from "@/db/client";
import { apiError, handle, json, requireApiSession } from "@/lib/api";
import { getMatchHeatmaps } from "@/lib/queries";

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ matchId: string }> },
) {
  return handle(async () => {
    const auth = await requireApiSession(request);
    if (auth instanceof Response) return auth;
    const { matchId } = await params;
    const heat = await getMatchHeatmaps(getDb(), matchId);
    return heat ? json(heat) : apiError(404, "match not found");
  });
}
