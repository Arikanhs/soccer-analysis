import { EventType, Team } from "@saha/contract";
import type { NextRequest } from "next/server";
import { z } from "zod";

import { getDb } from "@/db/client";
import { apiError, handle, json, requireApiSession } from "@/lib/api";
import { getMatchEvents } from "@/lib/queries";

const Query = z.object({
  type: z
    .string()
    .transform((s) => s.split(",").filter(Boolean))
    .pipe(z.array(EventType))
    .optional(),
  team: Team.optional(),
  player: z
    .string()
    .regex(/^(us|opp):[a-z0-9][a-z0-9_-]{0,63}$/)
    .optional(),
});

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ matchId: string }> },
) {
  return handle(async () => {
    const auth = await requireApiSession(request);
    if (auth instanceof Response) return auth;
    const { matchId } = await params;
    const filter = Query.parse(Object.fromEntries(request.nextUrl.searchParams));
    const events = await getMatchEvents(getDb(), matchId, filter);
    return events ? json(events) : apiError(404, "match not found");
  });
}
