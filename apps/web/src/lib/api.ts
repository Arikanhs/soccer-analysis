import { NextResponse, type NextRequest } from "next/server";
import { ZodError } from "zod";

import { authSecret, SESSION_COOKIE, verifySession, type Role, type Session } from "./auth";
import { ImportConflict } from "./import";

export function json(data: unknown, status = 200): NextResponse {
  return NextResponse.json(data, { status, headers: { "Cache-Control": "no-store" } });
}

export function apiError(
  status: number,
  error: string,
  issues?: { path: string; message: string }[],
): NextResponse {
  return json(issues ? { error, issues } : { error }, status);
}

/** The caller's session, or a 401/403 response. The API is private, like the pages. */
export async function requireApiSession(
  request: NextRequest,
  role?: Role,
): Promise<Session | NextResponse> {
  const secret = authSecret();
  const session = secret
    ? await verifySession(request.cookies.get(SESSION_COOKIE)?.value, secret)
    : null;
  if (!session) return apiError(401, "not logged in");
  if (role && session.role !== role) return apiError(403, `needs the ${role} role`);
  return session;
}

function zodIssues(err: ZodError) {
  return err.issues.map((i) => ({ path: i.path.join("."), message: i.message }));
}

/** Turns thrown errors into JSON responses: bad input 400, data conflicts 422, the rest 500. */
export async function handle(fn: () => Promise<NextResponse>): Promise<NextResponse> {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof ZodError) return apiError(400, "invalid request", zodIssues(err));
    if (err instanceof ImportConflict) return apiError(422, err.message);
    console.error(err);
    return apiError(500, "internal error");
  }
}
