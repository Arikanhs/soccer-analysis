import { cookies } from "next/headers";

import { authSecret, SESSION_COOKIE, verifySession, type Session } from "./auth";

/** The current visitor's session in a server component or server action, if any. */
export async function getSession(): Promise<Session | null> {
  const secret = authSecret();
  if (!secret) return null;
  const store = await cookies();
  return verifySession(store.get(SESSION_COOKIE)?.value, secret);
}
