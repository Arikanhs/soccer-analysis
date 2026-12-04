import createMiddleware from "next-intl/middleware";
import { NextResponse, type NextRequest } from "next/server";

import { routing } from "./i18n/routing";
import { authSecret, SESSION_COOKIE, verifySession } from "./lib/auth";
import { splitLocale } from "./lib/locale-path";

const intl = createMiddleware(routing);

/** Private by default: every page except the login page needs a valid session. */
export default async function proxy(request: NextRequest) {
  const { locale, path } = splitLocale(request.nextUrl.pathname);
  if (path !== "/login") {
    const secret = authSecret();
    const token = request.cookies.get(SESSION_COOKIE)?.value;
    const session = secret ? await verifySession(token, secret) : null;
    if (!session) {
      const url = request.nextUrl.clone();
      url.pathname = locale === "en" ? "/en/login" : "/login";
      url.search = path === "/" ? "" : `?next=${encodeURIComponent(path + request.nextUrl.search)}`;
      return NextResponse.redirect(url);
    }
  }
  return intl(request);
}

export const config = {
  // Pages only: the API checks its own auth, and static files are public.
  matcher: "/((?!api|_next|_vercel|.*\\..*).*)",
};
