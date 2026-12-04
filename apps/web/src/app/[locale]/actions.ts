"use server";

import { getLocale } from "next-intl/server";
import { cookies } from "next/headers";

import { redirect } from "@/i18n/navigation";
import {
  authSecret,
  newSession,
  ROLES,
  safeNextPath,
  SESSION_COOKIE,
  SESSION_DAYS,
  signSession,
  stubLoginEnabled,
  type Role,
} from "@/lib/auth";

/** Stub login: the chosen role becomes a signed session cookie. */
export async function login(formData: FormData): Promise<void> {
  const locale = await getLocale();
  const role = formData.get("role");
  const secret = authSecret();
  if (!stubLoginEnabled() || !secret || !ROLES.includes(role as Role)) {
    return redirect({ href: "/login", locale });
  }
  const token = await signSession(newSession(role as Role), secret);
  (await cookies()).set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: SESSION_DAYS * 24 * 60 * 60,
  });
  return redirect({ href: safeNextPath(formData.get("next")), locale });
}

export async function logout(): Promise<void> {
  (await cookies()).delete(SESSION_COOKIE);
  return redirect({ href: "/login", locale: await getLocale() });
}
