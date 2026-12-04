import { describe, expect, it } from "vitest";

import { newSession, safeNextPath, signSession, verifySession } from "@/lib/auth";
import { localePath, splitLocale } from "@/lib/locale-path";

const secret = "test-secret-0123456789abcdef";

describe("session cookie", () => {
  it("round-trips a role", async () => {
    const token = await signSession(newSession("admin"), secret);
    expect((await verifySession(token, secret))?.role).toBe("admin");
  });

  it("rejects tampering, other secrets and expiry", async () => {
    const token = await signSession(newSession("player"), secret);
    const [payload, sig] = token.split(".");
    const forged = btoa(JSON.stringify({ role: "admin", exp: Date.now() + 1e9 })).replace(
      /=+$/,
      "",
    );
    expect(await verifySession(`${forged}.${sig}`, secret)).toBeNull();
    expect(await verifySession(token, "another-secret-0123456789")).toBeNull();
    expect(await verifySession(`${payload}.${sig}.x`, secret)).toBeNull();
    expect(await verifySession(token, secret, Date.now() + 365 * 86400e3)).toBeNull();
    expect(await verifySession(undefined, secret)).toBeNull();
    expect(await verifySession("garbage", secret)).toBeNull();
  });
});

describe("helpers", () => {
  it("only allows same-site paths after login", () => {
    expect(safeNextPath("/matches/x?a=1")).toBe("/matches/x?a=1");
    expect(safeNextPath("//evil.example")).toBe("/");
    expect(safeNextPath("https://evil.example")).toBe("/");
    expect(safeNextPath(null)).toBe("/");
  });

  it("splits the locale off a path", () => {
    expect(splitLocale("/")).toEqual({ locale: "en", path: "/" });
    expect(splitLocale("/matches")).toEqual({ locale: "en", path: "/matches" });
    expect(splitLocale("/tr")).toEqual({ locale: "tr", path: "/" });
    expect(splitLocale("/tr/login")).toEqual({ locale: "tr", path: "/login" });
    expect(splitLocale("/en/login")).toEqual({ locale: "en", path: "/login" });
    expect(splitLocale("/trivia")).toEqual({ locale: "en", path: "/trivia" });
  });

  it("builds paths in each language", () => {
    expect(localePath("en", "/login")).toBe("/login");
    expect(localePath("tr", "/login")).toBe("/tr/login");
    expect(localePath("tr", "/")).toBe("/tr");
  });
});
