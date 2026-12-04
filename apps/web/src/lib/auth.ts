/**
 * Stub authentication for Phase W1: pick a role, get a signed session cookie. Real accounts
 * (and player consent) come later. The site is private by default: without a valid session,
 * pages redirect to the login page and the API answers 401.
 *
 * Works in both the Node.js and the edge runtime (Web Crypto only).
 */
export const SESSION_COOKIE = "saha_session";
export const SESSION_DAYS = 30;

export const ROLES = ["admin", "player"] as const;
export type Role = (typeof ROLES)[number];

export interface Session {
  role: Role;
  /** Expiry, in milliseconds since the epoch. */
  exp: number;
}

const encoder = new TextEncoder();

/** AUTH_SECRET signs the session cookie. Without one, nobody can log in. */
export function authSecret(): string | null {
  const secret = process.env.AUTH_SECRET;
  return secret && secret.length >= 16 ? secret : null;
}

/** The role-picker login only works when explicitly enabled (local development). */
export function stubLoginEnabled(): boolean {
  return process.env.AUTH_STUB === "1" && authSecret() !== null;
}

function toBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text: string): Uint8Array<ArrayBuffer> {
  const binary = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(binary, (c) => c.charCodeAt(0));
}

async function hmacKey(secret: string): Promise<CryptoKey> {
  return crypto.subtle.importKey(
    "raw",
    encoder.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

export async function signSession(session: Session, secret: string): Promise<string> {
  const payload = toBase64Url(encoder.encode(JSON.stringify(session)));
  const signature = await crypto.subtle.sign(
    "HMAC",
    await hmacKey(secret),
    encoder.encode(payload),
  );
  return `${payload}.${toBase64Url(new Uint8Array(signature))}`;
}

export async function verifySession(
  token: string | undefined,
  secret: string,
  now: number = Date.now(),
): Promise<Session | null> {
  if (!token) return null;
  const [payload, signature, extra] = token.split(".");
  if (!payload || !signature || extra !== undefined) return null;
  try {
    const valid = await crypto.subtle.verify(
      "HMAC",
      await hmacKey(secret),
      fromBase64Url(signature),
      encoder.encode(payload),
    );
    if (!valid) return null;
    const session = JSON.parse(
      new TextDecoder().decode(fromBase64Url(payload)),
    ) as Partial<Session>;
    if (!ROLES.includes(session.role as Role) || typeof session.exp !== "number") return null;
    if (session.exp <= now) return null;
    return { role: session.role as Role, exp: session.exp };
  } catch {
    return null;
  }
}

export function newSession(role: Role, now: number = Date.now()): Session {
  return { role, exp: now + SESSION_DAYS * 24 * 60 * 60 * 1000 };
}

/** Only same-site paths are allowed as a post-login destination. */
export function safeNextPath(next: unknown): string {
  return typeof next === "string" && next.startsWith("/") && !next.startsWith("//") ? next : "/";
}
