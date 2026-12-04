# 0006. Web data access, demo data and the auth stub

- Status: Accepted
- Date: 2026-12-03

## Context

The brief (§7) is API-first: website pages read through a documented REST API, so the future Expo app can reuse it unchanged. In W1 the pages and the API live in the same Next.js app, on the same server.

Pages could get their data in three ways:

1. **Fetch our own API over HTTP from server components.** This follows the brief word for word. It adds a network hop to every page, needs an absolute URL for the server to call itself, and has to forward the visitor's cookie. Each request is authenticated twice, and tests need a running server.
2. **Pages and API handlers call the same query functions.** One function per read, typed by the API's response schema.
3. **Pages query the tables directly.** Fast to write, but pages and API drift apart. A page can then show something the mobile app can't get.

W1 also has to settle three smaller questions:

- what the site shows before any real match is published;
- who can see it before real accounts exist;
- where the team's name comes from, given that the repository is public.

## Decision

**Shared query layer (option 2).**

- `apps/web/src/lib/queries.ts` holds every read. Each function returns a response shape from `lib/api-schemas.ts` (zod).
- The same zod schemas generate the OpenAPI document at `/api/v1/openapi.json`. Tests check real responses against them.
- Route handlers are thin: check the session, parse the parameters, call a query and return JSON.
- Pages call the same functions.
- An ESLint rule (`no-restricted-imports` in `eslint.config.mjs`) stops pages and components from importing the database schema, the driver or the import code.

So everything a page shows, the API also returns, and the mobile app can show it too. The brief's goal holds without the HTTP hop.

**Demo data mode.**

- The three synthetic fixture matches are seeded so that the site has something to show. They are shown only while no real match exists, and every page then carries a banner saying so.
- Once the first real match is imported, every query hides the synthetic ones. Real and made-up numbers are never mixed in a list, a total or a player profile. The API reports which mode it is in (`data_mode`).
- The synthetic matches stay in the database. The admin's import list still shows them.

**Auth stub.** The site is private by default (§8).

- **Session:** a signed cookie (HMAC-SHA256, `AUTH_SECRET`) holding a role (`admin` or `player`) and an expiry of 30 days.
- **Access:** without a valid session, pages redirect to the login page and the API answers 401. Admin endpoints and pages need the `admin` role.
- **Logging in:** while real accounts don't exist, the login page offers one button per role. It works only when `AUTH_STUB=1`.
- **`saha publish`:** it is a script, not a person. It sends a bearer token (`SAHA_IMPORT_TOKEN`) to `POST /api/v1/import`. Without a configured token the endpoint answers 503.

**Team name.** The name comes from the `TEAM_NAME` setting in `.env`, falling back to the roster's `team_name`. The real name stays out of the public repository.

**Imports.**

- One import is one database transaction.
- Importing the same documents again changes nothing: a sha256 hash of the content decides.
- Changed documents replace the match whole and bump its version.
- A `player_id` that isn't in the roster is rejected with 422.

## Consequences

- Pages render in one database round trip per query. There is no self-call and no extra auth step.
- Unit tests run the queries and handlers against an in-memory Postgres (PGlite) without starting a server.
- A page that needs new data needs a new query function. For the mobile app to get the same data, the query must also be exposed as an endpoint. A test checks that every route file appears in the OpenAPI document, but nothing checks that every query has a route. The pull request review has to catch that.
- **Before the first deploy (W5), real accounts must replace the stub.** Production must not set `AUTH_STUB`. Consent flags and data deletion also come in W5 (§10).
- Revisit if the mobile app needs responses shaped differently from what the pages use. The likely fix is extra endpoints over the same queries, not a second data layer.
