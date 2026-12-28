# apps/web

The website and the REST API that the future mobile app will reuse. It is one Next.js app: pages under `src/app/[locale]/`, API route handlers under `src/app/api/v1/`. Features are in the brief, §8; the plan is in §10.

## Run it

```bash
make dev   # from the repo root: Postgres, migrations, demo data, then http://localhost:3030
```

It uses port 3030 because 3000 is often taken by another app. Pick another with `make dev WEB_PORT=3040`.

The site is private. Log in with one of the role buttons (stub login, ADR 0006). The site is in English; Turkish is under `/tr` (the TR button in the header).

While only the synthetic fixture matches are in the database, every page carries a demo banner. Once the first real match is imported, the synthetic ones disappear from the site and the API (ADR 0006), and so do the demo roster's players. `saha publish <match>` (from `ml/`) imports real matches.

Heatmaps are drawn on the server from each match's positions (`HeatCounter` in `src/lib/queries.ts`: cells of about 2 m, the share of time in each); touch maps from the touch events, each linked to its YouTube moment (`src/components/pitch.tsx`).

## Settings (root `.env`)

| Variable | What it does |
|---|---|
| `DATABASE_URL` | Postgres connection string. Locally, the docker compose database |
| `AUTH_SECRET` | Signs the session cookie. At least 16 characters. Without it nobody can log in |
| `AUTH_STUB` | `1` turns on the role-picker login. Local development only; never in production |
| `SAHA_IMPORT_TOKEN` | Bearer token `saha publish` sends to `POST /api/v1/import`. Without it the endpoint answers 503 |
| `TEAM_NAME` | Our team's name on the site. Kept in `.env` because the repo is public; falls back to the roster's `team_name` |

`make setup` creates `.env` from `.env.example`. Replace the `dev-only` values with random ones (`openssl rand -hex 32`).

## API

The OpenAPI 3.1 document is at `/api/v1/openapi.json`. It is generated from the zod schemas in `src/lib/api-schemas.ts`, and the tests check real responses against it.

| Endpoint | Access |
|---|---|
| `GET /api/v1/team`, `/matches`, `/matches/{id}`, `/matches/{id}/events`, `/matches/{id}/stats`, `/matches/{id}/heatmaps`, `/players`, `/players/{id}` | Logged in |
| `GET /api/v1/imports` | Admin |
| `POST /api/v1/import` | `Authorization: Bearer $SAHA_IMPORT_TOKEN` |
| `GET /api/v1/openapi.json` | Anyone |

An import is one transaction. Importing the same documents again changes nothing; changed documents replace the match and bump its version.

## Code

| Path | What's there |
|---|---|
| `src/lib/queries.ts` | Every read. Pages and API handlers both call these functions, so a page never shows data the API doesn't return. A lint rule keeps pages away from the database tables |
| `src/lib/api-schemas.ts` | API response shapes (zod), also the source of the OpenAPI document |
| `src/lib/import.ts` | The import: validation, idempotency, versioning |
| `src/lib/auth.ts`, `src/proxy.ts` | Signed session cookie, roles, and the login redirect |
| `src/db/schema.ts`, `drizzle/` | Drizzle schema and the generated SQL migrations |
| `messages/tr.json`, `messages/en.json` | All UI text. A test checks that both files have the same keys |
| `src/components/ui/` | shadcn components, copied in by the `shadcn` CLI |

After changing `src/db/schema.ts`, run `pnpm db:generate` here to write a new migration, then `make db-migrate`. Don't edit files in `drizzle/` by hand.

## Tests

| Command | What it runs |
|---|---|
| `make test` (root) | Vitest: queries, API handlers, import, auth and OpenAPI against an in-memory Postgres (PGlite); then `tsc` |
| `make e2e` (root) | Playwright on a production build at desktop (1280×800) and phone (Pixel 7) width: login, the Turkish click-through, the English switch, the admin page, the 404 page. Screenshots go to `test-results/screens/` (gitignored) |
