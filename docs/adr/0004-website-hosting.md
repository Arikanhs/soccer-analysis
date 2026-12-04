# 0004. Website hosting

- Status: Proposed. Confirm in Phase W5, before the first production deploy
- Date: 2026-12-03

## Context

The website shows stats only. It stores no video and runs no ML, and the data is small (the fixture match is about 1.3 MB of JSON). Results arrive from `saha publish` through an authenticated import endpoint. The team is small, the project isn't commercial (§3 Q9), and most people will open the site on their phones.

## Proposal

- **Vercel, Hobby plan**, for the Next.js app. Vercel is made by the Next.js team, deploys from GitHub, and builds a preview for every pull request. The Hobby plan is for non-commercial use, which matches Q9.
- **Neon, free tier**, for Postgres, on major version 17 to match local development (`docker-compose.yml`). It's standard Postgres, so moving away only takes a `pg_dump`.
- Drizzle (ADR 0001) connects with the standard Postgres driver locally and with Neon's serverless driver in production.

## Alternatives

- **Supabase, free tier.** It would also work. It bundles auth and storage that we don't need, and it pauses free projects that sit inactive.
- **A self-hosted VPS.** It costs money and needs upkeep.

## Before deciding

- Check the current free-tier limits: storage, compute and bandwidth.
- Check what backups the free tier includes.
- Check that the Hobby terms still fit.

Any paid plan needs the captain's OK.

## Consequences

Until W5, everything runs locally against the docker compose Postgres. No code should depend on a feature that only Vercel or only Neon has.
