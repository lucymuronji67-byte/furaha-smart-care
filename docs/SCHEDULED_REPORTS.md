# Scheduled aggregate reports and quality monitoring

The application exposes an authenticated Vercel Cron endpoint:

- Path: `/api/cron/analytics`
- Schedule: daily at 06:00 UTC (09:00 Africa/Nairobi)
- Authentication: `Authorization: Bearer <CRON_SECRET>`

## Required deployment configuration

1. In the Vercel project connected to this repository, open **Settings → Environment Variables**.
2. Add `CRON_SECRET` for the **Production** environment. Use a long, randomly generated secret; do not commit it to Git.
3. Redeploy the production branch after adding the variable.
4. Confirm the Vercel deployment includes the cron entry from `vercel.json`.

Vercel supplies the bearer authorization header to configured cron invocations when `CRON_SECRET` is set. The endpoint returns 503 if the secret is missing and 401 for an invalid header.

## What the daily task does

- Generates any due weekly/monthly allow-listed aggregate report schedules.
- Stores generated report payloads in the application database.
- Records an aggregate-only data-quality snapshot.
- Does not email reports. The stored report payload is not currently exposed as a downloadable scheduled-artifact endpoint; use the existing authenticated CSV/PDF export endpoints for downloads.

Administrators create schedules through `POST /api/analytics/schedules`, list them through `GET /api/analytics/schedules`, and review quality snapshots through `GET /api/analytics/quality/history`.

## Deployment note

Vercel Cron executes only on a production deployment. Preview deployments and local development do not run this schedule automatically. If the project is on a Vercel plan with cron frequency restrictions, adjust the schedule to a frequency permitted by that plan.
