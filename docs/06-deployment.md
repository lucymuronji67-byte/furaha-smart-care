# Deployment guide

This guide separates a local evaluation from a network-facing clinic deployment.
Do not use real patient information until the clinic has completed its privacy,
consent, security and clinical-governance review.

## 1. Choose the deployment target

| Target | Database | Intended use |
|---|---|---|
| Windows/macOS/Linux laptop | Local SQLite | Development, demonstration and controlled single-machine evaluation |
| Linux server with Docker Compose | SQLite on a persistent volume | Small clinic deployment behind Caddy HTTPS |
| Vercel | Managed PostgreSQL | Serverless deployment; SQLite on the Vercel filesystem is not durable |

The Docker Compose stack runs the app, Caddy and a scheduled SQLite backup service.
The app is bound to `127.0.0.1:8000`; only the reverse proxy should expose it.

## 2. Local development

Requirements: Python 3.11 or newer.

### Windows PowerShell

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest
python -m compileall -q app otsupport scripts
python -m pytest -q
python -m uvicorn app.main:app --reload --port 8000
```

If PowerShell blocks activation, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### macOS or Linux

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest
python -m compileall -q app otsupport scripts
python -m pytest -q
python -m uvicorn app.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000>. Use synthetic/demo data for development. Never
commit `.env`, database files, model outputs containing sensitive data, raw
clinic exports, pseudonym salts or re-identification maps.

## 3. First administrator and accounts

There are deliberately no shipped default credentials. In the current repository
version, the first account can be created through the application setup flow or
the administrator CLI:

```bash
python -m otsupport.admin user create --username clinic-admin --role admin
python -m otsupport.admin user list
```

Use a unique, strong password and store it in an approved password manager. Do not
put credentials in source code, issue comments, screenshots or commit messages.
After the first account is created, sign-in is enforced. Roles are `admin`,
`therapist` and `viewer`; viewers are read-only.

The GitHub default branch currently contains the PBKDF2 password and signed-cookie
authentication implementation. The newer email sign-in and email-reset changes
being developed locally are not yet part of this deployment guide or the default
branch. Do not assume email delivery or password-reset routes are available until
that implementation has been reconciled, tested and merged.

## 4. Docker Compose clinic deployment

Use a Linux host with Docker Engine and the Docker Compose plugin. Configure a
real DNS name that points to the host before expecting Caddy to obtain a publicly
trusted certificate.

1. Clone the private repository onto the server using an approved GitHub access
   method.
2. Review `deploy/Caddyfile` and replace the example hostname with the clinic's
   actual hostname.
3. Create the required persistent directories and protect them from other users.
4. Set the timezone in `.env` (for example `TZ=Africa/Nairobi`).
5. Start and inspect the services:

```bash
cp .env.example .env
# Edit .env and deploy/Caddyfile for the actual environment.
mkdir -p data models reports
chmod 700 data
docker compose config
docker compose up -d --build
docker compose ps
docker compose logs --tail=100 app proxy
```

The app is intentionally published only on loopback. Keep ports 8000 and the
database files inaccessible from the public network. Allow inbound HTTP/HTTPS
needed by Caddy, and use a host firewall. Confirm the proxy hostname and TLS
certificate before staff sign in.

### Backups and restore

The Compose stack runs a scheduled backup using the application's SQLite backup
command. Check backup output and retention regularly:

```bash
docker compose exec backup python -m otsupport.admin backup --keep 14
docker compose logs --tail=100 backup
```

A backup is not proven until a restore has been rehearsed. Schedule encrypted,
off-host copies according to the clinic's recovery policy; restrict access to
backups because they contain clinical records. Record the recovery point and
recovery time objectives and test them with a non-production copy.

## 5. Vercel deployment

Vercel functions have an ephemeral local filesystem. Configure a managed
PostgreSQL database and provide its connection string as `DATABASE_URL` or
`POSTGRES_URL`; do not use `data/live.sqlite3` as the production database.

Set the following in the Vercel project's Environment Variables for the relevant
environments:

| Variable | Requirement |
|---|---|
| `DATABASE_URL` or `POSTGRES_URL` | Required managed PostgreSQL connection string |
| `OTSUPPORT_SESSION_SECRET` | Required stable random secret, at least 32 bytes |
| `OTSUPPORT_INITIAL_ADMIN_USERNAME` | Required for first administrator bootstrap |
| `OTSUPPORT_INITIAL_ADMIN_PASSWORD` | Required for first administrator bootstrap; use a strong unique value |
| `OTSUPPORT_MASTER_DATA_URL` | Private HTTPS location for the master CSV, when used |
| `OTSUPPORT_ANALYSIS_DATA_URL` | Private HTTPS location for the analysis Parquet, when used |
| `OTSUPPORT_DATA_TOKEN` | Optional bearer token for the private data URLs |
| `OTSUPPORT_QUALITY_REPORT_URL` | Optional private HTTPS quality-report location |

Keep the master CSV, analysis Parquet and quality report in private object storage.
Do not commit them to Git. After the first successful bootstrap, remove the
initial-admin password variable from the deployment environment. Keep the session
secret stable across deployments; rotating it invalidates existing sessions.

Set the Vercel project root directory to the repository root. Review the function
configuration in `vercel.json`, then deploy a Preview first. Verify health,
database connectivity, sign-in, role enforcement and logs before promoting to
Production.

## 6. Data protection and clinical safeguards

- Obtain the required consent for secondary data use and algorithmic decision
  support separately from consent for photographs.
- Use de-identified or synthetic data for development, demos and test runs.
- Keep the re-identification map and pseudonym salt separate from modelling data.
- Restrict administrator access and review account activity.
- Use HTTPS for every network-facing deployment.
- Test backup restoration and the child-erasure workflow.
- Do not treat model output as a diagnosis or as a basis to deny or delay care.
- A qualified occupational therapist must review decisions; the current model
  outputs and triage rules have not been clinically validated.

## 7. Release verification checklist

Before every release:

```bash
python -m compileall -q app otsupport scripts
python -m pytest -q
docker compose config
```

Also verify manually in a staging environment:

- Health endpoint responds successfully.
- Login, logout, session expiry and role permissions behave as expected.
- A viewer cannot perform write operations.
- API-key and caregiver-token boundaries behave as documented.
- Consent gaps are visible and audit events are recorded.
- Backup creation and restore have been tested.
- No secrets, live databases, raw exports or re-identification files are in the
  commit.

The GitHub Actions workflow runs compilation and the test suite for pushes and
pull requests. A green CI run is necessary but does not replace staging checks,
security review, restore testing or clinical validation.
