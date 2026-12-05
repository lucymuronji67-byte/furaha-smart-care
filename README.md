# OT Support

An AI-assisted system for paediatric occupational therapy: it estimates a child's
support needs from an assessment, flags families at risk of dropping out of care,
and collects the daily activity data that makes trajectory modelling possible.

Built dataset-agnostically. Furaha's 2022-2026 export is the first adapter and the
reference case study, not a hardcoded assumption.


## Project navigation

- [Local setup and first run](SETUP.md)
- [Deployment guide](docs/06-deployment.md)
- [Operational safety, accounts, consent and backups](docs/05-operations.md)
- [Prediction methodology](docs/02-methodology.md)
- [How predictions work](docs/01-how-predictions-work.md)
- [Adding another clinic dataset](docs/03-new-dataset.md)

**Current deployment status:** the repository includes a Docker Compose deployment
with Caddy HTTPS termination and scheduled SQLite backups. Vercel deployment is
supported only with managed PostgreSQL; Vercel's ephemeral filesystem is not a
safe place for the live SQLite database. Read the deployment guide before exposing
the application to a network.

---

## What the data forced us to change

Two findings in the source export reshaped the design, and both are worth knowing
before reading any result.

**The obvious target is degenerate.** Four of the five `IdentifiedNeedForOT`
columns are constant (898-905 "Yes" out of 909). That is selection bias, not a
data flaw: every child in an OT clinic dataset was already referred to OT, so
"does this child need OT?" has no negative class. The system therefore models
*what kind and how much* support, never *whether*.

**38% of the rows were never clinically assessed.** 343 of 909 records sit at the
form default on all 18 clinical items simultaneously. They also have no attendance
record, mostly empty free text, and were all entered in 2022-2023 — a bulk
migration of paper records where staff filled identity fields and left the clinical
form untouched. Their referral rate is 98.8% against 46.3% for real assessments.

Training on them produces a model that looks good and knows nothing:

| referral model | PR-AUC | ROC-AUC |
|---|---|---|
| trained on real assessments (n=566) | 0.883 | 0.879 |
| trained with migration stubs included (n=909) | 0.950 | 0.925 |

The quality gate detects and quarantines this pattern automatically, and the
contrast is printed on every model card so the inflation is visible rather than
something a reader has to take on trust.

---

## Architecture

```
raw export ─► adapter (YAML) ─► canonical schema ─► quality gate ─► models
                                       │                               │
                                       └──────► web application ◄──────┘
                                                      │
                                        daily activity monitoring
                                        (generates the next dataset)
```

| Layer | Module | Role |
|---|---|---|
| Live records | `app/live.py` | Children, assessments, visits, consent, feedback, audit, keys, tokens |
| Auth | `app/auth.py` | PBKDF2 passwords, signed-cookie sessions, three roles |
| Triage | `app/triage.py` | Transparent rules engine ranking who needs attention today |
| Drift | `app/drift.py` | Population shift, field agreement, observed outcomes |
| Clock | `app/clock.py` | Clinic-local time, so "days since" is right on a remote server |
| Translations | `app/i18n.py` | Caregiver screens in English and Kiswahili |
| Adapter | `otsupport/adapter.py`, `adapters/*.yaml` | Maps any source to the canonical schema. One YAML per clinic; no Python changes. |
| Schema | `otsupport/schema.py` | The contract. Severity is always 0.0 typical → 1.0 most impaired. |
| Normalizers | `otsupport/normalizers.py` | Absorbs human entry variance (`Depedent`, `on diapers`, `Celebral palsy`). |
| De-identification | `otsupport/deident.py` | Strips identifiers, salted pseudonyms, ID map held separately. |
| Quality gate | `otsupport/quality.py` | Default-vector detection, completeness, leakage scan, class balance. Can refuse to train. |
| Features | `otsupport/features.py` | Canonical → design matrix, inside a scikit-learn pipeline. |
| Models | `otsupport/models.py` | Fits, cross-validates, and runs the honesty guardrails. |
| Cards | `otsupport/cards.py` | Model card generated as part of training, not afterwards. |
| Tuning | `otsupport/tuning.py` | Hyperparameter search over seven model families, scored by nested CV. |
| Application | `app/` | Therapist dashboard, cohort, per-child view, monitoring, assessment tool, docs, in-app training. |
| Jobs | `app/jobs.py` | Background ingest and training so the browser never blocks. |
| Feedback | `app/flash.py` | Signed one-shot messages so every action reports its result. |

### Onboarding a second clinic

Write one YAML. Everything downstream is unchanged:

```yaml
source: another_clinic_v1
site: another_clinic
identity: {id_column: patient_ref}
pii_columns: [first_name, surname, phone]
fields:
  - to: perf.gross_motor.sitting
    from: sits_unaided
    values: {yes: 0.0, "with help": 0.5, no: 1.0}
  - to: adl.feeding
    from: feeding_status
    normalize: dependence
```

`otsupport suggest --in new_clinic.csv` proposes mappings by name similarity for a
human to approve. It never maps automatically — clinical meaning is not something
to guess at.

---

## Quick start

```bash
pip install -r requirements.txt

# 1. de-identify, map to canonical schema, run the quality gate
python -m otsupport.cli ingest --source furaha_v1 --in furaha_combined_modeling_dataset.csv

# 2. fit models and write model cards
python -m otsupport.cli train --source furaha_v1

# 2b. (optional) nested-CV search across model families
python -m otsupport.cli tune --source furaha_v1 --target referral

# 3. (optional) synthetic monitoring data so the engagement views have content
python scripts/seed_monitoring.py --children 14 --weeks 10 --reset

# 4. run the application
python -m uvicorn app.main:app --reload --port 8000
```

Other commands: `otsupport profile`, `otsupport card --target referral`,
`otsupport adapters`, `otsupport suggest`.

## The application

| Tab | What it does |
|---|---|
| **Triage** | Today's worklist: who needs a call, why, and what to do. Recomputed on every load |
| **Intake** | Register a child and record the first assessment. Saved, scored immediately, joins the worklist |
| **Settings** | API keys, integration endpoints, and the audit log |
| Dashboard | Cohort size, quarantine warning, diagnosis mix, model status, and the "needs a call" list |
| Cohort | Every child ranked by mean severity, filterable by diagnosis |
| Child | Performance profile, model output with per-child contributions, clinical notes, home programme, check-ins, ADL trajectory |
| New assessment | Enter observations, get an estimated support profile with its reasoning. Nothing is stored |
| Models | Generated model cards |
| Data quality | The gate's findings, including the detected form-default vector |
| **Data & training** | Upload a new clinic's CSV, get mapping suggestions, run ingest and training in the background with a live log |
| **Docs** | How predictions are made, methodology, onboarding a new dataset, operations, glossary, and a data dictionary generated from the schema |
| **Drift** | Population shift against the training cohort, clinician agreement rate, observed outcomes, and consent gaps |
| **Explore** | Build a chart on any canonical field - bar, histogram, scatter, line - and save it to drafts |
| **Drafts** | Saved chart definitions, re-rendered against current data on every visit |
| Model performance | Per-model precision, recall, F1, specificity, ROC and PR curves, confusion matrix, and a movable threshold |

The OpenAPI/Swagger UI is at `/api-docs` — it was moved off `/docs` so it does not
shadow the documentation tab.

### Training from the browser

The Data & training tab runs the same pipeline as the CLI, on a background thread,
streaming a log into the page:

```
[23:00:22] loaded 566 analysis rows
[23:00:22] training adl_support_level ...
[23:00:55]   poisson n=219 spearman=0.637 (shuffled null -0.008)
[23:00:55]   model card written
```

Uploads land in `data/uploads/`. De-identification is on by default and can only be
skipped deliberately.

---

## Models

Fitted per site. Weights are never shipped between clinics — populations differ,
so each site refits and gets its own model card.

| Target | Kind | n | Headline | F1 / precision / recall | Shuffled null |
|---|---|---|---|---|---|
| `adl_support_level` | count 0-3 | 219 | Spearman **0.64** | — | -0.01 |
| `adl_high_support` | binary | 325 | ROC-AUC **0.89** | 0.87 / 0.95 / 0.79 | 0.73 |
| `referral` | binary | 566 | ROC-AUC **0.88** | 0.80 / 0.81 / 0.78 | 0.49 |
| `disengagement` | survival | 180 (139 events) | c-index **0.60** | — | — |

F1, precision and recall are quoted at threshold 0.50 and computed **out of fold** —
every child is scored by a model that never saw them. The threshold is adjustable in
the interface, because a false negative (a missed support need) and a false positive
(an unnecessary appointment) are not equally costly, and choosing between them is a
clinical decision rather than a statistical one.

Read the null column. `adl_high_support` has a 72% positive rate, so its PR-AUC of
0.96 must be read against a null of 0.73 — ROC-AUC 0.89 is the honest headline.
`disengagement` at 0.60 is weak ranking evidence and is labelled as such wherever
it appears in the interface.

### Honesty guardrails

Every classification model is reported alongside the checks that would expose it
as an artifact:

- **Dummy floor** — always-predict-prior baseline.
- **Label-permutation null** — refit on shuffled labels; a real model collapses to chance.
- **Quarantine contrast** — the same recipe scored with migration stubs included.
- **Calibration curve** — a tool that says "70% risk" must mean it.
- **Parsimony rule** — gradient boosting must beat the linear model by more than one
  CV standard deviation to be selected. On this data it never does, so every fitted
  model is linear and readable.

### Why these targets

`disengagement` is modelled as right-censored survival, not binary classification.
A child admitted last month has not "stayed" — they are censored. Treating censoring
as a negative label is what makes this target look easier than it is. The source
`likely_dropout` column is a threshold on `days_since_last_visit` and therefore
circular with it; all attendance-derived columns are blocked from the feature set.

The ADL targets are **completion** models, not prognosis: ADL status is unrecorded
for roughly two thirds of children, and the clinical items are recorded on the same
form at the same visit by the same assessor. They fill a gap in the record. They do
not predict the future.

---

## Daily activity monitoring

The historical export has no longitudinal data at all — one assessment row per
child plus aggregate visit counts. The monitoring component is not trained on that
data; it *creates* the data that does not yet exist.

- Therapists prescribe home-programme activities with a weekly target.
- Caregivers log completion, difficulty, and duration in a ~30-second check-in.
- Monthly ADL check-ins turn a single assessment into a trajectory.
- Engagement (adherence, days since last log, status) is **measured, not predicted** —
  the dashboard's "needs a call" list combines it with baseline risk.

Two design constraints follow from the cohort: the median child is three years old,
so the interface is caregiver-operated and never gamified toward the child; and the
deployment context implies intermittent connectivity, so the store is a single
SQLite file that can be copied to a USB stick.

Of the 181 children with any attendance record, 140 disengaged. Retention is the
clinic's real problem, and closing the home-programme loop is the intervention.

---

## Using it in a real clinic

The batch pipeline trains on a frozen export. That is the wrong shape for a clinic
&mdash; you cannot admit a child into a parquet file &mdash; so the app has a write side.

**Intake.** Register a child and assess them in one pass. The record is saved, scored
at that moment, and joins the triage worklist. Predictions are stored as they stood,
so the record shows what the clinician actually saw rather than what a later model
would have said.

**The loop closes.** Live assessments are appended to the training frame on the next
run, so a clinic using the system is building its own next training set. The
historical export stops being the ceiling.

**Triage.** A worklist ranked by what has actually happened since the last visit.
Observed engagement dominates predicted risk on purpose: a family that has gone quiet
for three weeks outranks a high model score on a child seen on Tuesday. Priority is a
transparent rules score with its reasons printed, not a second model &mdash; there is no
outcome data to fit one on yet, and presenting a guess as a fitted number would be
worse than showing the rules.

**Caregiver check-in that works offline.** Each child can be given a tokenised link.
No account, no password, and it functions with no signal: entries queue in the phone's
local storage and post when connectivity returns. Every entry carries a client id, so
a retried batch is a no-op rather than a duplicate. The link can only add check-ins for
that one child &mdash; it shows no clinical information and changes no record, and it is
revocable.

**Integration API.** `POST /api/score` (scores without storing), `POST /api/children`,
`GET /api/children/{id}`, `GET /api/triage`. Authenticated with `X-API-Key`. The API is
open while no keys exist &mdash; fine on a laptop, wrong on a network &mdash; and the
Settings page says so in red until you create one, at which point enforcement begins
immediately with no restart.

**Audit.** Every registration, assessment, view, sync and API call is recorded with
actor and timestamp. A system touching children's records has to be able to answer
"who saw this, and when" without relying on memory.

## Safety, governance and operations

**Authentication.** With no accounts the app is open and says so in red on every
page; create the first account and sign-in is mandatory immediately. Three roles:
`admin`, `therapist`, `viewer` (read-only — every write returns 403). PBKDF2
passwords, HMAC-signed session cookies, audited sign-in failures. Caregiver
check-in and the API bypass the login wall because they carry their own
authentication (token and key respectively).

```bash
python -m otsupport.admin user create --username jane --role admin
```

**Consent, recorded per purpose.** The clinic's existing consent covers
photographs — not secondary data use, not algorithmic decision support. Both are
captured separately and default to unticked. A child without decision-support
consent shows a red banner and appears in the Drift tab's gap list.

**The feedback loop.** Every prediction can be marked agree/disagree, and observed
outcomes recorded when they happen. The Drift tab turns these into a field
agreement rate and a population-shift measure — and reports "not enough data"
below 20 observations rather than a number computed from four rows. This is the
only way the system can ever measure itself outside cross-validation.

**Erasure.** `otsupport.admin erase --child <id>`, or the admin-only panel on the
child's page. Removes the child and every attached record; the audit keeps only
that it happened and who did it, so it cannot become a shadow copy.

**Backup and export.** SQLite's backup API (not a file copy — a WAL database
copied mid-write can be torn), run nightly by the compose file. `/export` gives
the clinic everything in JSON or CSV. A clinic must be able to leave.

**Durability.** WAL mode with a 30-second busy timeout, so a therapist reading
does not block a caregiver's phone syncing.

**Timezone.** `OTSUPPORT_TZ` sets clinic-local time. Every "days since last visit"
is a date subtraction, so getting this wrong puts the morning worklist a day out.

**Deployment.** `docker compose up -d` runs the app, Caddy for HTTPS, and nightly
backups. The app binds to loopback and is reachable only through the proxy.

**Action feedback.** Every write reports its result in an `aria-live` toast that
names the consequence, not just the fact — and carries a level, so consent
recorded as *not* given is a warning rather than a green tick. Messages travel in
an HMAC-signed cookie across one redirect and are then deleted, so they show
exactly once and cannot be forged into the interface via a crafted link. Pressed
buttons disable themselves and say what they are doing; destructive actions
confirm first. The caregiver page produces its own confirmation locally, because
offline there is no redirect to carry one.

**Accessibility.** Skip link, visible focus rings, `aria-current` navigation,
reduced-motion and forced-colors support. Every chart ships a table view, so no
information is carried by colour alone.

See `docs/05-operations.md` for the full operational guide.

### Vercel deployment

Leave the Vercel project **Root Directory** blank so it uses the repository
root; `app/`, `api/`, and `vercel.json` are located there. Vercel Functions do
not provide durable local storage, so this deployment requires a managed
PostgreSQL database; do not point a Vercel deployment at SQLite.

Add these variables in the Vercel project settings for Production and Preview:

| Variable | Purpose |
|---|---|
| `DATABASE_URL` or `POSTGRES_URL` | Managed PostgreSQL connection string |
| `OTSUPPORT_SESSION_SECRET` | Stable random secret, at least 32 bytes |
| `OTSUPPORT_INITIAL_ADMIN_USERNAME` | Username for the first administrator |
| `OTSUPPORT_INITIAL_ADMIN_PASSWORD` | First administrator password, at least 8 characters |
| `OTSUPPORT_MASTER_DATA_URL` | Private HTTPS URL for `furaha_v1_master.csv` |
| `OTSUPPORT_ANALYSIS_DATA_URL` | Private HTTPS URL for `furaha_v1_analysis.parquet` |
| `OTSUPPORT_DATA_TOKEN` | Optional bearer token for both private data URLs |
| `OTSUPPORT_QUALITY_REPORT_URL` | Optional private HTTPS URL for the quality JSON |

The database schema is initialized automatically. The initial administrator is
created only when the database has no accounts; remove the initial password
variable after the first successful deployment. Keep the master CSV and analysis
parquet in private object storage: neither is committed to GitHub. The master
CSV includes dates and clinical/free-text fields. The app fetches each configured
asset over HTTPS during startup and limits each response to 32 MiB.

## Privacy and safeguards

De-identification runs **before** anything else touches the data. Ten identifier
columns (child and guardian names, admission number, signature, assessor, city,
state) are stripped; IDs become salted SHA-256 pseudonyms; the re-identification
map is written to `data/restricted/` so it can be held under separate access
control. `.gitignore` excludes the raw export, the ID map, and the salt.

The existing consent column in the source covers photographs only — **not**
secondary data use or algorithmic decision support. Obtaining appropriate consent
is a prerequisite for deployment, not a detail.

Every model card states the same boundary, and it is shown in the application
footer: this is decision support for a qualified occupational therapist. The model
ranks and flags; the therapist decides. It is not a diagnostic instrument and must
not be used to deny, delay, or ration access to assessment or therapy.

---

## Limitations

- **No therapist has clinically validated any model output.** Everything said
  about plausibility is inference from the data, not expert confirmation.
- **The triage weights are invented** — a transparent rules engine, not a fitted
  model, and unreviewed by a clinician.
- Single site, single country; generalisation is unproven.
- Effective n is 566, and 180 for the survival model. Confidence intervals are wide.
- Clinical items and most labels come from one form, one assessor, one visit, so
  agreement partly reflects that assessor's habits rather than the child.
- Children never brought to the clinic are absent from the data entirely — the
  cohort cannot speak to unmet need in the wider population.
- Assessment dates in the source range to 2028 and some ages compute negative;
  152 rows have no derivable age.

## Tests

```bash
python -m pytest tests/ -q      # 216 tests
```

Weighted toward failures that would produce a plausible-looking wrong answer:
`independent` parsed as `dependent`, default-vector detection running on
severity-mapped instead of raw values, and the label leaking into the features.
