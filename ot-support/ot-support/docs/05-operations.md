# Running this in a clinic

Everything here concerns keeping the system safe and honest in use, rather than
what it predicts.

## Accounts and roles

With no accounts the application is **open** and says so in red on every page.
Create the first account and sign-in becomes mandatory immediately — no restart,
no migration.

```bash
python -m otsupport.admin user create --username jane --role admin
python -m otsupport.admin user list
```

| Role | Can do |
|---|---|
| `admin` | Everything, including accounts, backup, export and erasure |
| `therapist` | Clinical use: intake, assessment, triage, monitoring, feedback |
| `viewer` | Read-only. Every write is refused with 403 |

Sessions are HMAC-signed cookies lasting 12 hours, with the secret in
`data/.session_secret`. Passwords are PBKDF2-SHA256 with a per-password salt and
240,000 iterations. Failed sign-ins are audited without recording the password or
revealing whether the account exists.

Two surfaces bypass the login wall by design: the **caregiver check-in**, which is
token-authenticated because a parent cannot be asked to hold a password, and the
**API**, which is key-authenticated.

## Consent

The clinic's existing consent column covers photographs. It covers neither
secondary data use nor algorithmic decision support, so the system records those
separately, per child, and leaves them **unticked by default**.

A child with no recorded decision-support consent shows a red banner on their page
and appears in the consent-gap list on the Drift tab. The system does not refuse
to show predictions — that is a clinical and legal judgement, not one the software
should make silently — but it makes the gap impossible to miss.

## The feedback loop

Cross-validation says how a model did on data collected before it existed. It says
nothing about how it is doing now. Two things close that gap:

- **Agree / disagree** on each prediction on a child's page
- **Observed outcomes** recorded when they actually happen

The Drift tab turns those into a field agreement rate, a population-shift measure
against the training cohort, and an outcome count. Below 20 observations it
reports "not enough data" rather than a number, because a rate computed from four
ratings is worse than no rate at all.

Watch the agreement rate. It falls before outcomes arrive and long before anyone
notices a model has stopped fitting the clinic — and a rate that quietly goes to
zero because nobody rates anything is itself the finding.

## Action feedback

Every write ends in a redirect, which by default tells the user nothing: you press
"Record consent", the page reloads, and you are left inferring from the form state
whether it worked. In a clinical tool that ambiguity gets resolved by clicking
again, which is how duplicate records happen.

So every action now speaks:

- **A toast** naming what happened, with a second line of consequence where it
  matters ("The child is now in the cohort and the triage worklist"). It is inside
  an `aria-live` region, so it is announced, not merely displayed.
- **Level, not just text.** Consent recorded as *not* given is a warning, not a
  green tick. Revoking a key or erasing a child is a warning. Errors and warnings
  stay until dismissed; successes fade after six seconds.
- **Signed.** The message travels in an HMAC-signed cookie across exactly one
  redirect, then is deleted. Unsigned, anyone could hand a user a link that
  displays an arbitrary "success" banner inside the clinic's own interface.
- **Busy buttons.** A pressed button disables itself and says what it is doing
  ("Registering and scoring..."). It waits for browser validation first, so an
  invalid form does not strand the user with a dead button, and it recovers if the
  page is restored from the back/forward cache.
- **Destructive actions ask first**, declaratively via `data-confirm`: erasing a
  child, revoking a check-in link or API key, disabling an account, stopping an
  activity, deleting a draft.

The caregiver page is the exception that proves the rule. There is no redirect
there — the whole point is that it works with no network — so the confirmation is
produced locally: the tapped button turns green and shows a tick for a moment, a
toast confirms the entry is saved on the phone, and a banner explains the offline
state in the caregiver's own language rather than leaving them to guess.

## Backups

```bash
python -m otsupport.admin backup --keep 14
```

Uses SQLite's backup API, not a file copy: copying a WAL database while a write is
in flight can produce a torn file. Safe to run while the clinic is working. The
compose file runs it nightly.

The databases run in WAL mode with a 30-second busy timeout, so a therapist
browsing does not block a caregiver's phone syncing.

## Erasure

When a family withdraws consent:

```bash
python -m otsupport.admin erase --child OT-LAB12CD34
```

or the erase panel on the child's page, which requires an admin and typing the
child id to confirm. This deletes the child, every assessment, visit, home
programme, check-in, prediction, feedback and outcome. The audit log keeps only
that an erasure happened and who did it, deliberately without clinical detail, so
it cannot become a shadow copy of the record it erased.

## Export

`/export?fmt=json` or `?fmt=csv` gives the clinic everything the system holds. A
clinic must be able to leave; nothing is proprietary and nothing is withheld.

## Timezone

Every "days since last visit" is a date subtraction, so the definition of *today*
decides whether the morning worklist is right. Set `OTSUPPORT_TZ` to the clinic's
timezone:

```
OTSUPPORT_TZ=Africa/Nairobi
```

Unset, it uses the machine's local time — correct for a laptop in the clinic,
wrong for a server elsewhere. An invalid value falls back to local time rather
than taking the clinic offline, and the Settings page shows which is in force.

## Language

The caregiver check-in is available in English and Kiswahili, chosen by the
`?lang=` parameter or the phone's own language setting. Only the caregiver-facing
screens are translated: they are the one surface used by someone who is not
clinical staff. The clinical interface stays in English, because a
half-translated clinical term is more dangerous than an untranslated one.

## Deployment

```bash
cp .env.example .env        # set TZ
docker compose up -d
```

Three services: the app, Caddy for HTTPS, and a nightly backup. The app binds to
loopback and is reachable only through the proxy — session cookies and children's
records over plaintext on a shared clinic network is the failure that layout
exists to prevent. Edit `deploy/Caddyfile` with the real hostname; for a clinic
with no public DNS, `tls internal` still beats plaintext.

Mount `data/` as a volume. It holds the live database, the pseudonym salt and the
session secret; losing it loses the clinical record.

## What is still missing

- **No therapist has clinically validated any model output.** Everything claimed
  about plausibility is inference from the data, not expert confirmation.
- **The triage weights are invented.** They are a transparent rules engine, not a
  fitted model, and no therapist has reviewed whether "silent for 21 days" should
  really outrank "no visit in 60".
- **The disengagement model is weak** (c-index 0.60) and it is the only genuinely
  prospective one.
- Consent capture is a mechanism, not a legal opinion. Whether the wording and
  process satisfy local requirements is a question for the clinic and its
  regulator.
