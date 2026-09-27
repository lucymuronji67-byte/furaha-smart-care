# Getting this running on your machine

About ten minutes, most of it waiting for `pip`.

## What you need

Python **3.11 or newer**. Check with `python --version`. Nothing else — no
database server, no Docker (unless you want it), no internet after the install.

## 1. Install

```bash
cd ot-support
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

If `scikit-learn` or `scipy` fail to build, you are probably on an older Python.
3.11+ has prebuilt wheels for everything here.

## 2. Make yourself some data

**This archive contains no patient data at all.** Generate a synthetic dataset in
the same shape as a real clinic export:

```bash
python scripts/make_demo_data.py --rows 700 --out demo_dataset.csv
```

Nothing in that file describes a real child. It is invented, but deliberately
realistic: it includes messy free text (`Depedent`, `on diapers`, `Celebral
palsy`) and a block of records left at the form defaults, because handling both
is most of what this system does.

## 3. Run the pipeline

```bash
# de-identify, map to the canonical schema, screen for quality
python -m otsupport.cli ingest --source furaha_v1 --in demo_dataset.csv

# fit the models and write their model cards
python -m otsupport.cli train --source furaha_v1
```

The ingest step will report that it **quarantined** about a third of the records.
That is correct and it is the point — those are the untouched form defaults, and
training on them produces a model that scores well and knows nothing.

Training takes two or three minutes for all four targets.

## 4. Optional: give the monitoring views something to show

```bash
python scripts/seed_monitoring.py --children 14 --weeks 10 --reset
```

Synthetic home-programme logs, so the triage worklist and engagement views are
not empty on first run.

## 5. Start it

```bash
python -m uvicorn app.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000>.

## Signing in

**There are no default accounts, deliberately** — a shipped default password is a
vulnerability, so the system starts with none.

On first run the application is **open** and says so in red on every page. Create
the first account and sign-in becomes mandatory immediately, with no restart:

```bash
python -m otsupport.admin user create --username yourname --role admin
```

Roles are `admin`, `therapist` and `viewer` (read-only).

## Where to look first

| Page | Why |
|---|---|
| **Data quality** | The form-default vector it detected, and what it quarantined |
| **Intake** | Register a child, get a readable support profile immediately |
| **Triage** | The worklist, ranked by what has actually happened |
| **Models → performance** | Precision, recall, F1, ROC, and a movable threshold |
| **Drift** | Why it says "not enough data" instead of inventing a number |
| **Docs** | How a prediction is made, and the methodology |

## Run the tests

```bash
python -m pytest tests/ -q
```

221 tests, a few seconds. Worth doing once so you know the install is sound.

## Using real clinic data

Point the same pipeline at it:

```bash
python -m otsupport.cli ingest --source furaha_v1 --in real_export.csv
```

De-identification runs first: identifiers are stripped, IDs become salted
pseudonyms, and the re-identification map is written to `data/restricted/`
separately from the modelling data. Keep that directory out of version control
and off shared drives — `.gitignore` already excludes it.

For a different clinic's export, write one adapter YAML rather than changing any
code. `docs/03-new-dataset.md` covers it, and
`python -m otsupport.cli suggest --in their_export.csv` proposes a mapping for you
to check.

## Deploying it for real

`docs/05-operations.md` covers accounts, consent, backups, erasure, timezone and
the Docker setup. Two things matter more than the rest:

- Put HTTPS in front of it. `docker compose up -d` does this with Caddy; the app
  binds to loopback and is only reachable through the proxy.
- Set `OTSUPPORT_TZ` to the clinic's timezone. Every "days since last visit" is a
  date subtraction, so getting it wrong puts the morning worklist a day out.

## What this is not

It is decision support for a qualified occupational therapist. It ranks and
flags; the therapist decides. It is not a diagnostic instrument, and **no
therapist has yet clinically validated any of its output** — the plausibility
claims in the documentation are inference from data, not expert confirmation.

The `README.md` limitations section is worth reading before showing this to
anyone clinical.
