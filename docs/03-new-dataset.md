# Working with a different dataset

The system is built so that onboarding a new clinic is **one YAML file**. No
Python changes, and nothing downstream ever learns a source column name.

## The four steps

**1. Inspect the file.** Upload it on the Data & Training tab, or run:

```
python -m otsupport.cli suggest --in new_clinic.csv
```

This proposes canonical fields for each source column by name similarity. It is a
suggestion for a human to approve, never an automatic mapping — clinical meaning
is not something to infer from a column name.

**2. Write the adapter** as `otsupport/adapters/<name>.yaml`:

```yaml
source: another_clinic_v1
site: another_clinic
identity:
  id_column: patient_ref
pii_columns: [first_name, surname, phone, address]
fields:
  - to: perf.gross_motor.sitting
    from: sits_unaided
    values: {yes: 0.0, "with help": 0.5, no: 1.0}
  - to: adl.feeding
    from: feeding_status
    normalize: dependence
  - to: child.date_of_birth
    from: dob
    normalize: date
multilabel:
  - from: clinical_impression
    normalize: dx_cluster
    prefix: "dx."
    codes: [cerebral_palsy, autism_spectrum, developmental_delay, other]
derived:
  - to: child.age_months
    op: months_between
    args: {start: child.date_of_birth, end: child.assessed_on}
```

**3. Ingest.** De-identification runs first, then mapping, then the quality gate.

**4. Train.** Each site fits its own models and gets its own model card.

## The one rule you must not break

Severity runs `0.0` typical to `1.0` most impaired, always. If an adapter maps it
the other way, every coefficient in the model inverts and the explanations become
actively misleading. There is a test for this (`test_adapter_maps_severity_direction`).

## Available normalizers

| Name | Purpose |
|---|---|
| `dependence` | Free-text ADL status to ordered 0/1/2. Absorbs `Depedent`, `on diapers`, `with assistance` |
| `dx_cluster` | Free-text impression to canonical diagnosis codes. Multi-label; handles misspellings like `Celebral palsy` |
| `date` | Parses and rejects implausible dates (before 1980, in the future) |
| `yesno` | Yes/No/true/1 to boolean |
| `numeric` | Extracts the first number from messy text |
| `passthrough` | Cleans whitespace, keeps the string |
| `sex` | Normalises to M/F |

A `values:` mapping is used instead of a normalizer when the source column is a
fixed category list. It is matched case-insensitively on the second pass, because
clinics vary capitalisation freely.

## Why models are not shipped between sites

Populations differ. A model fitted on one clinic's cohort has learned that
cohort's base rates, referral habits, and assessor conventions. Each site refits
from the same recipe and receives its own model card stating its own n, its own
cross-validated performance, and its own known artifacts.

When several sites exist, the upgrade path is to pool with `site` as a covariate
and compare against per-site fits. That is a later step, not the starting point.

## What the gate will stop you on

Training is refused when a target has too few labelled rows or too small a minority
class, and the default-vector check fails loudly when a quarter or more of the rows
look like untouched form defaults. Those rows are excluded from training but stay
visible in the interface, marked as quarantined, so nobody thinks records went
missing.


## Using the system without a CSV at all

A new clinic does not have to start from an export. The **Intake** tab registers a
child and records an assessment directly, and those records become the training set
as they accumulate. The adapter route matters when there is history to bring in; a
clinic starting today can skip it entirely.

Either way, the quality gate still runs and the same guardrails still apply. Live
records are never quarantined, because a form-default vector is an artifact of bulk
migration and every live row was typed by an assessor who saw the child.
