# Assessment input validation and data quality

The manual intake and reassessment forms validate submitted clinical values before
scoring or writing records. The validation is a data-integrity check; it is not a
diagnostic rule and does not make treatment decisions.

## Accepted values

| Field | Accepted values |
|---|---|
| Performance severity (`perf.*`) | Finite numeric value from 0.0 to 1.0 |
| ADL dependence (`adl.*`) | 0 (independent), 1 (partial support), or 2 (dependent) |
| Age (`child.age_months`) | Finite numeric value from 0 to 240 months |
| Unrecorded clinical item | Allowed; blank values remain missing rather than being imputed |

Non-numeric text, infinity, and explicitly submitted NaN values are rejected.
An unrecorded field in the canonical form is represented internally as NaN; this
is intentionally treated as missing, not as a submitted measurement.

## Persistence order

1. Parse submitted numeric fields.
2. Reject malformed or non-finite numeric values.
3. Validate the canonical assessment ranges.
4. Only then create a child record (intake), update a child's date of birth
   (reassessment), score the payload, and save the assessment.

A rejected intake must not leave behind a partially registered child. A rejected
reassessment must not alter the child's date of birth or assessment history.
The web routes return the validation issue to the user for correction.

## Clinical responsibility

These checks enforce the application's data contract only. They do not determine
whether a child's performance is typical, diagnose a condition, recommend an
intervention, or replace therapist review. Missing values remain missing and
should be completed only by an appropriately authorised assessor.
