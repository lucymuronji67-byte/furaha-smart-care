# How a prediction is made

Nothing in this system is a black box. A prediction is a weighted sum of clinical
features, and the weights are printed next to the result.

## The path a child takes through the model

**1. Canonical row.** The child's assessment is mapped through the adapter into
canonical columns. Severity is always encoded the same way: `0.0` typical, `1.0`
most impaired. This is what makes a coefficient readable — a positive weight
always means "more impairment pushes the prediction up".

**2. Derived features.** Three groups are computed on the fly:

- `summary.<domain>` — mean severity across gross motor, fine motor, sensory
- `summary.overall_severity` and `summary.n_diagnoses`
- `delay.<milestone>` — severity scaled by how overdue the milestone is for the
  child's age, using `MILESTONE_NORMS` in `otsupport/schema.py`

**3. Feature selection.** `select_features()` drops the target itself, every
column on the target's leakage blocklist, administrative and identifying columns,
free text, and any column observed for fewer than 5% of children.

**4. Preprocessing**, fitted only on training folds:

- Numeric: median imputation **plus a missing-indicator column**, then standard scaling
- Categorical: most-frequent imputation, then one-hot with rare levels grouped

The missing-indicator matters clinically. "Toileting not assessed" is itself
information — it usually means the child is too young or too impaired for the
question to arise — and discarding it would throw that away.

**5. Estimator.** A regularised linear model in every current case:
`LogisticRegression` for binary targets, `PoissonRegressor` for the count target,
`CoxPHFitter` for disengagement.

**6. Output.** A probability, banded low (under 45%), moderate (45-75%), or
high (75% and above).

## Why the contributions are trustworthy

For a linear model the log-odds are exactly the sum of `scaled_value x coefficient`
across features. The contributions shown on a child's page **are** the model's
arithmetic, not a post-hoc approximation like SHAP or LIME. If a therapist
disagrees with a contribution, they are disagreeing with the model itself.

A worked example. For a child whose contributions read:

```
Gross Motor: sitting          +0.72
Dx: Autism Spectrum           -0.49
Age (months)                  -0.31
```

the model is saying: impaired sitting raises the log-odds by 0.72; an autism
diagnosis lowers it by 0.49; this child's age lowers it by 0.31. Sum those with
the intercept, apply the logistic function, and you have the printed percentage.

## Why the models are linear

`models.py` fits both a regularised linear model and gradient boosting, then
applies a **parsimony rule**: the complex model must beat the simple one by more
than one cross-validation standard deviation to be selected. On this data it never
has. At n = 219 to 566 the boosted model's apparent advantage is inside noise, and
a model a therapist can read is worth more than a fractional gain they cannot check.

## What the model does not do

It does not diagnose. It does not decide. `adl_high_support` and
`adl_support_level` are **completion** models — they fill in ADL status where the
form was left blank, using the motor, sensory and diagnostic profile recorded at
the same visit. They are not prognosis, because the inputs and the label come from
the same assessor on the same day.

Only `disengagement` is genuinely prospective, and at c-index 0.60 it is weak
ranking evidence, labelled as such everywhere it appears.


## Real-time scoring

Three entry points reach the same code path, so they cannot disagree:

| Entry point | Stores anything? |
|---|---|
| **Intake** (`/intake`) | Yes - the record and the scores as the clinician saw them |
| **New assessment** (`/assess`) | No - scratchpad only |
| **API** (`POST /api/score`) | No |

Predictions stored at intake are **not** recomputed when a model is retrained. The
record shows what was actually in front of the clinician at the time, which is what a
later review of that decision needs. The current model's view is always one click
away on the child's page.
