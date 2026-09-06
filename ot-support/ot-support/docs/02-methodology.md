# Methodology

## The two findings that shaped the design

**The obvious target is degenerate.** Four of the five `IdentifiedNeedForOT`
columns are constant — 898 to 905 "Yes" out of 909. Every child in an OT clinic
dataset was already referred to OT, so "does this child need OT?" has no negative
class and cannot be learned. The system therefore models *what kind and how much*
support, never *whether*.

**38% of rows were never clinically assessed.** 343 of 909 records sit at the form
default on all 18 clinical items at once. They have no attendance record, mostly
empty free text, and were all entered in 2022-2023 — a bulk migration of paper
records. Their referral rate is 98.8% against 46.3% for real assessments.

## The quality gate

Runs before training, and can refuse to train. Every check is dataset-agnostic.

| Check | What it catches |
|---|---|
| `default_vector` | Rows sitting at the modal value of every clinical item — form defaults, not assessments |
| `completeness` | Blocks with too little data to model |
| `date_sanity` | Impossible dates and underivable ages |
| `target:<name>` | Too few labelled rows, or a minority class too small |
| `leakage:<name>` | Features correlating with the label above 0.95 — almost always derived from it |

Default-vector detection runs on the **raw source values**, not the mapped
severities. Severity mapping is many-to-one — Hypotonic and Hypertonic both encode
to 1.0 — so running it on severities collides genuinely-assessed rows into the
default vector and over-quarantines. Measured on this export, that mistake flags
61% of rows instead of the correct 38%.

## Honesty guardrails

Every classification model is reported with the checks that would expose it as an
artifact:

- **Dummy floor** — an always-predict-prior baseline
- **Label-permutation null** — refit on shuffled labels; a real model collapses to chance
- **Quarantine contrast** — the same recipe scored with migration stubs included
- **Calibration curve** — a tool that says "70% risk" must mean it

The quarantine contrast is the sharpest of these. For `referral`:

| training data | PR-AUC | ROC-AUC |
|---|---|---|
| real assessments (n=566) | 0.883 | 0.879 |
| with migration stubs (n=909) | 0.950 | 0.925 |

Nearly seven points of the apparent performance is detection of data migration.

## Reading the permutation null

`adl_high_support` has a 72% positive rate, so its PR-AUC of 0.96 must be read
against a shuffled-label null of 0.73 — PR-AUC is bounded below by prevalence.
ROC-AUC 0.89 is the honest headline for that target. Where a model does **not**
beat its own null, the interface says so and tells you to disregard the output.

## Why disengagement is survival, not classification

A child admitted last month has not "stayed" — they are censored. Treating
censoring as a negative label makes the target look far easier than it is. The
source `likely_dropout` column is a threshold on `days_since_last_visit` and is
therefore circular with it; every attendance-derived column is blocked from the
feature set by name as well as by the correlation scan.

## Validation protocol

- Repeated stratified k-fold (5 folds, 10 repeats), never a single hold-out split
- PR-AUC and ROC-AUC reported together, with standard deviations
- Nested cross-validation whenever hyperparameters are tuned: the inner loop
  selects, the outer loop scores. Tuning on cross-validation and reporting that
  same score is the most common way to overstate a small-sample model.

## What we tried that did not work

Age-referenced milestone features (`delay.*`) were added on clinically sound
reasoning: not walking at 4 months is normal, not walking at 4 years is not, and
raw severity cannot tell the two apart. In this cohort infants average 0.70 walking
severity purely because they are infants.

Measured against the identical protocol, the features moved ROC-AUC by less than
0.003 on every target — well inside one standard deviation. They are retained
because they cost nothing and slightly improve the count target's mean absolute
error, but they are **not** an accuracy improvement and are not claimed as one.

The likely reason is collinearity: a regularised linear model already has age and
severity, and 14 additional correlated columns mostly dilute the L2 budget.
