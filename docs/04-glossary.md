# Glossary

**ADL** — Activities of Daily Living. Feeding, dressing, toileting, hygiene. The
core of occupational therapy outcomes for this population.

**Adherence** — completed home-programme logs divided by expected logs over the
window. Measured from caregiver check-ins, not predicted.

**Brier score** — mean squared error of predicted probabilities. Lower is better;
it rewards being well-calibrated, not merely correctly ranked.

**Calibration** — whether a predicted 70% actually happens about 70% of the time.
A model can rank perfectly and still be badly calibrated.

**Censoring** — a child whose outcome has not happened *yet*. Someone admitted last
month has not "stayed"; treating them as a negative is a common and serious
survival-analysis error.

**c-index (concordance index)** — the survival equivalent of ROC-AUC. 0.5 is
chance. 0.60, as here, is weak ranking evidence.

**Completion model** — a model that fills in a field the assessor left blank, using
information recorded at the same visit. Not a forecast.

**Default vector** — the set of values a data-entry form shows before anyone changes
anything. A record matching every one is almost certainly unassessed.

**Leakage** — a feature that is really the answer in disguise.
`days_since_last_visit` predicting `likely_dropout` is leakage, because the label
was computed from it.

**Milestone norm** — the age by which a typically-developing child achieves a motor
skill. Used to interpret severity relative to age.

**Nested cross-validation** — inner folds choose hyperparameters, outer folds score.
The outer number is not inflated by the tuning.

**Permutation null** — the score the same recipe achieves on randomly shuffled
labels. Anything at or below this is not evidence.

**PR-AUC** — area under the precision-recall curve. Bounded below by the positive
rate, so always compare it to prevalence, never to 0.5.

**Pseudonym** — a salted one-way hash replacing a direct identifier. Stable across
re-runs so a child can be followed over time, but not reversible without the ID map.

**Quarantine** — exclusion of records the quality gate judges unassessed. They stay
visible in the interface, marked, but never train a model.

**ROC-AUC** — probability the model ranks a random positive above a random negative.
0.5 is chance, and it is insensitive to class balance.

**Severity** — the canonical 0.0 (typical) to 1.0 (most impaired) scale. Every
adapter must map onto this direction or coefficients invert.
