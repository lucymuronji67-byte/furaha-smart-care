# Clinical operations services

The clinical operations layer extends the existing live-record store. It adds
structured therapy plans, dated outcome observations, therapist scheduling,
assessment payload validation, caseload summaries and CSV outcome export.

## Scope and clinical safety

These services are workflow support, not clinical decision-making. They do not
diagnose, choose interventions, calculate a validated outcome score, or replace
a therapist's review. Goals, activities, success criteria and observed measures
must be entered or approved by an appropriately qualified clinician.

Use pseudonymous child IDs in operational workflows. Do not place names,
telephone numbers, addresses or other direct identifiers in activity notes,
goals, observation notes or exported files unless a documented operational
need and the clinic's privacy policy permit it.

## Database setup

The web application initializes the operations tables during startup through
`clinical_ops.init_db()`. Standalone scripts and tests can initialize a
specific database file:

```python
from app import clinical_ops
clinical_ops.init_db()
```

The module uses the live database configured by `app.live` and therefore
follows the existing SQLite/PostgreSQL storage configuration.

## Therapist-facing screens

Open a child's live record at `/live/{child_id}`. The Clinical operations
section provides forms to:

- Save a draft therapy plan with a goal, one structured activity, frequency,
  duration and observable success criteria.
- Record a dated numeric outcome observation with domain, measure and unit.
- Book a therapy, assessment, reassessment, caregiver-training or review
  appointment.

The write routes validate that the child exists and use the signed-in
principal as the recorder. Appointment booking rejects overlapping sessions
for the same child or therapist. The child page displays that child's plans,
observations, progress summaries and appointments. Plan status changes,
appointment status updates and wider calendar views remain available through
the service layer and can be added to the UI in a later increment.

## Therapy plans

A plan starts in `draft` status. Each activity has a domain, weekly frequency,
session duration, home-practice flag and measurable success criteria.

```python
from app import clinical_ops

plan_id = clinical_ops.create_therapy_plan(
    child_id="FCME-...",
    title="Functional play and grasp",
    goal="Increase participation in age-appropriate play tasks",
    start_on="2026-12-01",
    review_on="2027-01-01",
    created_by="therapist-id",
    activities=[{
        "activity": "Peg transfer",
        "domain": "fine_motor",
        "frequency_per_week": 3,
        "duration_minutes": 15,
        "home_practice": True,
        "success_criteria": "Transfers 8 of 10 pegs independently",
    }],
)
clinical_ops.change_plan_status(plan_id, "active", "therapist-id")
```

Allowed plan states are `draft`, `active`, `completed` and `archived`.
Status changes and plan creation are appended to the existing audit log.
Activities are stored separately so plans can contain multiple structured
interventions without serializing them into a free-text field.

## Longitudinal observations

Record a measurement as a new dated observation. Existing observations are
never overwritten; the timeline preserves the source and recorder.

```python
clinical_ops.record_observation(
    child_id="FCME-...",
    domain="fine_motor",
    measure="grasp_repetitions",
    value=7,
    unit="repetitions",
    observed_on="2026-12-01",
    recorded_by="therapist-id",
)
summary = clinical_ops.child_progress_summary("FCME-...")
timeline = clinical_ops.outcome_timeline("FCME-...", measure="grasp_repetitions")
```

The summary reports first and latest recorded values and their numeric
difference. It does not label a change as clinically meaningful or beneficial;
interpretation depends on the measure, direction, reliability and clinical
context.

## Assessment validation

`validate_assessment_payload(payload)` returns a list of field-level issues.
It checks numeric severity fields are in the inclusive 0–1 range and age in
months is between 0 and 240. It reports issues without silently coercing or
rewriting the submitted payload. Extend these rules only alongside the
canonical schema and tests.

## Scheduling and caseloads

Appointments require an ISO datetime start and end, a child, a therapist and a
creator. The service rejects invalid intervals and overlapping appointments
for either the therapist or the child. Cancelled, completed and no-show
appointments do not block a future booking.

```python
appointment_id = clinical_ops.schedule_appointment(
    child_id="FCME-...",
    therapist="therapist-id",
    starts_at="2026-12-10T09:00:00",
    ends_at="2026-12-10T10:00:00",
    created_by="admin-id",
    appointment_type="therapy",
)
clinical_ops.update_appointment_status(appointment_id, "completed", "admin-id")
weekly = clinical_ops.list_appointments(
    "2026-12-07T00:00:00", "2026-12-14T00:00:00",
)
caseload = clinical_ops.caseload_summary()
```

Appointment types: `therapy`, `assessment`, `reassessment`,
`caregiver_training`, `review`. Appointment states:
`scheduled`, `completed`, `cancelled`, `no_show`.

## Reporting and export

`child_progress_summary(child_id)` returns a per-measure first/latest
summary. `export_outcomes_csv(child_id=None)` returns CSV text, optionally
scoped to one child. Callers are responsible for authorization, secure delivery,
retention and deletion of exported data. Do not expose this service directly
through an unauthenticated route.

## Tests

Run the focused operations tests:

```powershell
python -m pytest tests/test_clinical_ops.py -q
```

The tests cover plan persistence and audit events, invalid plan input,
assessment validation, append-only progress observations, scheduling conflicts,
status updates, caseload summaries and CSV export. The full application test
suite should also be run before release.


## Schedule and status management

Therapists can use the **Schedule** navigation page to review appointments
over the next 30 days, filter by therapist, and see a scheduled caseload summary.
The child record provides controls to change a therapy plan between draft, active,
completed and archived, and an appointment between scheduled, completed,
cancelled and no-show. Status routes verify that the selected plan or appointment
belongs to the child in the URL before applying the change. These operational
controls do not make clinical decisions or rank children by need.
