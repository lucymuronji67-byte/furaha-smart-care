# Care coordination actions

The care-coordination service records operational actions agreed by a clinical
team. Actions can be assigned to a named staff account, given a due date and
priority, linked to prerequisite actions, and followed through to completion.
The service is intended to reduce missed hand-offs; it does not make treatment
recommendations or determine clinical risk.

## Workflow

An action has one of five states:

- `open`: recorded and awaiting work.
- `in_progress`: an owner has started the work.
- `blocked`: work cannot proceed yet.
- `completed`: the work is complete.
- `cancelled`: the action is no longer required.

Completed and cancelled actions are terminal. Create a new action if work needs
to be repeated; do not reopen a historical action. Priorities are `routine`,
`soon` and `urgent`. Priority is an operational label selected by staff, not
an automatically calculated clinical urgency score.

Categories include therapy, assessment, caregiver support, school liaison,
equipment, referral, review, administration and other. The creator is taken
from the authenticated session by the API rather than accepted from a client
payload.

## Dependencies

An action may depend on one or more existing actions for the same child. The
service rejects missing dependencies, dependencies for another child and
dependencies that have already been cancelled. An action cannot be completed
until every prerequisite is completed. This prevents a dependent hand-off from
being marked complete while its prerequisite remains unresolved.

Dependencies are immutable after creation in this version. If the sequence
changes, create a replacement action with the correct prerequisites and cancel
the obsolete action with an auditable reason in the clinic's case record.

## API

All routes require an authenticated admin or therapist account.

- `GET /api/care-coordination/actions` lists actions. Optional filters:
  `child_id`, `assigned_to` and `status`.
- `POST /api/care-coordination/actions` creates an action.
- `PATCH /api/care-coordination/actions/{action_id}` changes status, owner,
  due date or completion note.
- `GET /api/care-coordination/summary?as_of=YYYY-MM-DD` returns aggregate
  counts by status and priority plus overdue and completion metrics.

Example creation payload:

```json
{
  "child_id": "FCME-...",
  "title": "Confirm equipment delivery",
  "description": "Contact the supplier and update the caregiver",
  "category": "equipment",
  "priority": "soon",
  "assigned_to": "therapist-id",
  "due_on": "2026-12-18",
  "source_type": "case_review",
  "source_id": "review-123",
  "depends_on": []
}
```

The API derives `created_by` and update actors from the authenticated account.
Use pseudonymous child identifiers and avoid placing unnecessary personal or
clinical narrative in action descriptions. Access is limited to authenticated
clinical staff, and state changes are written to the application audit log and
the action event history.

## Storage and reports

Actions, dependencies and event history are stored in the shared live database.
The summary endpoint returns aggregate values only; it does not include child
identifiers, action descriptions or staff names. The overdue service excludes
completed and cancelled actions. Date cutoffs use ISO dates and are explicit
in the summary response.

## Validation

Run the focused service tests:

```powershell
python -m pytest tests/test_care_coordination.py -q
```

The tests cover validation, same-child dependencies, prerequisite completion,
terminal-state protection, event history, filters and aggregate summaries.
Run the complete suite before deploying or submitting a codebase for review.
