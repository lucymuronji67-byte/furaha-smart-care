"""Generate a SYNTHETIC dataset in the shape of the Furaha export.

Nothing here describes a real child. Every value is generated, and the names are
drawn from a fixed invented list so the de-identification step has something to
strip and can be seen working.

The point is that someone can clone this repository and run the entire pipeline -
ingest, quality gate, training, the whole application - without ever being sent
real clinical records. Real data is a separate conversation with its own consent
question; the software should not require it to be evaluated.

Two properties are reproduced deliberately, because they are what the system was
built to handle:

  * a block of untouched form defaults, so the quality gate has something to
    quarantine and the stub-contrast demonstration is real;
  * messy free text (Depedent / depedent / on diapers, Celebral palsy) so the
    normalizers are visibly doing work.

    python scripts/make_demo_data.py --rows 700 --out demo_dataset.csv
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

FIRST_NAMES = ["Amani", "Baraka", "Chiku", "Dalila", "Eshe", "Faraji", "Halima",
               "Imani", "Jabari", "Kito", "Lulu", "Maridadi", "Nia", "Omari",
               "Pendo", "Rehema", "Sauti", "Tumaini", "Upendo", "Zuri"]
LAST_NAMES = ["Achieng", "Barasa", "Chebet", "Dziko", "Ekesa", "Furaha", "Gathoni",
              "Hamisi", "Juma", "Kimani", "Lumumba", "Mwangi", "Njoroge", "Otieno",
              "Wanjiru"]

# The modal option of each form control - what an untouched record looks like.
FORM_DEFAULTS = {
    "HeadControl": "Achieved", "TrunkStablity": "Achieved",
    "RollingOver": "Half way", "Sitting": "With support",
    "Crawling": "Achieved", "Standing": "With support", "Walking": "With Support",
    "EyeTracking": "Past midline", "EyeHandCordination": "Average",
    "BilateralHandUse": "Average", "Grasp": "Average", "Manipulation": "Average",
    "Release": "Average", "MuscleToneDescription": "Normal",
    "Auditory": "Moderate", "Vestibular": "Seeking", "Visual": "Moderate",
    "Tactile": "Hyper sensitive",
}

OPTIONS = {
    "HeadControl": ["Achieved", "Partial", "Not Achieved"],
    "TrunkStablity": ["Achieved", "Not Achieved"],
    "RollingOver": ["Full", "Half way", "Not rolling"],
    "Sitting": ["Independent", "With support", "Not Sitting"],
    "Crawling": ["Achieved", "Not Achieved"],
    "Standing": ["Independent", "With support", "Not standing"],
    "Walking": ["Independent", "With Support", "Not walking"],
    "EyeTracking": ["Past midline", "Not past midline"],
    "EyeHandCordination": ["Good", "Average", "Poor"],
    "BilateralHandUse": ["Good", "Average", "Poor"],
    "Grasp": ["Good", "Average", "Poor"],
    "Manipulation": ["Good", "Average", "Poor"],
    "Release": ["Good", "Average", "Poor"],
    "MuscleToneDescription": ["Normal", "Hypotonic", "Hypertonic", "Fluctuacting"],
    "Auditory": ["Good", "Moderate", "Hyperactive", "Hypoactive"],
    "Vestibular": ["Good", "Seeking", "Over responsive", "Under Responsive"],
    "Visual": ["Good", "Moderate", "Over stimulated", "Under stimulated"],
    "Tactile": ["Good", "Hyper sensitive", "Hypo sensitive"],
}

# Deliberately inconsistent, exactly as hand-entered clinical text is.
DEPENDENT_TEXT = ["Dependent", "dependent", "Depedent", "depedent",
                  "dependent on caregiver", "Dependent on caregiver", "on diapers",
                  "Still on diapers", "On diaper"]
PARTIAL_TEXT = ["with assistance", "minimal support", "Partial", "needs prompting"]
INDEPENDENT_TEXT = ["Independent", "independent", "Achieved", "self feeding"]

DIAGNOSES = [
    ("C.P", 0.85), ("CP", 0.85), ("Cerebral palsy", 0.85), ("cerebral palsy", 0.85),
    ("Celebral palsy", 0.85), ("Hemiplegia", 0.75),
    ("ASD", 0.35), ("Autism", 0.35), ("Mild autism", 0.30), ("ASD/ADHD", 0.35),
    ("Delayed milestones", 0.55), ("DMS", 0.55), ("D.M.S", 0.55),
    ("Delayed developmental milestones", 0.55), ("Delayed speech", 0.30),
    ("Down syndrome", 0.60), ("ADHD", 0.25), ("Hydrocephalus", 0.70),
    ("Rickets", 0.45), ("Knocked knees", 0.20),
]

GROSS = ["HeadControl", "TrunkStablity", "RollingOver", "Sitting", "Crawling",
         "Standing", "Walking"]
FINE = ["EyeTracking", "EyeHandCordination", "BilateralHandUse", "Grasp",
        "Manipulation", "Release"]
SENSORY = ["Auditory", "Vestibular", "Visual", "Tactile"]

GM = "OccupationalPerformanceAreas_DevelopmentalComponents_GrossMotor_"
FM = "OccupationalPerformanceAreas_FineMotor_"
SEN = "OccupationalPerformanceAreas_FineMotor_Sensory_"
ADL = "OccupationalPerformanceAreas_FineMotor_Sensory_ActivitiesOfDailyLiving_"


def column_for(item: str) -> str:
    if item in GROSS:
        return GM + item
    if item == "MuscleToneDescription":
        return FM + "MuscleTone_MuscleToneDescription"
    if item in FINE:
        return FM + item
    return SEN + item


def _severity_pick(rng: random.Random, options: list[str], severity: float) -> str:
    """Pick an option with probability shifted by how impaired the child is."""
    weights = []
    for index in range(len(options)):
        # options run best -> worst, so weight the tail as severity rises
        position = index / max(len(options) - 1, 1)
        weights.append(max(0.05, 1 - abs(position - severity) * 1.6))
    return rng.choices(options, weights=weights)[0]


def build_row(rng: random.Random, index: int, is_stub: bool) -> dict:
    row: dict[str, object] = {}
    today = date.today()

    diagnosis, dx_severity = rng.choice(DIAGNOSES)
    severity = min(1.0, max(0.0, rng.gauss(dx_severity, 0.18)))

    age_months = rng.choice([rng.randint(3, 24), rng.randint(24, 60),
                             rng.randint(60, 140)])
    birth = today - timedelta(days=int(age_months * 30.44) + rng.randint(0, 28))
    # The assessment happens between birth and today, never before it.
    days_alive = (today - birth).days
    assessed = birth + timedelta(days=rng.randint(0, max(days_alive, 1)))

    row["FurahaAdmissionsAllClinics_Id"] = 10000 + index
    row["ChildsName_First"] = rng.choice(FIRST_NAMES)
    row["ChildsName_Last"] = rng.choice(LAST_NAMES)
    row["AdmissionNumber"] = f"DEMO-{2000 + index}"
    row["GuardianParticulars_First"] = rng.choice(FIRST_NAMES)
    row["GuardianParticulars_Last"] = row["ChildsName_Last"]
    row["Residence_City"] = rng.choice(["Nairobi", "Kisumu", "Nakuru", "Mombasa"])
    row["Residence_State"] = rng.choice(["Nairobi", "Nyanza", "Rift Valley", "Coast"])
    row["AssessedBy_First"] = rng.choice(["Asha", "Peter", "Grace"])
    row["AssessedBy_Last"] = rng.choice(["Odhiambo", "Kariuki", "Wafula"])
    row["Signature"] = "" if rng.random() < 0.7 else "signed"
    row["DateOfBirth2"] = birth.isoformat()
    row["DateOfAssessment"] = assessed.isoformat()
    row["Relationship"] = rng.choices(
        ["Mother", "Father", "Grand Parent", "Other"], [0.82, 0.11, 0.04, 0.03])[0]
    row["Assessment"] = rng.choices(["Paid", "Needy", "Not Paid"], [0.78, 0.16, 0.06])[0]
    row["MedicalHistories_FormOfDelivery"] = rng.choices(
        ["Spontaneous Vaginal Delivery", "Cesarean Delivery",
         "Assisted Vaginal Delivery"], [0.85, 0.14, 0.01])[0]

    if is_stub:
        # A data-migration stub: identity typed, clinical form never touched.
        for item, default in FORM_DEFAULTS.items():
            row[column_for(item)] = default
        row["DXOTImpression"] = diagnosis if rng.random() < 0.6 else ""
        row["ChiefComplainConcernsExpectations"] = ""
        row["OTProblemsIdentified"] = ""
        row["InterventionPlan"] = ""
        row["HomeProgramme"] = ""
        for domain in ("FeedingEating", "GroomingDressingSkills", "Toileting",
                       "HygieneSkills", "CommunicationSkills", "PlayLeisure",
                       "School"):
            row[ADL + domain] = ""
        # These rows carry the almost-constant label that makes them dangerous.
        referral = "Yes"
        row["has_attendance_record"] = False
        for column in ("total_sessions", "first_visit", "last_visit",
                       "treatment_span_days", "days_since_last_visit",
                       "avg_days_between_visits", "likely_dropout"):
            row[column] = ""
    else:
        for item, options in OPTIONS.items():
            row[column_for(item)] = _severity_pick(rng, options, severity)

        row["DXOTImpression"] = diagnosis
        row["ChiefComplainConcernsExpectations"] = rng.choice([
            "The mother reports the child has not attained sitting.",
            "Child is hyperactive and has poor social interaction.",
            "Referred by paediatrician for delayed milestones.",
            "The mother reports the child cannot perform any ADLs.",
        ])
        row["OTProblemsIdentified"] = rng.choice([
            "Poor eye contact | Easily distracted", "Partial head and neck control",
            "ADLs performance bathing, grooming, dressing", "Delayed speech",
        ])
        row["InterventionPlan"] = rng.choice(
            ["Start occupational therapy", "Rehabilitative | Multidisciplinary",
             "NDT | Biomechanical"])
        row["HomeProgramme"] = rng.choice(
            ["Tummy time daily", "Sitting balance practice", "Pincer grasp play", ""])

        def adl_text() -> str:
            roll = rng.random()
            if roll < severity:
                return rng.choice(DEPENDENT_TEXT)
            if roll < severity + 0.15:
                return rng.choice(PARTIAL_TEXT)
            return rng.choice(INDEPENDENT_TEXT)

        # Whether the ADL block was completed is a property of the assessment,
        # not of each field: an assessor who fills feeding usually fills the
        # rest. Treating them independently makes complete records vanishingly
        # rare and starves the ADL targets.
        adl_recorded = rng.random() < 0.62
        for domain in ("FeedingEating", "GroomingDressingSkills", "Toileting"):
            row[ADL + domain] = adl_text() if adl_recorded else ""
        for domain in ("HygieneSkills", "CommunicationSkills", "PlayLeisure",
                       "School"):
            # The secondary domains are filled far less often, as in the real export.
            row[ADL + domain] = (adl_text()
                                 if adl_recorded and rng.random() < 0.3 else "")

        # Referral tracks severity, with real overlap - a perfectly separable
        # demo label would flatter the models rather than exercise them.
        referral = "Yes" if rng.random() < (0.12 + severity * 0.72) else "No"

        has_attendance = rng.random() < 0.33
        row["has_attendance_record"] = has_attendance
        if has_attendance:
            sessions = max(1, int(rng.lognormvariate(2.0, 0.9)))
            # Dropout is given plausible drivers - cost pressure and older
            # children - rather than being pure noise. Without any signal the
            # survival model scores below chance and looks broken when it is
            # only reporting, correctly, that invented data contains nothing.
            dropout_risk = 0.35
            if row["Assessment"] in ("Needy", "Not Paid"):
                dropout_risk += 0.28
            if age_months > 72:
                dropout_risk += 0.18
            if severity > 0.7:
                dropout_risk -= 0.12
            dropped = rng.random() < min(max(dropout_risk, 0.05), 0.9)
            since = rng.randint(95, 1400) if dropped else rng.randint(0, 60)
            # The survival model works on time-in-care, so the duration has to
            # carry the signal too. Event without duration leaves the Cox fit
            # with nothing to rank on and it scores around chance.
            span = max(1, int(rng.lognormvariate(6.4 - dropout_risk * 2.0, 0.7)))
            row["total_sessions"] = sessions
            row["first_visit"] = (assessed).isoformat()
            row["last_visit"] = (assessed + timedelta(days=span)).isoformat()
            row["treatment_span_days"] = span
            row["days_since_last_visit"] = since
            row["avg_days_between_visits"] = round(span / max(sessions, 1), 1)
            row["likely_dropout"] = since > 90
        else:
            for column in ("total_sessions", "first_visit", "last_visit",
                           "treatment_span_days", "days_since_last_visit",
                           "avg_days_between_visits", "likely_dropout"):
                row[column] = ""

    prefix = "IdentifiedNeedForOccupationalTherapy_"
    row[prefix + "ClearNeedForOTOccupationalNeedsIdentifed"] = "Yes"
    row[prefix + "InterventionToSupportWellnessAndorPreventDysfunction"] = "Yes"
    row[prefix + "NeedForOTIntervetionToRestoreimproveFunction"] = "Yes"
    row[prefix + "NeedForExtensiveOTIntervetionToImproveFunction"] = "Yes"
    row[prefix + "RefferalToFolowUpServiceAlsoRecommended"] = referral

    for flag, probability in [("Allergies", 0.04), ("SkinProblems", 0.01),
                              ("HearingProblems", 0.02), ("SpeakingProblems", 0.21),
                              ("PhysicalProblems", 0.11),
                              ("PsychologicalProblems", 0.03),
                              ("AnyOtherProblems", 0.01)]:
        row[flag] = "Yes" if rng.random() < probability else "No"

    row["Entry_Status"] = "Submitted"
    row["Entry_DateCreated"] = (assessed + timedelta(days=rng.randint(0, 5))).isoformat()
    return row


def generate(rows: int, stub_share: float, seed: int) -> list[dict]:
    rng = random.Random(seed)
    n_stub = int(rows * stub_share)
    flags = [True] * n_stub + [False] * (rows - n_stub)
    rng.shuffle(flags)
    return [build_row(rng, index, is_stub) for index, is_stub in enumerate(flags)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=700)
    parser.add_argument("--stub-share", type=float, default=0.35,
                        help="fraction that are untouched form defaults")
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--out", default="demo_dataset.csv")
    args = parser.parse_args()

    records = generate(args.rows, args.stub_share, args.seed)
    columns: list[str] = []
    for record in records:
        for key in record:
            if key not in columns:
                columns.append(key)

    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    stubs = int(args.rows * args.stub_share)
    print(f"Wrote {out} - {len(records)} synthetic records, {len(columns)} columns")
    print(f"  {stubs} are untouched form defaults, for the quality gate to quarantine")
    print(f"  {len(records) - stubs} are usable assessments")
    print("\nNo real child is described in this file.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
