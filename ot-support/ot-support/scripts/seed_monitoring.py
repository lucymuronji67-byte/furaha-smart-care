"""Seed the monitoring store with SYNTHETIC engagement data.

Nothing here is real. It exists so the monitoring half of the application can be
demonstrated before any caregiver has logged anything, and so the engagement
signals have something to compute over.

    python scripts/seed_monitoring.py --children 14 --weeks 10 --reset

Real deployments should never run this against a live database; `--reset`
deletes every row in the monitoring tables.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db  # noqa: E402

ACTIVITIES = {
    "gross_motor": [
        "Supported sitting practice on the floor, 10 min",
        "Tummy time with toy reaching, 8 min",
        "Standing at a low table with support, 10 min",
        "Assisted walking across the room, 5 laps",
    ],
    "fine_motor": [
        "Pincer grasp practice with beans, 10 min",
        "Stacking blocks, 10 min",
        "Scribbling with a thick crayon, 8 min",
    ],
    "sensory": [
        "Deep pressure massage before bed, 5 min",
        "Textured play with rice and sand, 10 min",
        "Swinging in a bedsheet hammock, 6 min",
    ],
    "adl": [
        "Self-feeding practice with a spoon at lunch",
        "Pulling trousers up with help at dressing",
        "Potty sitting routine after meals",
    ],
    "play": ["Turn-taking game with a sibling, 10 min"],
    "communication": ["Naming objects during bath time"],
}

# Engagement archetypes seen in real programmes.
PROFILES = [
    ("on track", 0.90, 0),
    ("on track", 0.82, 1),
    ("partial", 0.60, 3),
    ("partial", 0.55, 5),
    ("struggling", 0.30, 8),
    ("silent", 0.20, 34),
    ("silent", 0.10, 47),
    ("never logged", 0.0, None),
]


def seed(n_children: int, weeks: int, reset: bool, seed_value: int = 42) -> None:
    rng = random.Random(seed_value)
    db.init_db()

    if reset:
        with db.connect() as conn:
            for table in ("activity_log", "adl_checkin", "home_programme"):
                conn.execute(f"DELETE FROM {table}")
        print("monitoring tables cleared")

    analysis_path = Path("data/processed/furaha_v1_analysis.parquet")
    if not analysis_path.exists():
        raise SystemExit("run `otsupport ingest` first - no analysis frame found")
    frame = pd.read_parquet(analysis_path)

    # Prefer children who actually have an attendance history; they are the ones
    # a clinic would realistically be monitoring.
    if "outcome.has_attendance" in frame.columns:
        frame = frame.sort_values("outcome.has_attendance", ascending=False)
    child_ids = frame["child.id"].head(n_children).tolist()

    today = date.today()
    total_logs = 0
    total_checkins = 0

    for index, child_id in enumerate(child_ids):
        status, adherence, silent_days = PROFILES[index % len(PROFILES)]

        domains = rng.sample(list(ACTIVITIES), k=rng.randint(2, 3))
        programmes: list[tuple[int, int]] = []
        for domain in domains:
            activity = rng.choice(ACTIVITIES[domain])
            target = rng.choice([3, 5, 7])
            programme_id = db.add_programme(child_id, activity, domain, target,
                                            "Seeded (demo)")
            programmes.append((programme_id, target))

        if status == "never logged":
            continue

        # Each programme is logged against its own weekly target, so observed
        # adherence lands near the archetype instead of being divided across
        # every programme the child is on.
        for programme_id, target in programmes:
            daily_rate = min(target / 7.0, 1.0) * adherence
            for day_offset in range(weeks * 7):
                if silent_days is not None and day_offset < silent_days:
                    continue  # the recent silence that makes this child a flag
                if rng.random() > daily_rate:
                    continue
                log_date = today - timedelta(days=day_offset)
                completed = rng.random() < 0.88
                db.log_activity(
                    child_id, programme_id, log_date.isoformat(), completed,
                    difficulty=rng.randint(1, 5) if completed else None,
                    minutes=rng.choice([5, 8, 10, 12, 15]) if completed else None,
                    note=rng.choice(["", "", "went well", "child was tired", "needed help"]),
                )
                total_logs += 1

        # Monthly ADL check-ins, most children improving slowly.
        for month in range(max(1, weeks // 4)):
            check_date = today - timedelta(days=30 * (weeks // 4 - month))
            for domain in ("feeding", "dressing", "toileting"):
                base = rng.choice([1, 2, 2])
                improvement = 1 if (adherence > 0.7 and month > 0 and rng.random() < 0.5) else 0
                db.log_adl_checkin(child_id, check_date.isoformat(), domain,
                                   max(0, base - improvement), "")
                total_checkins += 1

    stats = db.stats()
    print(f"seeded {len(child_ids)} children")
    print(f"  programmes    : {stats['programmes']}")
    print(f"  activity logs : {stats['activity_logs']}")
    print(f"  adl check-ins : {stats['adl_checkins']}")
    print("\nengagement spread now visible on the dashboard:")
    for row in sorted(db.cohort_engagement(), key=lambda r: r["status"]):
        adherence_pct = (f"{row['adherence'] * 100:.0f}%"
                         if row["adherence"] is not None else "  - ")
        print(f"  {row['child_id']:20s} {row['status']:14s} adherence {adherence_pct:>5s}"
              f"  last log {row['days_since_log']} d ago"
              if row["days_since_log"] is not None else
              f"  {row['child_id']:20s} {row['status']:14s} never logged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--children", type=int, default=14)
    parser.add_argument("--weeks", type=int, default=10)
    parser.add_argument("--reset", action="store_true", help="delete existing monitoring rows")
    args = parser.parse_args()
    seed(args.children, args.weeks, args.reset)
