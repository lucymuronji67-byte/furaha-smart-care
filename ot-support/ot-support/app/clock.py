"""Clinic-local time.

Every "days since last visit" and "has this family gone quiet" calculation is a
date subtraction, so the definition of *today* decides whether the triage
worklist is right. On a server in a different timezone from the clinic, the
naive `date.today()` is wrong for several hours a day - which is exactly the
window a morning worklist is read in.

Set OTSUPPORT_TZ to the clinic's timezone (e.g. Africa/Nairobi). Falls back to
the machine's local time, which is correct for a laptop sitting in the clinic.
"""
from __future__ import annotations

import os
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ENV_VAR = "OTSUPPORT_TZ"


def zone() -> timezone | ZoneInfo | None:
    name = os.environ.get(ENV_VAR, "").strip()
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        # A misconfigured timezone must not take the clinic offline; local time
        # is a defensible fallback and the setting is visible in the interface.
        return None


def now() -> datetime:
    tz = zone()
    return datetime.now(tz) if tz else datetime.now()


def today() -> date:
    return now().date()


def stamp() -> str:
    """Second-resolution timestamp for audit rows and record keeping."""
    return now().isoformat(timespec="seconds")


def days_since(value: str | date | None) -> int | None:
    """Whole days from an ISO date to the clinic's today."""
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value[:10])
        except ValueError:
            return None
    return (today() - value).days


def describe() -> str:
    name = os.environ.get(ENV_VAR, "").strip()
    if not name:
        return "server local time (OTSUPPORT_TZ not set)"
    return name if zone() else f"{name} (unknown - using server local time)"
