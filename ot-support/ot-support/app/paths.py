"""Where runtime state lives.

Split from the processed-data directory on purpose. The parquet files produced by
`otsupport ingest` are inputs the tests legitimately read; the live database, the
monitoring database and the session secret are things the tests must never touch,
because a test run that writes to them leaves accounts and records behind in a
real deployment.

That is not hypothetical: the test suite previously created admin accounts in the
production database, which silently locked a fresh install behind a login nobody
had the password for. Setting OTSUPPORT_DB_DIR redirects exactly those files.
"""
from __future__ import annotations

import os
from pathlib import Path

DB_DIR_VAR = "OTSUPPORT_DB_DIR"
DEFAULT_DIR = Path("data")


def db_dir() -> Path:
    """Directory for the live and monitoring databases and the session secret."""
    configured = os.environ.get(DB_DIR_VAR, "").strip()
    return Path(configured) if configured else DEFAULT_DIR


def db_path(filename: str) -> Path:
    return db_dir() / filename


def is_redirected() -> bool:
    return bool(os.environ.get(DB_DIR_VAR, "").strip())
