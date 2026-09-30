"""De-identification.

Runs before anything else touches the data. Direct identifiers are stripped and
replaced by a salted pseudonym; the re-identification map is written to a
separate file so it can be held under different access control from the
modelling data (and excluded from version control).
"""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from .adapter import Adapter

SALT_FILE = Path("data/.deident_salt")


@dataclass
class DeidentResult:
    data: pd.DataFrame
    id_map: pd.DataFrame
    dropped_columns: list[str]
    n_rows: int

    def summary(self) -> dict:
        return {
            "rows": self.n_rows,
            "identifier_columns_removed": len(self.dropped_columns),
            "columns_removed": self.dropped_columns,
        }


def _load_or_create_salt(salt_path: Path = SALT_FILE) -> str:
    """A persistent salt keeps pseudonyms stable across re-runs.

    Without stability, the same child would get a different pseudonym on every
    ingest and longitudinal linkage would be impossible.
    """
    salt_path.parent.mkdir(parents=True, exist_ok=True)
    if salt_path.exists():
        return salt_path.read_text(encoding="utf-8").strip()
    salt = secrets.token_hex(32)
    salt_path.write_text(salt, encoding="utf-8")
    return salt


def pseudonymise(value: str, salt: str, prefix: str = "OT") -> str:
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:12].upper()}"


def deidentify(
    df: pd.DataFrame,
    adapter: Adapter,
    salt_path: Path = SALT_FILE,
    extra_pii: list[str] | None = None,
) -> DeidentResult:
    """Strip direct identifiers, returning safe data plus a separate ID map."""
    salt = _load_or_create_salt(salt_path)
    working = df.copy()

    source_ids = (
        working[adapter.id_column].astype(str)
        if adapter.id_column in working.columns
        else pd.Series(working.index.astype(str), index=working.index)
    )
    pseudo = source_ids.map(lambda v: pseudonymise(v, salt))

    pii = list(adapter.pii_columns) + list(extra_pii or [])
    present = [c for c in pii if c in working.columns]

    # The ID map is the only place the link survives. Keep names in it so a
    # clinician can still act on a flagged child - that is the point of the map.
    id_map = pd.DataFrame({"pseudonym": pseudo, "source_id": source_ids})
    for col in present:
        id_map[col] = working[col]

    working = working.drop(columns=present)
    working[adapter.id_column] = pseudo

    return DeidentResult(
        data=working,
        id_map=id_map,
        dropped_columns=present,
        n_rows=len(working),
    )


def write_outputs(
    result: DeidentResult,
    data_path: Path,
    id_map_path: Path,
    manifest_path: Path | None = None,
) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    id_map_path.parent.mkdir(parents=True, exist_ok=True)
    result.data.to_csv(data_path, index=False)
    result.id_map.to_csv(id_map_path, index=False)
    if manifest_path:
        manifest = {
            "generated_on": date.today().isoformat(),
            "rows": result.n_rows,
            "identifiers_removed": result.dropped_columns,
            "data_file": str(data_path),
            "id_map_file": str(id_map_path),
            "warning": (
                "The ID map re-identifies children. Store under access control "
                "separate from the modelling data and never commit it."
            ),
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
