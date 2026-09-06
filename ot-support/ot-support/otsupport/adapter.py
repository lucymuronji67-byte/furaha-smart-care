"""Declarative adapter engine: source dataset -> canonical schema.

Onboarding a new clinic means writing one YAML file. No Python changes, and
nothing downstream ever learns a source column name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import schema
from .normalizers import apply_normalizer

ADAPTER_DIR = Path(__file__).parent / "adapters"


class AdapterError(RuntimeError):
    pass


@dataclass
class FieldMap:
    to: str
    source: str | None = None
    normalize: str | None = None
    values: dict[str, Any] | None = None
    default: Any = None

    def resolve(self, raw: Any) -> Any:
        if self.values is not None:
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                return self.default
            key = str(raw).strip()
            if key in self.values:
                return self.values[key]
            # Case-insensitive second pass: clinics vary capitalisation freely.
            lowered = {str(k).strip().lower(): v for k, v in self.values.items()}
            hit = lowered.get(key.lower())
            return hit if hit is not None else self.default
        if self.normalize:
            return apply_normalizer(self.normalize, raw)
        return raw


@dataclass
class MultiLabelMap:
    source: str
    normalize: str
    prefix: str
    codes: list[str]


@dataclass
class Adapter:
    name: str
    site: str
    id_column: str
    fields: list[FieldMap] = field(default_factory=list)
    multilabel: list[MultiLabelMap] = field(default_factory=list)
    pii_columns: list[str] = field(default_factory=list)
    derived: list[dict] = field(default_factory=list)
    notes: str = ""

    # -- loading ----------------------------------------------------------
    @classmethod
    def load(cls, name_or_path: str | Path) -> "Adapter":
        path = Path(name_or_path)
        if not path.exists():
            path = ADAPTER_DIR / f"{name_or_path}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in ADAPTER_DIR.glob("*.yaml"))
            raise AdapterError(
                f"adapter '{name_or_path}' not found. available: {available}"
            )
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            name=spec["source"],
            site=spec.get("site", spec["source"]),
            id_column=spec["identity"]["id_column"],
            fields=[
                FieldMap(
                    to=f["to"],
                    source=f.get("from"),
                    normalize=f.get("normalize"),
                    values=f.get("values"),
                    default=f.get("default"),
                )
                for f in spec.get("fields", [])
            ],
            multilabel=[
                MultiLabelMap(
                    source=m["from"],
                    normalize=m["normalize"],
                    prefix=m["prefix"],
                    codes=m["codes"],
                )
                for m in spec.get("multilabel", [])
            ],
            pii_columns=spec.get("pii_columns", []),
            derived=spec.get("derived", []),
            notes=spec.get("notes", ""),
        )

    # -- application ------------------------------------------------------
    def validate_against(self, df: pd.DataFrame) -> list[str]:
        """Return human-readable problems with applying this adapter to df."""
        problems: list[str] = []
        if self.id_column not in df.columns:
            problems.append(f"missing id column '{self.id_column}'")
        for fm in self.fields:
            if fm.source and fm.source not in df.columns:
                problems.append(f"missing source column '{fm.source}' -> {fm.to}")
        for ml in self.multilabel:
            if ml.source not in df.columns:
                problems.append(f"missing multilabel source '{ml.source}'")
        return problems

    def apply(self, df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
        problems = self.validate_against(df)
        if problems and strict:
            raise AdapterError("adapter/source mismatch:\n  " + "\n  ".join(problems))

        out = pd.DataFrame(index=df.index)
        if self.id_column in df.columns:
            out["child.id"] = df[self.id_column].astype(str)
        else:
            out["child.id"] = df.index.astype(str)
        out["child.site"] = self.site
        out["qa.source"] = self.name

        for fm in self.fields:
            if fm.source and fm.source in df.columns:
                out[fm.to] = df[fm.source].map(fm.resolve)
                # Retain the original category for categorical clinical items.
                # Severity mapping is lossy by design (Hypotonic and Hypertonic
                # are both severity 1.0), and form-default detection has to run
                # on the value the assessor actually saw on screen.
                if fm.values is not None and fm.to.startswith("perf."):
                    out[f"raw.{fm.to}"] = df[fm.source].map(
                        lambda v: None if pd.isna(v) else str(v).strip()
                    )
            else:
                out[fm.to] = fm.default

        for ml in self.multilabel:
            if ml.source not in df.columns:
                for code in ml.codes:
                    out[f"{ml.prefix}{code}"] = False
                continue
            labels = df[ml.source].map(lambda v: apply_normalizer(ml.normalize, v))
            for code in ml.codes:
                out[f"{ml.prefix}{code}"] = labels.map(
                    lambda xs, c=code: c in (xs or [])
                )

        for spec in self.derived:
            out[spec["to"]] = _derive(spec, out, df)

        # Numeric coercion for the ordered clinical blocks.
        for col in schema.all_performance_columns() + schema.all_adl_columns():
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        return out


# ---------------------------------------------------------------------------
# Derived-column operations
# ---------------------------------------------------------------------------

def _derive(spec: dict, out: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    op = spec["op"]
    args = spec.get("args", {})

    def col(ref: str) -> pd.Series:
        if ref in out.columns:
            return out[ref]
        if ref in source.columns:
            return source[ref]
        return pd.Series(np.nan, index=out.index)

    if op == "months_between":
        start = pd.to_datetime(col(args["start"]), errors="coerce")
        end = pd.to_datetime(col(args["end"]), errors="coerce")
        months = (end - start).dt.days / 30.437
        # Negative or implausible ages are data-entry errors, not infants.
        return months.where((months >= 0) & (months <= 264))

    if op == "days_between":
        start = pd.to_datetime(col(args["start"]), errors="coerce")
        end = pd.to_datetime(col(args["end"]), errors="coerce")
        return (end - start).dt.days

    if op == "threshold":
        values = pd.to_numeric(col(args["column"]), errors="coerce")
        result = values > float(args["above"])
        return result.where(values.notna())

    if op == "not_null":
        return col(args["column"]).notna()

    if op == "constant":
        return pd.Series(args["value"], index=out.index)

    raise AdapterError(f"unknown derived op '{op}'")


def list_adapters() -> list[str]:
    return sorted(p.stem for p in ADAPTER_DIR.glob("*.yaml"))


def suggest_mapping(df: pd.DataFrame, top_k: int = 3) -> dict[str, list[tuple[str, float]]]:
    """Propose source columns for each canonical field, for a human to approve.

    Name similarity only - deliberately a suggestion, never an automatic
    mapping. Clinical meaning is not something to guess at.
    """
    from rapidfuzz import fuzz

    targets = schema.all_performance_columns() + schema.all_adl_columns()
    suggestions: dict[str, list[tuple[str, float]]] = {}
    for target in targets:
        leaf = target.split(".")[-1].replace("_", " ")
        scored = [
            (c, fuzz.token_set_ratio(leaf, c.replace("_", " ").lower()) / 100.0)
            for c in df.columns
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        suggestions[target] = [s for s in scored[:top_k] if s[1] > 0.55]
    return suggestions
