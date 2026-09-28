"""End-to-end orchestration: raw export -> canonical -> gate -> models.

The single place that knows the order of operations. Both the CLI and the web
application call into here, so they cannot drift apart.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import quality, targets as targets_mod
from .adapter import Adapter
from .deident import deidentify, write_outputs
from .models import MODEL_DIR, SurvivalModel, TrainedModel, stub_contrast, train, train_survival
from .quality import QualityReport

DATA_DIR = Path("data")
PROCESSED = DATA_DIR / "processed"
REPORTS = Path("reports")


@dataclass
class IngestResult:
    canonical: pd.DataFrame
    analysis: pd.DataFrame
    report: QualityReport
    adapter: Adapter
    n_quarantined: int


def ingest(
    source_path: str | Path,
    adapter_name: str,
    deidentify_first: bool = True,
    save: bool = True,
) -> IngestResult:
    raw = pd.read_csv(source_path, low_memory=False)
    adapter = Adapter.load(adapter_name)

    if deidentify_first:
        result = deidentify(raw, adapter)
        if save:
            write_outputs(
                result,
                data_path=PROCESSED / f"{adapter.name}_deidentified.csv",
                id_map_path=DATA_DIR / "restricted" / f"{adapter.name}_id_map.csv",
                manifest_path=REPORTS / f"deident_{adapter.name}.json",
            )
        raw = result.data

    canonical = adapter.apply(raw)
    canonical = targets_mod.derive_targets(canonical)

    specs = [targets_mod.get(n) for n in targets_mod.available()]
    canonical, report = quality.run_gate(canonical, adapter.name, specs)
    analysis = quality.analysis_frame(canonical)
    if save:
        PROCESSED.mkdir(parents=True, exist_ok=True)

        # Keep ALL canonical records in the permanent processed dataset.
        # Rows rejected by the ML quality gate are quarantined from training
        # through analysis_frame(), not deleted from the master data.
        canonical.to_parquet(
            PROCESSED / f"{adapter.name}_canonical.parquet",
            index=False,
        )

        # Only quality-approved rows are used for ML.
        analysis.to_parquet(
            PROCESSED / f"{adapter.name}_analysis.parquet",
            index=False,
        )

        # Always keep the quality report so the administrator can see
        # why rows were quarantined.
        report.save(
            REPORTS / f"quality_{adapter.name}.json"
        )

    return IngestResult(
        canonical=canonical,
        analysis=analysis,
        report=report,
        adapter=adapter,
        n_quarantined=len(canonical) - len(analysis),
    )

def load_processed(adapter_name: str,
                   include_live: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historical batch plus anything recorded live since the last ingest.

    Live records are appended rather than merged: they are new children, not
    corrections to old ones. They are never quarantined, because a form default
    is an artifact of bulk migration and every live row was typed by an assessor.
    """
    canonical = pd.read_parquet(PROCESSED / f"{adapter_name}_canonical.parquet")
    analysis = pd.read_parquet(PROCESSED / f"{adapter_name}_analysis.parquet")

    if include_live:
        try:
            from app import live as live_store

            extra = live_store.export_canonical()
        except Exception:
            extra = None
        if extra is not None and len(extra):
            extra = extra.loc[~extra["child.id"].isin(canonical["child.id"])]
            if len(extra):
                canonical = pd.concat([canonical, extra], ignore_index=True)
                analysis = pd.concat([analysis, extra], ignore_index=True)

    return canonical, analysis


def train_target(
    analysis: pd.DataFrame,
    canonical: pd.DataFrame,
    target_name: str,
    save: bool = True,
) -> TrainedModel | SurvivalModel:
    spec = targets_mod.get(target_name)

    if spec.kind == "survival":
        model = train_survival(analysis, spec)
    else:
        blocked = quality.check_leakage(
            analysis,
            spec,
            [
                c
                for c in analysis.columns
                if c.startswith(("perf.", "adl.", "summary."))
            ],
            QualityReport(source="training", n_rows=len(analysis)),
        )

        # Do not allow guardian relationship to be used as a prediction feature.
        blocked = sorted(
            set(blocked) | {"child.guardian_relationship"}
        )

        model = train(
            analysis,
            spec,
            blocked=blocked,
        )
        contrast = stub_contrast(analysis, canonical, spec)
        model.notes.append(
            "Quarantine contrast - "
            + ", ".join(f"{k}={v}" for k, v in contrast.items())
        )

    if save:
        model.save(MODEL_DIR)
    return model


def train_all(analysis: pd.DataFrame, canonical: pd.DataFrame) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for name in targets_mod.available():
        try:
            model = train_target(analysis, canonical, name)
            if isinstance(model, SurvivalModel):
                summary[name] = {
                    "kind": "survival", "n": model.n_rows, "events": model.n_events,
                    "c_index": round(model.c_index, 4),
                }
            else:
                summary[name] = {
                    "kind": model.kind, "algorithm": model.algorithm, "n": model.n_rows,
                    **{k: round(v, 4) for k, v in model.metrics.items()},
                }
        except Exception as exc:
            summary[name] = {"error": str(exc)[:200]}
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
