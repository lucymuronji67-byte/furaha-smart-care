"""Scoring a single child, with a per-child explanation.

A probability alone is not decision support. Every prediction returned here
carries the specific features that drove it for this child, so a therapist can
agree or disagree with the reasoning rather than with a number.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import features as featmod
from .models import MODEL_DIR, SurvivalModel, TrainedModel
from .targets import get as get_target


@dataclass
class Contribution:
    label: str
    value: float
    effect: float

    @property
    def direction(self) -> str:
        return "raises" if self.effect > 0 else "lowers"


@dataclass
class Prediction:
    target: str
    kind: str
    headline: str
    score: float
    band: str
    contributions: list[Contribution]
    caveat: str = ""


def _band(probability: float) -> str:
    if probability >= 0.75:
        return "high"
    if probability >= 0.45:
        return "moderate"
    return "low"


class Scorer:
    """Loads whatever models exist and scores canonical rows against them."""

    def __init__(self, directory: Path = MODEL_DIR):
        self.directory = Path(directory)
        self.models: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        self.models = {}
        if not self.directory.exists():
            return
        for path in sorted(self.directory.glob("*.joblib")):
            try:
                self.models[path.stem] = joblib.load(path)
            except Exception:
                continue

    @property
    def available(self) -> list[str]:
        return sorted(self.models)

    # -- explanation ------------------------------------------------------
    def _linear_contributions(self, model: TrainedModel, row: pd.DataFrame,
                              top_k: int = 6) -> list[Contribution]:
        pipeline = model.pipeline
        prep = pipeline.named_steps["prep"]
        estimator = pipeline.named_steps["model"]
        if not hasattr(estimator, "coef_"):
            return []
        design = prep.transform(row[model.numeric + model.categorical])
        coefs = np.ravel(estimator.coef_)
        effects = np.ravel(design)[: len(coefs)] * coefs
        names = list(prep.get_feature_names_out())
        pairs = [
            Contribution(featmod.pretty_name(n), float(v), float(e))
            for n, v, e in zip(names, np.ravel(design), effects)
            if abs(e) > 1e-6
        ]
        pairs.sort(key=lambda c: abs(c.effect), reverse=True)
        return pairs[:top_k]

    # -- scoring ----------------------------------------------------------
    def score(self, row: pd.DataFrame) -> list[Prediction]:
        row = featmod.add_domain_summaries(featmod.add_milestone_features(row))
        out: list[Prediction] = []

        for name, model in self.models.items():
            try:
                spec = get_target(name)
            except KeyError:
                continue

            if isinstance(model, SurvivalModel):
                out.append(self._score_survival(model, row, spec))
                continue

            frame = row.reindex(columns=model.numeric + model.categorical)
            for col in model.numeric:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            for col in model.categorical:
                frame[col] = frame[col].astype("string").fillna("unknown")

            if model.kind == "binary":
                probability = float(model.pipeline.predict_proba(frame)[0, 1])
                out.append(Prediction(
                    target=name, kind="binary",
                    headline=f"{probability:.0%}",
                    score=probability, band=_band(probability),
                    contributions=self._linear_contributions(model, frame),
                    caveat=self._caveat(model),
                ))
            else:
                value = float(model.pipeline.predict(frame)[0])
                out.append(Prediction(
                    target=name, kind="count",
                    headline=f"{value:.1f} of 3 domains",
                    score=value,
                    band=_band(min(value / 3.0, 1.0)),
                    contributions=self._linear_contributions(model, frame),
                    caveat=self._caveat(model),
                ))
        return out

    def _score_survival(self, model: SurvivalModel, row: pd.DataFrame,
                        spec) -> Prediction:
        # Use the columns the preprocessor was fitted on. Re-deriving them from a
        # single row lets the coverage filter drop everything that happens to be
        # blank for this child, and the transform then fails on missing columns.
        numeric = model.numeric or []
        categorical = model.categorical or []
        if not numeric:
            numeric, categorical = featmod.select_features(row, spec, min_coverage=0.0)
        frame = row.reindex(columns=numeric + categorical)
        for col in numeric:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        for col in categorical:
            frame[col] = frame[col].astype("string").fillna("unknown")
        try:
            design = model.preprocessor.transform(frame)
            names = list(model.preprocessor.get_feature_names_out())
            design_df = pd.DataFrame(design, columns=names).reindex(
                columns=model.feature_names, fill_value=0.0)
            hazard = float(model.fitter.predict_partial_hazard(design_df).iloc[0])
        except Exception:
            hazard = float("nan")

        # Partial hazard is relative to the cohort baseline of 1.0.
        if np.isnan(hazard):
            band, headline = "unknown", "not scoreable"
            normalised = 0.0
        else:
            normalised = float(np.clip(np.log(max(hazard, 1e-6)) / 2.0 + 0.5, 0, 1))
            band = _band(normalised)
            headline = f"{hazard:.2f}x cohort baseline"

        contributions = [
            Contribution(r["label"], 0.0, r["weight"]) for r in model.explanation[:6]
        ]
        return Prediction(
            target=model.target, kind="survival", headline=headline,
            score=normalised, band=band, contributions=contributions,
            caveat=(f"Weak ranking evidence only (c-index {model.c_index:.2f}, "
                    f"n={model.n_rows}). Use to prioritise follow-up calls, "
                    f"never to withdraw care."),
        )

    def _caveat(self, model: TrainedModel) -> str:
        null = model.permutation.get("p95")
        metric = "pr_auc" if model.kind == "binary" else "spearman"
        score = model.metrics.get(metric, 0.0)
        if null is not None and score <= null:
            return ("This model does not beat its own shuffled-label null. "
                    "Treat the output as uninformative.")
        if model.kind == "binary":
            return (f"Cross-validated ROC-AUC {model.metrics.get('roc_auc', 0):.2f} "
                    f"on n={model.n_rows}. Supports a therapist's judgement; "
                    f"does not replace it.")
        return (f"Cross-validated Spearman {model.metrics.get('spearman', 0):.2f} "
                f"on n={model.n_rows}.")


def blank_assessment() -> dict[str, Any]:
    """An empty canonical row for the manual assessment form."""
    from . import schema
    row: dict[str, Any] = {c: np.nan for c in schema.all_performance_columns()}
    row.update({c: np.nan for c in schema.all_adl_columns()})
    row.update({c: False for c in schema.all_dx_columns()})
    row.update({c: False for c in schema.all_flag_columns()})
    row["child.age_months"] = np.nan
    row["child.guardian_relationship"] = "Mother"
    row["child.delivery_mode"] = "Spontaneous Vaginal Delivery"
    row["child.payment_status"] = "Paid"
    return row
