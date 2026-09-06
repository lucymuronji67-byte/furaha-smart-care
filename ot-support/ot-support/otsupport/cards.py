"""Model cards.

A model that advises on children's care should not be deployable without a
written statement of what it was trained on, how well it does, and what it must
not be used for. Generating the card is part of training, not an afterthought.
"""
from __future__ import annotations

from pathlib import Path

from .models import SurvivalModel, TrainedModel
from .quality import QualityReport
from .targets import get as get_target

REPORTS = Path("reports")

INTENDED_USE = (
    "Decision support for a qualified occupational therapist. The model ranks and "
    "flags; the therapist decides. It is not a diagnostic instrument and must not "
    "be used to deny, delay, or ration access to assessment or therapy."
)

OUT_OF_SCOPE = [
    "Diagnosis of any condition.",
    "Autonomous decisions about a child's care, without a therapist in the loop.",
    "Use on a population unlike the training cohort without refitting and revalidation.",
    "Any use where the child or family is not aware the service uses automated support.",
]


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def render_card(
    model: TrainedModel | SurvivalModel,
    quality_report: QualityReport | None = None,
    site: str = "unknown",
) -> str:
    spec = get_target(model.target)
    lines: list[str] = []
    add = lines.append

    add(f"# Model card - {model.target}")
    add("")
    add(f"- **Site**: {site}")
    add(f"- **Trained**: {model.trained_on}")
    add(f"- **Target kind**: {spec.kind}")
    add("")
    add("## What this predicts")
    add("")
    add(spec.description)
    add("")

    add("## Intended use")
    add("")
    add(INTENDED_USE)
    add("")
    add("### Out of scope")
    add("")
    for item in OUT_OF_SCOPE:
        add(f"- {item}")
    add("")

    add("## Training data")
    add("")
    if isinstance(model, SurvivalModel):
        add(f"- Rows: {model.n_rows} (events: {model.n_events})")
        add(f"- Features: {len(model.feature_names)}")
    else:
        add(f"- Rows: {model.n_rows}")
        add(f"- Features: {model.n_features}")
        add(f"- Algorithm: {model.algorithm}")
    if quality_report:
        add(f"- Source rows before quality gate: {quality_report.n_rows}")
        for check in quality_report.checks:
            if check.level in {"fail", "warn"} and check.id in {"default_vector", "date_sanity"}:
                add(f"- Gate `{check.id}`: {check.message}")
    add("")

    add("## Performance")
    add("")
    if isinstance(model, SurvivalModel):
        add(f"- Concordance index: **{_fmt(model.c_index)}** (SD {_fmt(model.c_index_sd)})")
        add("- 0.5 is chance. Interpret this model as weak ranking evidence only.")
    else:
        add("| metric | value |")
        add("|---|---|")
        for key, value in model.metrics.items():
            add(f"| {key} | {_fmt(value)} |")
        add("")
        add("### Honest comparisons")
        add("")
        add("| reference | value | meaning |")
        add("|---|---|---|")
        base = model.baseline.get("pr_auc") or model.baseline.get("mae")
        perm = model.permutation.get("mean")
        p95 = model.permutation.get("p95")
        add(f"| always-predict-prior baseline | {_fmt(base)} | the floor any model must clear |")
        add(f"| shuffled-label null (mean) | {_fmt(perm)} | what this recipe scores on noise |")
        add(f"| shuffled-label null (95th pct) | {_fmt(p95)} | scores below this are not evidence |")
        add("")
        if model.candidates:
            add("### Candidates considered")
            add("")
            add("| model | headline |")
            add("|---|---|")
            metric = "pr_auc" if model.kind == "binary" else "spearman"
            for name, metrics in model.candidates.items():
                add(f"| {name} | {_fmt(metrics.get(metric))} |")
            add("")

    add("## What drives the prediction")
    add("")
    add("| feature | weight | direction |")
    add("|---|---|---|")
    for row in model.explanation[:12]:
        add(f"| {row['label']} | {_fmt(row['weight'])} | {row['direction']} |")
    add("")

    if model.notes:
        add("## Notes and caveats")
        add("")
        for note in model.notes:
            add(f"- {note}")
        add("")

    add("## Known limitations")
    add("")
    add("- Single site, single country. Generalisation is unproven.")
    add("- Sample sizes are small; confidence intervals are wide.")
    add(
        "- Clinical items and most labels are recorded on one form by one assessor "
        "at one visit, so agreement partly reflects that assessor's habits."
    )
    add("- Children not brought to the clinic are absent from the data entirely.")
    add("")
    return "\n".join(lines)


def write_card(
    model: TrainedModel | SurvivalModel,
    quality_report: QualityReport | None = None,
    site: str = "unknown",
    directory: Path = REPORTS,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"model_card_{model.target}.md"
    path.write_text(render_card(model, quality_report, site), encoding="utf-8")
    return path
