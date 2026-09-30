"""Command line interface.

    otsupport ingest  --source furaha_v1 --in data.csv
    otsupport profile --source furaha_v1
    otsupport train   --source furaha_v1 [--target referral]
    otsupport tune    --source furaha_v1 [--target referral]
    otsupport card    --source furaha_v1 --target referral
    otsupport adapters
    otsupport suggest --in new_clinic.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import pipeline
from . import targets as targets_mod
from .adapter import list_adapters, suggest_mapping
from .cards import write_card
from .models import MODEL_DIR, SurvivalModel, TrainedModel
from .quality import QualityReport


def _print(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def cmd_ingest(args) -> int:
    result = pipeline.ingest(args.input, args.source, deidentify_first=not args.keep_identifiers)
    print(result.report.render())
    _print("Ingest")
    print(f"canonical rows : {len(result.canonical)}")
    print(f"analysis rows  : {len(result.analysis)}  (quarantined {result.n_quarantined})")
    print(f"written to     : data/processed/{args.source}_*.parquet")
    if not result.report.ok():
        print(
            "\nGate reported failures. Quarantined rows are excluded from the analysis "
            "frame; review reports/quality_%s.json before trusting any model." % args.source
        )
    return 0


def cmd_profile(args) -> int:
    canonical, analysis = pipeline.load_processed(args.source)
    report_path = Path("reports") / f"quality_{args.source}.json"
    if report_path.exists():
        print(report_path.read_text(encoding="utf-8"))
    _print("Shape")
    print(f"canonical {canonical.shape}  analysis {analysis.shape}")
    return 0


def cmd_train(args) -> int:
    canonical, analysis = pipeline.load_processed(args.source)
    names = [args.target] if args.target else targets_mod.available()
    summary: dict[str, dict] = {}

    for name in names:
        _print(f"Training {name}")
        try:
            model = pipeline.train_target(analysis, canonical, name)
        except Exception as exc:
            print(f"  skipped: {exc}")
            summary[name] = {"error": str(exc)[:200]}
            continue
        if isinstance(model, SurvivalModel):
            print(f"  n={model.n_rows} events={model.n_events} c-index={model.c_index:.3f}")
            summary[name] = {"kind": "survival", "n": model.n_rows,
                             "events": model.n_events,
                             "c_index": round(model.c_index, 4)}
        else:
            metric = "pr_auc" if model.kind == "binary" else "spearman"
            print(f"  {model.algorithm}  n={model.n_rows}  {metric}={model.metrics.get(metric, 0):.3f}")
            print(f"  shuffled-label null: {model.permutation['mean']:.3f}")
            summary[name] = {
                "kind": model.kind, "algorithm": model.algorithm, "n": model.n_rows,
                "headline_metric": metric,
                "headline": round(model.metrics.get(metric, 0), 4),
                "shuffled_null": round(model.permutation["mean"], 4),
                "baseline": {k: round(v, 4) for k, v in model.baseline.items()},
            }
        path = write_card(model, site=args.source)
        print(f"  card -> {path}")

    # Written whether one target or all were trained, so the record on disk
    # always matches the models that exist.
    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    existing = {}
    summary_path = reports / "training_summary.json"
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing.update(summary)
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    _print("Summary")
    print(f"  {summary_path}")
    return 0


def cmd_tune(args) -> int:
    """Nested-CV search across model families.

    The printed score is from the outer loop, so it is not inflated by the inner
    loop's hyperparameter selection. Compare it against the shuffled-label null
    on the model card before believing any of it.
    """
    from . import features as featmod
    from . import tuning

    _, analysis = pipeline.load_processed(args.source)
    names = [args.target] if args.target else ["referral", "adl_high_support",
                                               "adl_support_level"]
    report: dict[str, list[dict]] = {}

    for name in names:
        spec = targets_mod.get(name)
        if spec.kind == "survival":
            print(f"  {name}: survival targets are not tuned by this command")
            continue
        X, y, numeric, categorical = featmod.prepare(analysis, spec)
        prep = featmod.build_preprocessor(numeric, categorical)
        kind = "binary" if spec.kind == "binary" else "count"

        _print(f"Tuning {name}  (n={len(X)}, p={len(numeric) + len(categorical)})")
        results = tuning.search_all(prep, X, y, kind=kind,
                                    families=args.families.split(",") if args.families else None)
        print(f"  {'family':16s} {'nested score':>13s} {'sd':>7s}")
        for result in results:
            print(f"  {result.family:16s} {result.outer_mean:13.4f} {result.outer_sd:7.3f}"
                  f"   {result.best_params}")
        report[name] = [r.as_row() for r in results]

    path = Path("reports") / "tuning_sweep.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _print("Saved")
    print(f"  {path}")
    return 0


def cmd_card(args) -> int:
    model = _load_model(args.target)
    path = write_card(model, site=args.source)
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_adapters(args) -> int:
    _print("Available adapters")
    for name in list_adapters():
        print(f"  {name}")
    _print("Available targets")
    for name in targets_mod.available():
        spec = targets_mod.get(name)
        print(f"  {name:20s} ({spec.kind})")
    return 0


def cmd_suggest(args) -> int:
    df = pd.read_csv(args.input, low_memory=False, nrows=500)
    suggestions = suggest_mapping(df)
    _print(f"Mapping suggestions for {args.input}")
    print("Review every line before writing an adapter. These are name-similarity")
    print("guesses; clinical meaning is not something to infer automatically.\n")
    for canonical, options in suggestions.items():
        if not options:
            continue
        best = ", ".join(f"{c} ({s:.2f})" for c, s in options)
        print(f"  {canonical:38s} <- {best}")
    return 0


def _load_model(target: str) -> TrainedModel | SurvivalModel:
    path = MODEL_DIR / f"{target}.joblib"
    if not path.exists():
        raise SystemExit(f"no trained model for '{target}'. run: otsupport train")
    import joblib
    return joblib.load(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="otsupport", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="raw export -> canonical + quality gate")
    p.add_argument("--source", required=True, help="adapter name")
    p.add_argument("--in", dest="input", required=True, help="path to raw CSV")
    p.add_argument("--keep-identifiers", action="store_true",
                   help="skip de-identification (not recommended)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("profile", help="show the quality gate report")
    p.add_argument("--source", required=True)
    p.set_defaults(func=cmd_profile)

    p = sub.add_parser("train", help="fit models and write model cards")
    p.add_argument("--source", required=True)
    p.add_argument("--target", help="single target (default: all)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("tune", help="nested-CV search across model families")
    p.add_argument("--source", required=True)
    p.add_argument("--target", help="single target (default: all tunable)")
    p.add_argument("--families", help="comma-separated subset, e.g. logistic_l2,hist_gb")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("card", help="print a model card")
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.set_defaults(func=cmd_card)

    p = sub.add_parser("adapters", help="list adapters and targets")
    p.set_defaults(func=cmd_adapters)

    p = sub.add_parser("suggest", help="propose a column mapping for a new dataset")
    p.add_argument("--in", dest="input", required=True)
    p.set_defaults(func=cmd_suggest)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
