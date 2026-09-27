"""Build a shareable zip of the source, with no patient data in it.

An **allowlist**, deliberately. A denylist is the wrong shape for this job: it
fails open, so the day someone adds `data/export_2026.csv` it ships silently.
This lists what goes in, and everything else is excluded by not being named.

The zip contains no real clinical record, no identifiers, no database, no
password hash, no session secret and no pseudonym salt. It contains a generator
for synthetic data, so the recipient can run the whole system end to end without
being sent anything about a real child.

    python scripts/package_release.py --out ot-support.zip
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

# Only these reach the archive.
INCLUDE_DIRS = {
    "otsupport": {".py", ".yaml"},
    "app": {".py", ".html", ".css"},
    "docs": {".md"},
    "tests": {".py"},
    "scripts": {".py"},
    "deploy": {"", ".conf"},          # Caddyfile has no extension
}

INCLUDE_FILES = [
    "README.md", "SETUP.md", "requirements.txt", ".gitignore",
    "Dockerfile", "docker-compose.yml", ".env.example",
]

# Anything matching these never ships, whatever else the rules say. This is a
# second line of defence, not the primary one.
FORBIDDEN = [
    re.compile(r"furaha_combined_modeling_dataset", re.I),
    re.compile(r"id_map", re.I),
    re.compile(r"\.sqlite3"),
    re.compile(r"deident_salt"),
    re.compile(r"session_secret"),
    re.compile(r"\.parquet$"),
    re.compile(r"deidentified", re.I),
    re.compile(r"restricted"),
    re.compile(r"__pycache__"),
    re.compile(r"\.env$"),
    re.compile(r"clinic_export", re.I),
    re.compile(r"backups?/"),
]

# Strings that would indicate a real record or a credential slipped through.
CONTENT_ALARMS = [
    (re.compile(r"OccupationalPerformanceAreas_\w+,"), "looks like a raw clinic export"),
    (re.compile(r"pbkdf2_sha256\$"), "contains a password hash"),
    (re.compile(r"\botk_[A-Za-z0-9_-]{20,}"), "contains an API key"),
]


def _forbidden(relative: str) -> str | None:
    for pattern in FORBIDDEN:
        if pattern.search(relative.replace("\\", "/")):
            return pattern.pattern
    return None


def collect(root: Path) -> list[Path]:
    chosen: list[Path] = []

    for name in INCLUDE_FILES:
        path = root / name
        if path.exists():
            chosen.append(path)

    for directory, suffixes in INCLUDE_DIRS.items():
        base = root / directory
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in suffixes:
                continue
            chosen.append(path)

    return chosen


def audit(root: Path, paths: list[Path]) -> list[str]:
    """Refuse to build if anything looks like real data or a secret."""
    problems: list[str] = []
    for path in paths:
        relative = str(path.relative_to(root))
        reason = _forbidden(relative)
        if reason:
            problems.append(f"{relative}: matches forbidden pattern /{reason}/")
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern, description in CONTENT_ALARMS:
            # The packaging script names these patterns itself; that is not a leak.
            if path.name == "package_release.py":
                continue
            if pattern.search(text):
                problems.append(f"{relative}: {description}")
    return problems


def build(root: Path, out: Path) -> None:
    paths = collect(root)
    problems = audit(root, paths)
    if problems:
        print("REFUSING TO BUILD - the archive would contain:")
        for problem in problems:
            print(f"  {problem}")
        raise SystemExit(1)

    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.stem
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, f"{stem}/{path.relative_to(root)}")
        # Empty directories the app expects to exist.
        for placeholder in ("data", "models", "reports"):
            archive.writestr(
                f"{stem}/{placeholder}/.gitkeep",
                "# created by the packager; runtime files live here\n")

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    size_kb = out.stat().st_size / 1024

    print(f"Built {out}  ({size_kb:.0f} KB, {len(paths)} files)")
    print(f"SHA-256 {digest}")
    print("\nExcluded, by not being on the allowlist:")
    print("  the clinic export, the re-identification map, every database,")
    print("  the pseudonym salt, the session secret, trained models and reports.")
    print("\nThe recipient generates their own synthetic data:")
    print("  python scripts/make_demo_data.py --rows 700 --out demo_dataset.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="ot-support.zip")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    build(Path(args.root).resolve(), Path(args.out).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
