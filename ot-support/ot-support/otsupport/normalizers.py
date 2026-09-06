"""Value normalizers referenced by name from adapter YAML.

Clinic data is entered by humans under time pressure. These functions absorb
the resulting variance ("Depedent", "depedent", "on diapers") so that the
canonical layer stays clean. Each normalizer is registered by name so a new
dataset can reference it from YAML without touching Python.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd

from .schema import DX_CODES

REGISTRY: dict[str, Callable] = {}


def register(name: str):
    def _wrap(fn):
        REGISTRY[name] = fn
        return fn
    return _wrap


def _clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


# ---------------------------------------------------------------------------
# Scalar normalizers
# ---------------------------------------------------------------------------

@register("passthrough")
def norm_passthrough(value: Any, **_) -> Any:
    text = _clean(value)
    return text or None


@register("yesno")
def norm_yesno(value: Any, **_) -> bool | None:
    text = _clean(value).lower()
    if text in {"yes", "y", "true", "1"}:
        return True
    if text in {"no", "n", "false", "0"}:
        return False
    return None


@register("numeric")
def norm_numeric(value: Any, **_) -> float | None:
    text = _clean(value).replace(",", "")
    if not text:
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group()) if match else None


@register("date")
def norm_date(value: Any, **_) -> pd.Timestamp | None:
    text = _clean(value)
    if not text:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed):
        return None
    # Guard against data-entry slips that place records outside plausible range.
    latest = pd.Timestamp.now().normalize() + pd.offsets.Day(1)
    if not (pd.Timestamp("1980-01-01") <= parsed <= latest):
        return None
    return parsed


# ---------------------------------------------------------------------------
# ADL dependence: ordered 0 independent -> 2 fully dependent
# ---------------------------------------------------------------------------

_DEPENDENCE_PATTERNS: list[tuple[str, int]] = [
    # order matters - most specific first
    (r"\bmin(imal)?\s*(assist|support|help)", 1),
    (r"\bpartial", 1),
    (r"\bsome\s+(assist|support|help)", 1),
    (r"\bwith\s+(assist|support|help|supervision)", 1),
    (r"\bsupervis", 1),
    (r"\bprompt", 1),
    (r"\bdiaper", 2),
    (r"\bnapp?y", 2),
    (r"\bdepend", 2),          # catches depedent / dependant / dependent
    (r"\bdepede?nt", 2),
    (r"\btotal\s*(assist|care)", 2),
    (r"\bfully?\s+assisted", 2),
    (r"\bnot\s+(able|achieved|independent)", 2),
    (r"\bunable", 2),
    (r"\bcaregiver", 2),
    (r"\bindepend", 0),
    (r"\bachiev", 0),
    (r"\bself[- ]?feed", 0),
    (r"\bnormal", 0),
    (r"\bage\s*appropriate", 0),
]


@register("dependence")
def norm_dependence(value: Any, **_) -> int | None:
    """Map free-text ADL status onto an ordered dependence level."""
    text = _clean(value).lower()
    if not text:
        return None
    # "independent" must beat "dependent" - it contains it as a substring.
    if re.search(r"\bindepend|\bindepend[ae]nt|\bself[- ]?(feed|care|dress)", text):
        if not re.search(r"\bnot\s+independ|\bnon[- ]?independ", text):
            return 0
    for pattern, level in _DEPENDENCE_PATTERNS:
        if re.search(pattern, text):
            return level
    return None


# ---------------------------------------------------------------------------
# Diagnosis clustering
# ---------------------------------------------------------------------------

_DX_PATTERNS: dict[str, list[str]] = {
    # Misspellings ("celebral", "hemiplagia") are frequent in hand-entered
    # clinic data and are matched deliberately, not by accident.
    "cerebral_palsy": [r"ce[rl]ebr[ae]l\s*pals", r"\bc\.?\s?p\.?\b", r"\bcp\b",
                       r"hemipl[ae]g", r"dipl[ae]g", r"quadripl[ae]g", r"spastic"],
    "autism_spectrum": [r"autis", r"\basd\b", r"\bass?perger"],
    "developmental_delay": [r"delay", r"\bddm\b", r"\bdms\b", r"\bgdd\b",
                            r"milestone", r"mill?stone", r"d\.\s*delays?",
                            r"\bd\.?\s*m\.?\s*s\.?\b", r"\bd\.?\s*m\.?\b",
                            r"mental\s*retard", r"intellectual\s*disab",
                            r"cognitive\s*(delay|impair)"],
    "down_syndrome": [r"down\s*syndrom", r"\bds\b", r"trisomy"],
    "adhd": [r"\badhd\b", r"hyperactiv", r"attention\s*deficit"],
    "hydrocephalus": [r"hydroceph", r"\bshunt"],
    "speech_language": [r"speech", r"\blanguage\b", r"non[- ]?verbal", r"mutis"],
    "neuromuscular": [r"muscular\s*dystroph", r"\bdmd\b", r"myopath",
                      r"hypotoni", r"erb", r"brachial"],
    "spina_bifida": [r"spina\s*bifid", r"myelomening", r"neural\s*tube"],
}


@register("dx_cluster")
def norm_dx_cluster(value: Any, **_) -> list[str]:
    """Return canonical diagnosis codes present in a free-text impression.

    Multi-label by design: 'ASD/ADHD' is a real and common entry.
    """
    text = _clean(value).lower()
    if not text:
        return []
    found = [code for code, patterns in _DX_PATTERNS.items()
             if any(re.search(p, text) for p in patterns)]
    return found or ["other"]


# ---------------------------------------------------------------------------
# Sex, inferred where a dataset lacks an explicit column
# ---------------------------------------------------------------------------

@register("sex")
def norm_sex(value: Any, **_) -> str | None:
    text = _clean(value).lower()
    if text.startswith("m") or text in {"boy", "male"}:
        return "M"
    if text.startswith("f") or text in {"girl", "female"}:
        return "F"
    return None


def apply_normalizer(name: str, value: Any, **kwargs) -> Any:
    if name not in REGISTRY:
        raise KeyError(f"unknown normalizer '{name}'. registered: {sorted(REGISTRY)}")
    return REGISTRY[name](value, **kwargs)
