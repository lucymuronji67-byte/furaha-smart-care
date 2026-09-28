"""Turn model output into something a therapist can read.

A probability and a list of coefficients is what the model produces. It is not
what a clinician needs at the end of an assessment. "88%" invites the reader to
supply their own meaning; "Very likely to need full help with everyday
activities" says what the number is a claim about, and can be disagreed with.

Nothing here changes a prediction. It restates the same number in words, and
attaches the caveat that belongs with it - including, where the model is weak,
saying so in the sentence rather than in small print underneath.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Wording for how confident a probability is, in both directions. Deliberately
# coarse: the models are not precise enough to justify finer language.
def _likelihood(probability: float) -> str:
    if probability >= 0.85:
        return "Very likely"
    if probability >= 0.65:
        return "Likely"
    if probability >= 0.45:
        return "Possible"
    if probability >= 0.20:
        return "Unlikely"
    return "Very unlikely"


@dataclass
class Reading:
    """One prediction, restated for a human."""

    target: str
    title: str
    headline: str            # the number, kept - it is still the evidence
    sentence: str            # what the number claims, in words
    meaning: str             # what it would mean for this child
    band: str
    percent: int | None      # for the meter; None when not a probability
    scale_label: str = ""
    strength: str = ""       # how much weight this deserves
    drivers: list[dict] = field(default_factory=list)
    caveat: str = ""


DRIVER_PHRASES = {
    "raises": "pushes this up",
    "lowers": "pulls this down",
}


def _plain_drivers(prediction, limit: int = 4) -> list[dict]:
    """Contributions as phrases rather than signed coefficients.

    The number stays available for anyone who wants it, but the reading is
    carried by the words: a therapist should not have to know what a log-odds
    contribution of +0.72 feels like.

    For disengagement risk, the family-relevant clinicians' signals are preferred
    over generic model labels such as guardian relationship. We keep the model's
    actual terms in the visible explanation when they fit a child-centered story,
    but suppress the non-clinical relationship factors from this section.
    """
    rows = []
    raw = prediction.contributions or []
    filtered = []
    for contribution in raw:
        label = (contribution.label or "").lower()
        if prediction.target == "disengagement" and "guardian relationship" in label:
            continue
        filtered.append(contribution)

    for contribution in filtered[:limit]:
        effect = float(contribution.effect)
        rows.append({
            "label": contribution.label,
            "effect": effect,
            "direction": "raises" if effect > 0 else "lowers",
            "phrase": DRIVER_PHRASES["raises" if effect > 0 else "lowers"],
            "weight": min(abs(effect) / 1.2, 1.0),   # for the bar width
        })
    return rows


def _adl_high_support(prediction) -> tuple[str, str, str]:
    probability = prediction.score
    sentence = (f"{_likelihood(probability)} to need full help with everyday "
                f"activities.")
    if probability >= 0.65:
        meaning = ("On this profile, children usually need an adult to do feeding, "
                   "dressing and toileting for them rather than assist. Plan the "
                   "home programme around the caregiver, not the child.")
    elif probability >= 0.45:
        meaning = ("This child sits near the line. The ADL assessment is worth "
                   "completing properly rather than inferring.")
    else:
        meaning = ("Some independence in daily activities is expected. Confirm "
                   "which domains, so the home programme targets the right one.")
    return sentence, meaning, "chance of full dependence"


def _adl_support_level(prediction) -> tuple[str, str, str]:
    value = prediction.score
    rounded = round(value)
    sentence = (f"Expected to need full help in about {value:.1f} of the 3 core "
                f"daily activities.")
    if rounded >= 3:
        meaning = ("Feeding, dressing and toileting are all likely to need doing "
                   "for this child.")
    elif rounded == 2:
        meaning = ("Around two of the three are likely to need full help - most "
                   "often dressing and toileting before feeding.")
    elif rounded == 1:
        meaning = "Likely dependent in one area, with some independence elsewhere."
    else:
        meaning = "Broad independence in daily activities is expected for this age."
    return sentence, meaning, "of 3 domains"


def _referral(prediction) -> tuple[str, str, str]:
    probability = prediction.score
    sentence = (f"{_likelihood(probability)} that this child would also be "
                f"referred on to another service.")
    if probability >= 0.65:
        meaning = ("Profiles like this are usually referred on - speech, physio or "
                   "paediatrics. Worth deciding now rather than at review.")
    elif probability >= 0.45:
        meaning = ("Borderline. This is the kind of case where clinicians differ, "
                   "so your judgement matters more than the number.")
    else:
        meaning = ("OT alone is usually enough for this profile. The model is "
                   "describing what assessors here have done before, not what is "
                   "correct.")
    return sentence, meaning, "chance of onward referral"


def _disengagement(prediction) -> tuple[str, str, str]:
    headline = prediction.headline
    if "baseline" not in headline:
        return ("Disengagement risk could not be scored for this child.",
                "Usually because too little of the profile was recorded.", "")
    ratio = prediction.score
    if ratio >= 0.75:
        sentence = "Higher than average disengagement risk."
        meaning = ("This child is more likely to drift from therapy when goals are not "
                   "being met, attendance is inconsistent, or the family cannot sustain "
                   "the home programme. Gross motor, fine motor, and sensory difficulties "
                   "can all push this risk up. Missed or inconsistent therapy attendance, "
                   "or not achieving what the child wanted, are key signals to watch. "
                   "A child who has met the goal can be considered for discharge, but the "
                   "decision should remain clinical, not model-driven.")
    elif ratio >= 0.45:
        sentence = "About average disengagement risk."
        meaning = ("This profile is not alarming, but the family may still need support "
                   "if goals are hard to carry over, therapy is missed, or the child is "
                   "not yet meeting the agreed outcome. Recheck the fit between the "
                   "programme and what the family can realistically manage.")
    else:
        sentence = "Lower than average disengagement risk."
        meaning = ("The profile does not suggest a strong drop-off risk at this point. "
                   "Keep monitoring attendance, home programme consistency, and whether "
                   "the child is progressing toward the goals they wanted. A good "
                   "outcome may support discharge when the family and therapist agree.")
    return sentence, meaning, "relative to the cohort"


BUILDERS = {
    "adl_high_support": _adl_high_support,
    "adl_support_level": _adl_support_level,
    "referral": _referral,
    "disengagement": _disengagement,
}

TITLES = {
    "adl_high_support": "Help needed with daily activities",
    "adl_support_level": "How many daily activities need help",
    "referral": "Onward referral",
    "disengagement": "Disengagement risk",
}

# Where a model is weak, the sentence should say so rather than leaving it to a
# footnote the reader has already scrolled past.
STRENGTH = {
    "disengagement": ("Weak evidence - use it to prioritise a phone call, "
                      "never to withdraw care."),
    "adl_high_support": "Reasonable evidence. Concurrent estimate, not a forecast.",
    "adl_support_level": "Reasonable evidence. Concurrent estimate, not a forecast.",
    "referral": "Reasonable evidence for how this clinic has decided before.",
}


def describe(prediction) -> Reading:
    builder = BUILDERS.get(prediction.target)
    if builder is None:
        sentence, meaning, scale = prediction.headline, "", ""
    else:
        sentence, meaning, scale = builder(prediction)

    if prediction.kind == "count":
        percent = int(round(min(prediction.score / 3.0, 1.0) * 100))
    elif prediction.kind == "survival":
        percent = int(round(prediction.score * 100)) if prediction.score else None
    else:
        percent = int(round(prediction.score * 100))

    return Reading(
        target=prediction.target,
        title=TITLES.get(prediction.target, prediction.target.replace("_", " ").title()),
        headline=prediction.headline,
        sentence=sentence,
        meaning=meaning,
        band=prediction.band,
        percent=percent,
        scale_label=scale,
        strength=STRENGTH.get(prediction.target, ""),
        drivers=_plain_drivers(prediction),
        caveat=prediction.caveat,
    )


def read_all(predictions) -> list[Reading]:
    order = ["adl_high_support", "adl_support_level", "referral", "disengagement"]
    readings = [describe(p) for p in predictions]
    readings.sort(key=lambda r: order.index(r.target) if r.target in order else 99)
    return readings


def overall(readings: list[Reading]) -> dict:
    """One sentence for the top of the page, before any of the detail."""
    by_target = {r.target: r for r in readings}
    adl = by_target.get("adl_high_support")
    level = by_target.get("adl_support_level")

    if adl is None:
        return {"headline": "Assessment recorded.",
                "detail": "No model output is available for this profile.",
                "band": "neutral"}

    if adl.band == "high":
        headline = "High support needs indicated"
        detail = ("This child is likely to depend on an adult for most daily "
                  "activities.")
    elif adl.band == "moderate":
        headline = "Moderate support needs indicated"
        detail = ("Mixed picture - some daily activities are likely to need full "
                  "help and others not.")
    else:
        headline = "Lower support needs indicated"
        detail = "Some independence in daily activities is expected."

    if level is not None:
        detail += f" Estimated {level.headline.replace(' of 3 domains', '')} of 3 core domains."

    return {"headline": headline, "detail": detail, "band": adl.band}
