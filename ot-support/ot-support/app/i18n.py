"""Translations for the caregiver-facing pages.

Only the check-in screens are translated, and deliberately so. That is the one
surface used by someone who is not clinical staff, on their own phone, possibly
under pressure. The clinical interface stays in English because it is used by
therapists who work in it daily and because a half-translated clinical term is
more dangerous than an untranslated one.

Swahili first, for the Furaha deployment context. Adding a language means adding
one dict; nothing else changes.
"""
from __future__ import annotations

LANGUAGES = {"en": "English", "sw": "Kiswahili"}
DEFAULT = "en"

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Today's check-in",
        "intro": ("Tick what you managed. It takes about thirty seconds, and it "
                  "works without internet - entries are kept on this phone and "
                  "sent when you have signal."),
        "activities": "Activities",
        "times_a_week": "times a week",
        "done": "Done",
        "not_today": "Not today",
        "no_activities": ("No activities have been prescribed yet. Your therapist "
                          "will add them at the next visit."),
        "how_is_child": "How is your child doing?",
        "only_when_changed": "Only when something has changed - once a month is plenty.",
        "waiting_to_send": "saved on this phone, waiting to send",
        "send_now": "Send now",
        "saved_locally": "Saved on this phone.",
        "sent": "Sent. Thank you.",
        "no_signal": "No signal yet - your entries are safe.",
        "all_sent": "Everything has been sent.",
        "queued": "entry(ies) will send automatically when you are online.",
        "privacy": ("This page can only add check-ins for one child. It shows no "
                    "clinical information and cannot change any record."),
        "independent": "Independent",
        "with_help": "With some help",
        "fully_dependent": "Fully dependent",
        "offline_title": "You are offline. ",
        "offline_body": ("Keep going - everything you tap is saved on this phone "
                         "and sent by itself when you have signal again."),
    },
    "sw": {
        "title": "Taarifa ya leo",
        "intro": ("Weka alama kwa yale uliyoweza kufanya. Inachukua kama sekunde "
                  "thelathini, na inafanya kazi bila intaneti - taarifa zinahifadhiwa "
                  "kwenye simu hii na kutumwa ukipata mtandao."),
        "activities": "Mazoezi",
        "times_a_week": "mara kwa wiki",
        "done": "Imefanyika",
        "not_today": "Si leo",
        "no_activities": ("Bado hakuna mazoezi yaliyoandikwa. Mtaalamu wako "
                          "atayaongeza katika ziara ijayo."),
        "how_is_child": "Mtoto wako anaendeleaje?",
        "only_when_changed": ("Ni pale tu kunapokuwa na mabadiliko - mara moja kwa "
                              "mwezi inatosha."),
        "waiting_to_send": "zimehifadhiwa kwenye simu hii, zinasubiri kutumwa",
        "send_now": "Tuma sasa",
        "saved_locally": "Imehifadhiwa kwenye simu hii.",
        "sent": "Imetumwa. Asante.",
        "no_signal": "Bado hakuna mtandao - taarifa zako ziko salama.",
        "all_sent": "Kila kitu kimetumwa.",
        "queued": "taarifa zitatumwa zenyewe utakapopata mtandao.",
        "privacy": ("Ukurasa huu unaweza kuongeza taarifa za mtoto mmoja tu. "
                    "Hauonyeshi taarifa za kitabibu wala kubadilisha rekodi yoyote."),
        "independent": "Anajitegemea",
        "with_help": "Kwa msaada kidogo",
        "fully_dependent": "Anategemea kabisa",
        "offline_title": "Huna mtandao. ",
        "offline_body": ("Endelea - kila unachogusa kinahifadhiwa kwenye simu hii "
                         "na kitatumwa chenyewe utakapopata mtandao."),
    },
}

# The ADL dependence scale, translated. Keys match db.DEPENDENCE_LABELS.
DEPENDENCE_KEYS = {0: "independent", 1: "with_help", 2: "fully_dependent"}

# Domain names shown to caregivers.
DOMAINS: dict[str, dict[str, str]] = {
    "en": {"feeding": "Feeding", "dressing": "Dressing", "toileting": "Toileting",
           "hygiene": "Washing", "play_leisure": "Play"},
    "sw": {"feeding": "Kula", "dressing": "Kuvaa", "toileting": "Kujisaidia",
           "hygiene": "Kuoga", "play_leisure": "Kucheza"},
}


def normalise(code: str | None) -> str:
    if not code:
        return DEFAULT
    code = code.split("-")[0].strip().lower()
    return code if code in LANGUAGES else DEFAULT


def translator(code: str | None):
    """Return a lookup that always yields a string, falling back to English."""
    language = normalise(code)
    table = STRINGS.get(language, STRINGS[DEFAULT])
    fallback = STRINGS[DEFAULT]

    def translate(key: str) -> str:
        return table.get(key) or fallback.get(key) or key

    return translate


def domain_label(domain: str, code: str | None) -> str:
    language = normalise(code)
    return (DOMAINS.get(language, {}).get(domain)
            or DOMAINS[DEFAULT].get(domain)
            or domain.replace("_", " ").title())


def dependence_label(level: int, code: str | None) -> str:
    return translator(code)(DEPENDENCE_KEYS.get(level, "independent"))
