"""Shared helpers and the lane and name vocabulary for career-planning updates.

Lane maps and major/language canonical forms live here because validation,
gating, and evidence logging all key off the same spellings. This module
imports nothing else from ``updates``.
"""

from __future__ import annotations

import difflib
import re
from typing import Any


def norm(value: Any) -> str:
    """Lower-cased, stripped string; ``None`` and empty values become ``""``."""
    return str(value or "").strip().lower()


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def entry_hours(value: Any) -> float:
    """Weekly hours in a time-allocation entry: a number, ``{hours}``, or a list of them."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return entry_hours(value.get("hours"))
    if isinstance(value, list):
        return sum(entry_hours(item) for item in value if isinstance(item, dict))
    return 0.0


def structural_items(action: Any) -> list[dict]:
    """Canonical ``{"name", "args"}`` items; the engine canonicalizes every action."""
    items = action.get("structural_actions") if isinstance(action, dict) else None
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def structural_args(action: Any, name: str) -> list[dict]:
    """The (mutable) args of every structural action called ``name``, in order."""
    return [
        item["args"] if isinstance(item.get("args"), dict) else {}
        for item in structural_items(action)
        if item.get("name") == name
    ]


def append_warnings(transition: Any, warnings: list[str]) -> None:
    """Extend the transition's ``dynamics_meta`` warnings (when it has a meta dict)."""
    meta = getattr(transition, "dynamics_meta", None)
    if warnings and isinstance(meta, dict):
        meta.setdefault("warnings", []).extend(warnings)


# Two internship-row tests that differ on purpose: buffered offers compare raw
# lower-cased fields, while dynamics response rows are normalized (stripped)
# first, so a padded " internship" passes is_internship_row only.
def is_internship_entry(entry: dict) -> bool:
    """A buffered offer row is an internship (raw ``offer_type``/``position_type``)."""
    ot = str(entry.get("offer_type") or "").lower()
    pt = str(entry.get("position_type") or "").lower()
    return ot == "internship" or pt.startswith("internship")


def is_internship_row(row: dict) -> bool:
    """A dynamics response row is an internship (normalized fields)."""
    offer_type = norm(row.get("offer_type"))
    position_type = norm(row.get("position_type"))
    return offer_type == "internship" or position_type.startswith("internship")


def list_bucket(state: dict, name: str) -> list:
    """``state[name]`` as a list, replacing a missing or non-list value with ``[]``."""
    bucket = state.setdefault(name, [])
    if not isinstance(bucket, list):
        bucket = []
        state[name] = bucket
    return bucket


def time_allocation_entries(value: Any) -> list[dict]:
    """A time-allocation value as its list of entry dicts (one entry or a list)."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def dropped_position_ids(action: Any) -> set[str]:
    """Position ids resigned by ``drop_position`` in this action."""
    return {
        pid for args in structural_args(action, "drop_position")
        if (pid := str(args.get("position_id") or "").strip())
    }


OFFER_BUFFERS = ("pipeline_offers", "unsolicited_offers")


def whole_int(value: Any) -> int | None:
    """An ``offer_idx`` or ``action_index`` as an int.

    ``None`` for bools, strings, or non-whole floats.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def lookup_offer(state: dict, buffer_name: Any, offer_idx: Any) -> dict | None:
    """The offer row at ``offer_idx`` in one of the two real offer buffers."""
    if buffer_name not in OFFER_BUFFERS:
        return None
    buf = state.get(buffer_name)
    idx = whole_int(offer_idx)
    if not isinstance(buf, list) or idx is None or not 0 <= idx < len(buf):
        return None
    return buf[idx] if isinstance(buf[idx], dict) else None


def responded_offer(state: dict, args: dict) -> dict | None:
    """The offer row a ``respond_to_opportunity`` action points at."""
    return lookup_offer(state, args.get("buffer_name"), args.get("offer_idx"))


def action_def(action_cfg: dict | None, name: str) -> dict:
    """The structural action definition called ``name`` in action.yaml (``{}`` if absent)."""
    for item in (action_cfg or {}).get("parameters", []) or []:
        if isinstance(item, dict) and item.get("parameter_group") == "structural" and item.get("name") == name:
            return item
    return {}


def availability(action_cfg: dict | None, name: str) -> dict:
    avail = action_def(action_cfg, name).get("availability")
    return avail if isinstance(avail, dict) else {}


def max_uses(action_cfg: dict | None, name: str, default: int = 1) -> int:
    """``availability.max_uses`` of a structural action."""
    return int(availability(action_cfg, name).get("max_uses", default))


# --- Canonical action values -------------------------------------------------
# A test language and a declared major feed hard rules (retake caps, STEM
# gates, graduation), so variant spellings must not create a fresh rule key.

# ISO codes, endonyms, and common synonyms mapped to the canonical
# ``take_standardized_test.language`` enum value. Applied before enum
# validation, so only the canonical value is ever stored.
_LANGUAGE_ALIASES = {
    "es": "spanish", "spa": "spanish", "espanol": "spanish", "español": "spanish",
    "fr": "french", "fra": "french", "francais": "french", "français": "french",
    "de": "german", "deu": "german", "deutsch": "german",
    "it": "italian", "ita": "italian", "italiano": "italian",
    "pt": "portuguese", "por": "portuguese", "portugues": "portuguese",
    "português": "portuguese",
    "zh": "chinese", "zho": "chinese", "mandarin": "chinese",
    "mandarin_chinese": "chinese", "putonghua": "chinese", "中文": "chinese",
    "yue": "cantonese",
    "ja": "japanese", "jpn": "japanese", "日本語": "japanese",
    "ko": "korean", "kor": "korean", "한국어": "korean",
    "ar": "arabic", "ara": "arabic", "msa": "arabic",
    "ru": "russian", "rus": "russian", "русский": "russian",
    "hi": "hindi", "hin": "hindi",
    "he": "hebrew", "heb": "hebrew", "ivrit": "hebrew",
    "tr": "turkish", "tur": "turkish", "türkçe": "turkish",
    "sw": "swahili", "swa": "swahili", "kiswahili": "swahili",
    "vi": "vietnamese", "vie": "vietnamese",
    "nl": "dutch", "nld": "dutch", "nederlands": "dutch",
    "el": "greek", "ell": "greek",
    "fa": "persian", "fas": "persian", "farsi": "persian",
    "en": "english", "eng": "english",
    "la": "latin", "lat": "latin",
    "tl": "tagalog", "filipino": "tagalog",
    "asl": "american_sign_language",
}


def label_key(value: str, sep: str = " ") -> str:
    """Lower-cased label with ``_``/``-``/whitespace runs collapsed to ``sep``."""
    return sep.join(value.strip().lower().replace("_", " ").replace("-", " ").split())


def canonical_language(value: Any) -> Any:
    """Map a language label to its canonical enum spelling.

    Lowercases, joins words with underscores ("American Sign Language" ->
    ``american_sign_language``), and applies the alias table ("es" ->
    ``spanish``, "Mandarin" -> ``chinese``). Unknown labels pass through so
    enum validation rejects them; non-strings are returned unchanged.
    """
    if not isinstance(value, str):
        return value
    key = label_key(value, "_")
    return _LANGUAGE_ALIASES.get(key, key)


_UNDECLARED_MAJOR_KEYS = frozenset({
    "", "undeclared", "none", "n/a", "na", "null", "undecided", "tbd", "unknown",
})


def canonical_major(value: Any) -> str:
    """Strip and collapse whitespace in a declared major name."""
    return " ".join(str(value or "").split())


_UNDECLARED_MAJOR_TOKENS = frozenset({"undeclared", "undecided", "tbd", "unknown"})
_MAJOR_ALLOWED_PUNCTUATION = frozenset(" &,'-.()/")


def is_declared_major(value: Any) -> bool:
    """True when ``value`` names a real major (not empty / UNDECLARED-like).

    "Undeclared major", "UNDECIDED", "n/a", or a label without letters
    (".") are not declarations.
    """
    text = canonical_major(value).lower()
    if text in _UNDECLARED_MAJOR_KEYS or not any(ch.isalpha() for ch in text):
        return False
    words = set(re.findall(r"[^\W\d_]+", text))
    return not (words & _UNDECLARED_MAJOR_TOKENS)


# Stanford undergraduate majors accepted by declare_major. Graduation and
# ``is_declared_major`` do not consult this list; only declaration does.
KNOWN_MAJORS = (
    # Humanities and Sciences
    "African and African American Studies", "American Studies", "Anthropology",
    "Archaeology", "Art History", "Art Practice", "Asian American Studies",
    "Biology", "Chemistry", "Chicana and Chicano Studies", "Chinese", "Classics",
    "Communication", "Comparative Literature",
    "Comparative Studies in Race and Ethnicity", "Data Science",
    "Data Science and Social Systems", "East Asian Studies", "Economics",
    "English", "Feminist, Gender, and Sexuality Studies", "Film and Media Studies",
    "French", "German Studies", "Global Studies", "History", "Human Biology",
    "Iberian and Latin American Cultures", "International Relations", "Italian",
    "Japanese", "Jewish Studies", "Linguistics",
    "Mathematical and Computational Science", "Mathematics",
    "Middle Eastern Language, Literature, and Culture", "Music",
    "Native American Studies", "Philosophy", "Philosophy and Religious Studies",
    "Physics", "Political Science", "Psychology", "Public Policy",
    "Religious Studies", "Science, Technology, and Society",
    "Slavic Languages and Literatures", "Sociology", "Symbolic Systems",
    "Theater and Performance Studies", "Urban Studies",
    # Engineering
    "Aeronautics and Astronautics", "Architectural Design", "Bioengineering",
    "Biomechanical Engineering", "Biomedical Computation", "Chemical Engineering",
    "Civil Engineering", "Computer Science", "Electrical Engineering",
    "Engineering", "Engineering Physics", "Environmental Systems Engineering",
    "Management Science and Engineering", "Materials Science and Engineering",
    "Mechanical Engineering", "Product Design",
    # Sustainability
    "Earth Systems", "Earth and Planetary Sciences", "Energy Science and Engineering",
    "Geological Sciences", "Geophysics",
    # Individually designed
    "Individually Designed Major", "Individually Designed Major in Engineering",
)

# Abbreviations and common alternate names -> the canonical major.
MAJOR_ALIASES = {
    "CS": "Computer Science", "C.S.": "Computer Science",
    "CompSci": "Computer Science", "Comp Sci": "Computer Science",
    "Econ": "Economics", "Psych": "Psychology",
    "PUBPOL": "Public Policy", "Pub Pol": "Public Policy",
    "POLISCI": "Political Science", "Poli Sci": "Political Science",
    "BIO": "Biology", "Biological Sciences": "Biology",
    "CHEM": "Chemistry", "MATH": "Mathematics", "Maths": "Mathematics",
    "HumBio": "Human Biology", "Hum Bio": "Human Biology",
    "Human Bio": "Human Biology",
    "SymSys": "Symbolic Systems", "Sym Sys": "Symbolic Systems",
    "MS&E": "Management Science and Engineering",
    "MSandE": "Management Science and Engineering",
    "EE": "Electrical Engineering", "ME": "Mechanical Engineering",
    "MechE": "Mechanical Engineering", "Mech E": "Mechanical Engineering",
    "BioE": "Bioengineering",
    "ChemE": "Chemical Engineering", "CEE": "Civil Engineering",
    "Civil and Environmental Engineering": "Civil Engineering",
    "MatSci": "Materials Science and Engineering",
    "Materials Science": "Materials Science and Engineering",
    "AeroAstro": "Aeronautics and Astronautics",
    "Aero Astro": "Aeronautics and Astronautics",
    "Aerospace Engineering": "Aeronautics and Astronautics",
    "Architecture": "Architectural Design",
    "MCS": "Mathematical and Computational Science",
    "IR": "International Relations", "CompLit": "Comparative Literature",
    "Comp Lit": "Comparative Literature",
    "CSRE": "Comparative Studies in Race and Ethnicity",
    "FGSS": "Feminist, Gender, and Sexuality Studies",
    "STS": "Science, Technology, and Society",
    "TAPS": "Theater and Performance Studies",
    "Drama": "Theater and Performance Studies",
    "Theater": "Theater and Performance Studies",
    "Film Studies": "Film and Media Studies",
    "Studio Art": "Art Practice", "Fine Arts": "Art Practice",
    "Communications": "Communication",
    "Anthro": "Anthropology", "Soc": "Sociology",
    "AAAS": "African and African American Studies",
    "Chicanx and Latinx Studies": "Chicana and Chicano Studies",
    "English Literature": "English",
    "IDM": "Individually Designed Major",
    "Statistics": "Data Science",
    "Spanish": "Iberian and Latin American Cultures",
    "Cognitive Science": "Symbolic Systems",
    "Environmental Engineering": "Environmental Systems Engineering",
}

# The coursework ``department`` enum in action.yaml.
COURSEWORK_DEPARTMENTS = (
    "bio", "chem", "physics", "math", "stats", "cs", "ee", "me", "bioe", "mat_sci",
    "econ", "polisci", "psych", "sociology", "anthropology", "history", "english",
    "philosophy", "linguistics", "foreign_language", "art_history", "music",
    "classics", "law", "communication", "education", "humanities_other",
    "social_sciences_other", "arts_other", "interdisciplinary",
)

_ETHNIC_STUDIES = (
    "history", "sociology", "anthropology", "english", "polisci", "humanities_other",
    "social_sciences_other", "interdisciplinary",
)
_LANGUAGE_AND_CULTURE = ("foreign_language", "linguistics", "humanities_other", "history")
_ENGINEERING = ("cs", "ee", "me", "bioe", "mat_sci", "chem", "physics", "math", "interdisciplinary")

# Coursework departments that count toward each declared major's
# major-department units at graduation. Interdisciplinary majors take broad
# sets; ``None`` (Individually Designed Major) accepts every department.
MAJOR_DEPARTMENTS: dict[str, frozenset[str] | None] = {
    name: (None if depts is None else frozenset(depts))
    for name, depts in {
        # Humanities and Sciences
        "African and African American Studies": _ETHNIC_STUDIES,
        "American Studies": _ETHNIC_STUDIES,
        "Anthropology": ("anthropology", "social_sciences_other"),
        "Archaeology": ("anthropology", "classics", "history", "art_history",
                        "social_sciences_other", "humanities_other"),
        "Art History": ("art_history", "arts_other", "humanities_other"),
        "Art Practice": ("arts_other", "art_history"),
        "Asian American Studies": _ETHNIC_STUDIES,
        "Biology": ("bio", "chem"),
        "Chemistry": ("chem",),
        "Chicana and Chicano Studies": _ETHNIC_STUDIES,
        "Chinese": _LANGUAGE_AND_CULTURE,
        "Classics": ("classics", "foreign_language", "history", "philosophy"),
        "Communication": ("communication", "social_sciences_other"),
        "Comparative Literature": ("english", "foreign_language", "humanities_other"),
        "Comparative Studies in Race and Ethnicity": _ETHNIC_STUDIES,
        "Data Science": ("stats", "math", "cs", "interdisciplinary"),
        "Data Science and Social Systems": (
            "stats", "math", "cs", "econ", "polisci", "sociology",
            "social_sciences_other", "interdisciplinary",
        ),
        "East Asian Studies": _LANGUAGE_AND_CULTURE + ("social_sciences_other",),
        "Economics": ("econ",),
        "English": ("english", "humanities_other"),
        "Feminist, Gender, and Sexuality Studies": _ETHNIC_STUDIES,
        "Film and Media Studies": ("arts_other", "communication", "art_history", "humanities_other"),
        "French": _LANGUAGE_AND_CULTURE,
        "German Studies": _LANGUAGE_AND_CULTURE,
        "Global Studies": (
            "polisci", "econ", "history", "sociology", "anthropology", "foreign_language",
            "social_sciences_other", "interdisciplinary",
        ),
        "History": ("history",),
        "Human Biology": (
            "bio", "chem", "physics", "stats", "psych", "anthropology", "sociology", "econ",
            "education", "social_sciences_other", "interdisciplinary",
        ),
        "Iberian and Latin American Cultures": _LANGUAGE_AND_CULTURE,
        "International Relations": (
            "polisci", "econ", "history", "foreign_language", "sociology",
            "social_sciences_other", "interdisciplinary",
        ),
        "Italian": _LANGUAGE_AND_CULTURE,
        "Japanese": _LANGUAGE_AND_CULTURE,
        "Jewish Studies": ("history", "foreign_language", "philosophy", "humanities_other"),
        "Linguistics": ("linguistics",),
        "Mathematical and Computational Science": ("math", "stats", "cs"),
        "Mathematics": ("math",),
        "Middle Eastern Language, Literature, and Culture": _LANGUAGE_AND_CULTURE,
        "Music": ("music",),
        "Native American Studies": _ETHNIC_STUDIES,
        "Philosophy": ("philosophy",),
        "Philosophy and Religious Studies": ("philosophy", "humanities_other"),
        "Physics": ("physics", "math"),
        "Political Science": ("polisci",),
        "Psychology": ("psych",),
        "Public Policy": (
            "polisci", "econ", "stats", "law", "sociology", "social_sciences_other",
            "interdisciplinary",
        ),
        "Religious Studies": ("humanities_other", "philosophy"),
        "Science, Technology, and Society": (
            "interdisciplinary", "history", "sociology", "philosophy", "communication",
            "anthropology", "social_sciences_other", "humanities_other",
        ),
        "Slavic Languages and Literatures": _LANGUAGE_AND_CULTURE,
        "Sociology": ("sociology",),
        "Symbolic Systems": (
            "cs", "psych", "philosophy", "linguistics", "math", "stats", "interdisciplinary",
        ),
        "Theater and Performance Studies": ("arts_other", "english", "humanities_other"),
        "Urban Studies": (
            "sociology", "econ", "polisci", "history", "social_sciences_other", "interdisciplinary",
        ),
        # Engineering
        "Aeronautics and Astronautics": ("me", "physics", "ee", "math"),
        "Architectural Design": ("arts_other", "art_history", "me", "interdisciplinary"),
        "Bioengineering": ("bioe", "bio", "chem"),
        "Biomechanical Engineering": ("me", "bioe", "bio"),
        "Biomedical Computation": ("cs", "bioe", "bio", "stats"),
        "Chemical Engineering": ("chem", "bioe", "mat_sci"),
        "Civil Engineering": ("me", "mat_sci", "physics", "math", "interdisciplinary"),
        "Computer Science": ("cs",),
        "Electrical Engineering": ("ee",),
        "Engineering": _ENGINEERING,
        "Engineering Physics": ("physics", "ee", "me", "mat_sci"),
        "Environmental Systems Engineering": ("me", "chem", "stats", "interdisciplinary"),
        "Management Science and Engineering": ("stats", "econ", "math", "cs", "interdisciplinary"),
        "Materials Science and Engineering": ("mat_sci", "chem", "physics"),
        "Mechanical Engineering": ("me",),
        "Product Design": ("me", "arts_other"),
        # Sustainability
        "Earth Systems": (
            "bio", "chem", "physics", "econ", "polisci", "stats",
            "social_sciences_other", "interdisciplinary",
        ),
        "Earth and Planetary Sciences": ("physics", "chem", "math", "interdisciplinary"),
        "Energy Science and Engineering": ("physics", "chem", "me", "ee", "mat_sci", "interdisciplinary"),
        "Geological Sciences": ("physics", "chem", "interdisciplinary"),
        "Geophysics": ("physics", "math", "interdisciplinary"),
        # Individually designed
        "Individually Designed Major": None,
        "Individually Designed Major in Engineering": _ENGINEERING + ("stats",),
    }.items()
}


def major_departments(major: Any) -> frozenset[str] | None:
    """Coursework departments that count toward ``major``'s major-department units.

    ``None`` means every department counts: an Individually Designed Major, or
    a declared major outside :data:`KNOWN_MAJORS` (declare_major never stores
    one; only states built outside the env can hold one).
    """
    name = known_major_name(major)
    return MAJOR_DEPARTMENTS.get(name) if name else None


# Common names that are not Stanford undergraduate majors and have no single
# equivalent: the declare_major error suggests these majors instead of
# spelling-based near matches.
_MAJOR_SUGGESTIONS = {
    "neuroscience": ("Biology", "Human Biology"),
    "biochemistry": ("Chemistry", "Biology"),
    "molecular biology": ("Biology", "Human Biology"),
    "computer engineering": ("Computer Science", "Electrical Engineering"),
    "information systems": ("Management Science and Engineering", "Computer Science"),
    "finance": ("Economics", "Management Science and Engineering"),
    "business": ("Economics", "Management Science and Engineering"),
    "pre med": ("Biology", "Human Biology", "Chemistry"),
    "premed": ("Biology", "Human Biology", "Chemistry"),
    "pre medicine": ("Biology", "Human Biology", "Chemistry"),
}


def canonical_major_key(value: Any) -> str:
    """Matching key for a major name: case-insensitive, ``&`` read as "and",
    commas, periods, apostrophes, and parentheses ignored, hyphens and
    slashes as spaces, whitespace collapsed."""
    text = str(value or "").lower().replace("&", " and ").replace("-", " ")
    text = re.sub(r"[,.'()/]", " ", text)
    return " ".join(text.split())


# Matching key -> canonical KNOWN_MAJORS name, for both names and aliases.
_MAJOR_NAME_BY_KEY = {
    **{canonical_major_key(alias): name for alias, name in MAJOR_ALIASES.items()},
    **{canonical_major_key(name): name for name in KNOWN_MAJORS},
}
_KNOWN_MAJOR_KEYS = frozenset(_MAJOR_NAME_BY_KEY)


def is_known_major(value: Any) -> bool:
    """True when ``value`` names a major in :data:`KNOWN_MAJORS` or an alias of one."""
    return canonical_major_key(value) in _KNOWN_MAJOR_KEYS


def known_major_name(value: Any) -> str | None:
    """The :data:`KNOWN_MAJORS` name ``value`` names or abbreviates, else ``None``.

    "MechE", "mech e" and "Mechanical Engineering" all give
    "Mechanical Engineering".
    """
    return _MAJOR_NAME_BY_KEY.get(canonical_major_key(value))


def closest_known_majors(value: Any, n: int = 3) -> list[str]:
    """Up to ``n`` canonical major names whose name or alias is closest to ``value``."""
    keys = difflib.get_close_matches(canonical_major_key(value), _MAJOR_NAME_BY_KEY, n=n * 3, cutoff=0.6)
    names: list[str] = []
    for key in keys:
        name = _MAJOR_NAME_BY_KEY[key]
        if name not in names:
            names.append(name)
    return names[:n]


def major_value_error(value: Any) -> str | None:
    """Why ``value`` cannot be stored as a declared major, or ``None``.

    A major is a name of letters, spaces, and ``& , ' - . ( ) /`` only, with at
    least one letter, not UNDECLARED-like, and a Stanford undergraduate major
    in :data:`KNOWN_MAJORS` (or an alias of one). Its 60-character cap is the
    action.yaml ``max_length``.
    """
    if not isinstance(value, str):
        return "the major must be a string"
    text = canonical_major(value)
    bad = sorted({ch for ch in text if not (ch.isalpha() or ch in _MAJOR_ALLOWED_PUNCTUATION)})
    if bad:
        return (
            "the major name may contain only letters, spaces, and & , ' - . ( ) /; "
            f"found {''.join(bad)!r}"
        )
    if not is_declared_major(text):
        return "empty or UNDECLARED-like values are not a declaration"
    if not is_known_major(text):
        reason = "not a recognised Stanford undergraduate major (see the declare_major description)"
        suggested = _MAJOR_SUGGESTIONS.get(canonical_major_key(text))
        if suggested:
            reason += (
                f"; {text!r} is not offered as a major here; consider "
                + ", ".join(repr(name) for name in suggested)
            )
            return reason
        closest = closest_known_majors(text)
        if closest:
            reason += "; closest valid majors: " + ", ".join(repr(name) for name in closest)
        return reason
    return None


# Selective outcomes use this ladder. Boundary checks and tier caps share it.
TIER_ORDER = ("limited", "modest", "solid", "strong", "exceptional")
STRONG_TIERS = frozenset({"strong", "exceptional"})


def canonical_offer_tier(value: Any) -> str | None:
    """``value`` normalized onto :data:`TIER_ORDER`, or ``None`` off the ladder."""
    tier = norm(value)
    return tier if tier in TIER_ORDER else None


def tier_rank(value: Any) -> int:
    """Index of ``value`` on :data:`TIER_ORDER`, or ``-1`` off the ladder."""
    tier = norm(value)
    return TIER_ORDER.index(tier) if tier in TIER_ORDER else -1


# --- Lanes -------------------------------------------------------------------
# A lane is the evidence/gate track an action feeds: tech, finance, consulting,
# creative, law, medicine, or gradschool. Every mapping reads engine-known
# enum fields, never agent or resolver prose.

# Internship / job subtype -> lane. Hardware, biotech, and defense
# internships are tech-lane roles (their evidence counts for tech).
SUBTYPE_LANE = {
    "tech": "tech", "hardware": "tech", "biotech": "tech", "defense": "tech",
    "finance": "finance", "consulting": "consulting", "creative": "creative",
    "legal": "law", "law": "law", "medicine": "medicine", "grad_school": "gradschool",
}

# Declared program / offer domain -> lane. ``startup`` uses the tech lane
# (the founder lane reads tech_profile); ``general`` maps to no lane.
DOMAIN_LANE = {
    "tech": "tech",
    "startup": "tech",
    "finance": "finance",
    "consulting": "consulting",
    "creative": "creative",
    "law": "law",
    "legal": "law",
    "medicine": "medicine",
    "medical": "medicine",
    "gradschool": "gradschool",
    "research": "gradschool",
    "academic": "gradschool",
}

# Outcome factor -> lane, and the accomplishment domains that count for it.
OUTCOME_LANE = {
    "tech_career_outcome": "tech",
    "finance_career_outcome": "finance",
    "consulting_career_outcome": "consulting",
    "creative_career_outcome": "creative",
    "law_school_outcome": "law",
    "med_school_outcome": "medicine",
    "grad_school_outcome": "gradschool",
}
OUTCOME_DOMAINS = {
    "tech_career_outcome": {"tech", "startup", "hardware", "biotech", "defense"},
    "finance_career_outcome": {"finance"},
    "consulting_career_outcome": {"consulting"},
    "grad_school_outcome": {"gradschool", "research", "academic"},
    # Medical schools also weigh research output: research publications and
    # completed research roles (recorded in the gradschool lane) count too.
    "med_school_outcome": {"medicine", "medical", "clinical", "research", "gradschool", "academic"},
    "law_school_outcome": {"law", "legal"},
    "creative_career_outcome": {"creative", "arts", "media"},
    "startup_outcome": {"startup"},
}

# Lane -> the outcome factor whose evidence domains it is judged on.
LANE_OUTCOME = {lane: factor for factor, lane in OUTCOME_LANE.items()}

# Position families whose lane does not depend on a subtype.
POSITION_LANE = {"research_position": "gradschool", "clinical_placement": "medicine"}

# Research-position departments whose completed roles also count as law-school
# evidence: the row keeps its ``gradschool`` domain and records ``law`` as its
# ``secondary_domain``.
LAW_RELEVANT_RESEARCH_DEPARTMENTS = frozenset({"law", "polisci", "econ"})

# apply_to_program types gated on, and recorded under, the declared domain's lane.
PROGRAM_ADMIT_TYPES = frozenset({"selective_program", "fellowship", "accelerator", "residency"})
MED_PROGRAM_SUBTYPES = frozenset({"md", "do", "md_phd", "mstp"})
GRAD_LANE_SUBTYPES = frozenset({"", "phd", "ms", "masters", "msc", "ma", "ms_management", "mppm"})

# found_organization.type -> recorded accomplishment domain. The lane comes
# from the organization type enum only.
ORGANIZATION_TYPE_DOMAIN = {
    "nonprofit": "consulting",
    "student_run_service": "medicine",
    "education_program": "academic",
    "advocacy_org": "law",
    "religious_org": "general",
}


COMPETITION_PRESTIGE_ORDER = ("local", "regional", "national", "international", "olympiad")

# Paths whose recruiters screen on competition results: a national placement in
# the path's own competitions is strong evidence there. Elsewhere (including
# finance and consulting, which hire through internships) only international
# or olympiad placements are.
NATIONAL_STRONG_COMPETITION_LANES = frozenset({"tech", "creative"})
_TOP_COMPETITION_PRESTIGE = frozenset({"international", "olympiad"})


def strong_competition_prestige(lane: Any) -> frozenset:
    """Competition prestige levels that count as strong evidence in ``lane``."""
    if lane in NATIONAL_STRONG_COMPETITION_LANES:
        return _TOP_COMPETITION_PRESTIGE | {"national"}
    return _TOP_COMPETITION_PRESTIGE


def subtype_lane(subtype: Any) -> str | None:
    return SUBTYPE_LANE.get(norm(subtype))


def domain_lane(domain: Any) -> str | None:
    return DOMAIN_LANE.get(norm(domain))


def outcome_domains(outcome_factor: str) -> set[str]:
    return OUTCOME_DOMAINS.get(outcome_factor, {outcome_factor.replace("_outcome", "")})


def internship_lane(position_type: Any) -> str | None:
    """Lane of an ``internship:<subtype>`` position type (``None`` otherwise)."""
    family, _, subtype = norm(position_type).partition(":")
    if family != "internship":
        return None
    return subtype_lane(subtype) or subtype or None


def application_lane(
    request: dict,
    row: dict | None = None,
) -> str | None:
    """Lane an application request feeds, from its expected outcome or args.

    A lane-mapped program admit uses its declared domain, else ``row``'s.
    (The materialized admit's recorded ``domain`` is chosen separately, in
    ``effects.applications``.)
    """
    lane = OUTCOME_LANE.get(str(request.get("expected_outcome_factor") or ""))
    if lane:
        return lane
    args = request.get("args") or {}
    if str(request.get("name") or "") == "apply_to_program":
        program_type = norm(args.get("type"))
        if program_type in PROGRAM_ADMIT_TYPES:
            return domain_lane(args.get("domain")) or domain_lane((row or {}).get("domain"))
        return None
    position_type = norm(args.get("position_type"))
    if position_type in POSITION_LANE:
        return POSITION_LANE[position_type]
    if position_type in {"internship", "job"}:
        return SUBTYPE_LANE.get(norm(args.get("subtype")))
    return None
