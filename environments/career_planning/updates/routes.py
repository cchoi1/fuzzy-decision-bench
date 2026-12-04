"""Aptitude-matched routes: how well a student's fixed aptitudes suit a kind of work.

Each route (a competition type, publication type, creative channel, or project
activity) draws on two fixed aptitudes. Fit is relative to the student's own
profile. The engine labels only poor (``low``) fit on requests, so nothing
signals a student's strengths; the dynamics model judges what low fit means.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

from .common import norm, subtype_lane, domain_lane, to_float
from .projects import project_work_entries


APTITUDES = (
    "analytical_reasoning",
    "verbal_reasoning",
    "creative_aptitude",
    "drive_discipline",
    "stress_resilience",
    "social_aptitude",
    "uncertainty_tolerance",
)
FIT_MARGIN = 0.08
HIGH_FIT_FLOOR = 0.55
LOW_FIT_CEILING = 0.40

_ANALYTICAL = ("analytical_reasoning", "drive_discipline")
_WRITING = ("verbal_reasoning", "creative_aptitude")

COMPETITION_APTITUDES: Dict[str, Tuple[str, str]] = {
    "technical_contest": _ANALYTICAL,
    "olympiad": _ANALYTICAL,
    "quant_trading": _ANALYTICAL,
    "datathon": _ANALYTICAL,
    "science_fair": _ANALYTICAL,
    "hackathon": ("creative_aptitude", "drive_discipline"),
    "case_competition": ("social_aptitude", "analytical_reasoning"),
    "moot_court": ("verbal_reasoning", "stress_resilience"),
    "mock_trial": ("verbal_reasoning", "stress_resilience"),
    "debate": ("verbal_reasoning", "stress_resilience"),
    "transactional_drafting": ("verbal_reasoning", "stress_resilience"),
    "negotiation_competition": ("social_aptitude", "verbal_reasoning"),
    "client_counseling": ("social_aptitude", "verbal_reasoning"),
    "mun": ("social_aptitude", "verbal_reasoning"),
    "medical_case_competition": ("analytical_reasoning", "verbal_reasoning"),
    "stock_pitch_competition": ("analytical_reasoning", "verbal_reasoning"),
    "journalism_award": _WRITING,
    "juried_arts_show": ("creative_aptitude", "stress_resilience"),
    "performance": ("creative_aptitude", "stress_resilience"),
}
PUBLISH_APTITUDES: Dict[str, Tuple[str, str]] = {
    "conference_paper": _ANALYTICAL,
    "journal": _ANALYTICAL,
    "workshop": _ANALYTICAL,
    "poster": _ANALYTICAL,
    "demo": ("analytical_reasoning", "creative_aptitude"),
    "policy_memo": ("verbal_reasoning", "analytical_reasoning"),
    "article": _WRITING,
    "newsletter": _WRITING,
    "podcast": ("verbal_reasoning", "social_aptitude"),
    "video": ("creative_aptitude", "social_aptitude"),
    "portfolio_piece": ("creative_aptitude", "drive_discipline"),
}
CREATIVE_SUBMISSION_APTITUDES: Tuple[str, str] = ("creative_aptitude", "verbal_reasoning")
INDEPENDENT_WORK_APTITUDES: Dict[str, Tuple[str, str]] = {
    "software": _ANALYTICAL,
    "open_source": _ANALYTICAL,
    "oss_maintainership": _ANALYTICAL,
    "maker": ("analytical_reasoning", "creative_aptitude"),
    "research_hobby": _ANALYTICAL,
    "creative": _WRITING,
    "writing_portfolio": _WRITING,
    "passion_project": ("creative_aptitude", "drive_discipline"),
    "investing_practice": ("analytical_reasoning", "uncertainty_tolerance"),
    "legal_writing": ("verbal_reasoning", "drive_discipline"),
    "client_project": ("social_aptitude", "analytical_reasoning"),
}
LANE_APTITUDES: Dict[str, Tuple[str, str]] = {
    "tech": _ANALYTICAL,
    "finance": ("analytical_reasoning", "stress_resilience"),
    "consulting": ("social_aptitude", "analytical_reasoning"),
    "law": ("verbal_reasoning", "drive_discipline"),
    "medicine": ("social_aptitude", "stress_resilience"),
    "creative": _WRITING,
    "gradschool": _ANALYTICAL,
}
ACTIVITY_APTITUDES: Dict[str, Tuple[str, str]] = {
    "research": _ANALYTICAL,
    "thesis_writing": ("analytical_reasoning", "verbal_reasoning"),
    "volunteering": ("social_aptitude", "stress_resilience"),
    "club_leadership": ("social_aptitude", "drive_discipline"),
}


def _aptitude(state: Dict[str, Any], name: str) -> float:
    return min(1.0, max(0.0, to_float(state.get(name), 0.5)))


def route_fit(state: Dict[str, Any], aptitudes: Iterable[str] | None) -> str | None:
    """``high``, ``medium``, or ``low`` fit for a route drawing on ``aptitudes``."""
    names = [a for a in (aptitudes or ()) if a in APTITUDES]
    if not names:
        return None
    score = sum(_aptitude(state, a) for a in names) / len(names)
    baseline = sum(_aptitude(state, a) for a in APTITUDES) / len(APTITUDES)
    if score < LOW_FIT_CEILING or score <= baseline - FIT_MARGIN:
        return "low"
    if score >= HIGH_FIT_FLOOR and score >= baseline + FIT_MARGIN:
        return "high"
    return "medium"


def competition_aptitudes(args: Dict[str, Any]) -> Tuple[str, str] | None:
    return COMPETITION_APTITUDES.get(norm(args.get("type")))


def evaluation_aptitudes(name: str, args: Dict[str, Any]) -> Tuple[str, str] | None:
    if name == "publish":
        return PUBLISH_APTITUDES.get(norm(args.get("type")))
    if name == "submit_creative_work":
        return CREATIVE_SUBMISSION_APTITUDES
    return None


def activity_aptitudes(name: str, entry: Dict[str, Any]) -> Tuple[str, str] | None:
    """Aptitudes a project activity draws on, from engine-known enum fields."""
    if name == "independent_work":
        return INDEPENDENT_WORK_APTITUDES.get(norm(entry.get("type")))
    if name == "do_internship":
        kind = entry.get("type")
        return LANE_APTITUDES.get(subtype_lane(kind) or domain_lane(kind) or "")
    return ACTIVITY_APTITUDES.get(name)


LABELED_FITS = frozenset({"low"})


def annotate_route_fit(state: Dict[str, Any], requests: Dict[str, Any], action: Dict[str, Any]) -> None:
    """Add ``route_fit: low`` to competition, evaluation, and project-review requests with poor fit."""
    for item in requests.get("competitions") or []:
        fit = route_fit(state, competition_aptitudes(item.get("args") or {}))
        if fit in LABELED_FITS:
            item["route_fit"] = fit
    for item in requests.get("evaluations") or []:
        fit = route_fit(state, evaluation_aptitudes(str(item.get("name") or ""), item.get("args") or {}))
        if fit in LABELED_FITS:
            item["route_fit"] = fit
    reviews = requests.get("project_reviews") or []
    if not reviews:
        return
    # A project's route is the kind of work with the most hours this quarter.
    hours_by: Dict[str, Dict[Tuple[str, str], float]] = {}
    for name, entry in project_work_entries(action):
        aptitudes = activity_aptitudes(name, entry)
        if not aptitudes:
            continue
        per = hours_by.setdefault(str(entry.get("project_id")).strip(), {})
        per[aptitudes] = per.get(aptitudes, 0.0) + max(0.0, to_float(entry.get("hours")))
    for item in reviews:
        per = hours_by.get(str(item.get("project_id") or ""))
        if not per:
            continue
        fit = route_fit(state, max(per, key=per.get))
        if fit in LABELED_FITS:
            item["route_fit"] = fit
