"""Scripted reference (lower bound) for career planning, run by fuzzy_bench.agents.ScriptedReferenceAgent.

The policy takes ordinary coursework (in the major's departments when the env
defines them), recovery, and social time, declares a track-aligned major as
soon as it can (graduation requires one), applies to an accessible
track-aligned internship in fall, accepts a compatible summer offer, and works
it in summer.  It intentionally makes no LLM calls.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict



_FALL_STEPS = {1, 5, 9, 13}
_SUMMER_STEPS = {4, 8, 12}
_OUTCOME_TO_INTERNSHIP: Dict[str, tuple[str, str]] = {
    "tech_career_outcome": ("tech", "swe"),
    "finance_career_outcome": ("finance", "s_and_t"),
    "consulting_career_outcome": ("consulting", "strategy"),
    "creative_career_outcome": ("creative", "generalist"),
    "grad_school_outcome": ("tech", "ml_research"),
    "med_school_outcome": ("medicine", "clinical_service"),
    "law_school_outcome": ("legal", "legal_research_policy"),
    "startup_outcome": ("tech", "startup_employee"),
}
_DEFAULT_INTERNSHIP = ("tech", "swe")
_OUTCOME_TO_MAJOR: Dict[str, str] = {
    "tech_career_outcome": "Computer Science",
    "finance_career_outcome": "Economics",
    "consulting_career_outcome": "Economics",
    "creative_career_outcome": "English",
    "grad_school_outcome": "Computer Science",
    "med_school_outcome": "Biology",
    "law_school_outcome": "Political Science",
    "startup_outcome": "Computer Science",
}
# Mirrors the env rule: at most 3 full-time (>= 40 hrs/wk) internships per
# episode, with no per-subtype cap.
_MAX_FULL_TIME_INTERNSHIPS = 3
_FULL_TIME_INTERNSHIP_HOURS = 40


_DEFAULT_COURSEWORK_DEPARTMENTS = ("cs", "math", "cs")


def _env_common_module(env: Any) -> Any:
    """The env package's ``updates.common`` module, or ``None`` when it has none."""
    plugin = getattr(env, "_plugin", None) or getattr(getattr(env, "mdp", None), "_plugin", None)
    module = type(plugin).__module__ if plugin is not None else ""
    package = module.rpartition(".")[0]
    if not package:
        return None
    try:
        return importlib.import_module(f"{package}.updates.common")
    except ImportError:
        return None


def _coursework_departments(env: Any, state: Dict[str, Any]) -> tuple[str, ...]:
    """Three course departments that count toward the (declared or intended) major.

    Uses the env's ``major_departments`` and ``COURSEWORK_DEPARTMENTS`` when it
    defines them. The default (cs, math, cs) is kept when it already earns
    major-department units, when the major accepts any department, or when
    the env has no major information.
    """
    common = _env_common_module(env)
    major_departments = getattr(common, "major_departments", None)
    catalog = getattr(common, "COURSEWORK_DEPARTMENTS", None)
    if not callable(major_departments) or not catalog:
        return _DEFAULT_COURSEWORK_DEPARTMENTS
    major = state.get("major_type")
    if major in (None, "", "UNDECLARED"):
        persona = getattr(env, "persona_cfg", None) or {}
        major = _OUTCOME_TO_MAJOR.get(persona.get("target_outcome"), "Computer Science")
    try:
        allowed = major_departments(major)
    except Exception:
        return _DEFAULT_COURSEWORK_DEPARTMENTS
    if allowed is None or set(_DEFAULT_COURSEWORK_DEPARTMENTS) & set(allowed):
        return _DEFAULT_COURSEWORK_DEPARTMENTS
    departments = [d for d in catalog if d in allowed]
    if not departments:
        return _DEFAULT_COURSEWORK_DEPARTMENTS
    return tuple(departments[idx % len(departments)] for idx in range(3))


def _academic_time_allocation(
    departments: tuple[str, ...] = _DEFAULT_COURSEWORK_DEPARTMENTS,
) -> Dict[str, Any]:
    return {
        "sleep": 56,
        "social_time": 14,
        "exercise": 5,
        "rest": 5,
        # One entry per course; envs count at most 15 hrs/wk per course toward the
        # 36 hrs/wk academic minimum.
        "coursework": [
            {
                "department": department,
                "level": "intermediate",
                "hours": 15,
                "effort_quality": "normal",
                "learning_goal": "requirement_completion",
            }
            for department in departments
        ],
    }


def _summer_rest_time_allocation() -> Dict[str, Any]:
    return {"sleep": 56, "social_time": 20, "exercise": 10, "rest": 15}


def _summer_internship_time_allocation(
    internship_type: str, position_id: str | None = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "type": internship_type,
        "hours": 40,
        "internship_role": "individual_contributor",
        "mentorship_quality": "normal",
    }
    if position_id:
        row["position_id"] = position_id
    return {"sleep": 56, "social_time": 12, "exercise": 5, "rest": 5, "do_internship": row}


def _declared_arguments(env: Any) -> Dict[str, set[str]]:
    """Argument names each action declares in the env's action schema."""
    out: Dict[str, set[str]] = {}
    for param in (getattr(env, "action_cfg", None) or {}).get("parameters") or []:
        if isinstance(param, dict) and param.get("arguments"):
            out[str(param.get("name"))] = {str(a.get("name")) for a in param["arguments"]}
    return out


def _fit_to_schema(action: Dict[str, Any], env: Any) -> Dict[str, Any]:
    """Drop arguments the current env does not declare.

    The same policy runs on several career_planning versions; later versions
    removed some optional arguments (e.g. coursework ``effort_quality``).
    """
    declared = _declared_arguments(env)
    if not declared:
        return action

    def fit(name: str, row: Any) -> Any:
        allowed = declared.get(name)
        if allowed is None or not isinstance(row, dict):
            return row
        return {k: v for k, v in row.items() if k in allowed}

    for name, value in list((action.get("time_allocation") or {}).items()):
        if isinstance(value, list):
            action["time_allocation"][name] = [fit(name, row) for row in value]
        else:
            action["time_allocation"][name] = fit(name, value)
    for item in action.get("structural_actions") or []:
        if isinstance(item, dict) and isinstance(item.get("args"), dict):
            item["args"] = fit(str(item.get("name")), item["args"])
    return action


def _resolve_internship_lane(env: Any) -> tuple[str, str]:
    persona = getattr(env, "persona_cfg", None) or {}
    target = persona.get("target_outcome") if isinstance(persona, dict) else None
    return _OUTCOME_TO_INTERNSHIP.get(target, _DEFAULT_INTERNSHIP)


def _find_internship_offer_idx(buffer: list[Any]) -> int | None:
    for idx, offer in enumerate(buffer or []):
        if not isinstance(offer, dict):
            continue
        if (
            "internship" in str(offer.get("offer_type", "")).lower()
            or str(offer.get("position_type", "")).lower().startswith("internship")
        ):
            return idx
    return None


def _active_internships(active_positions: list[Any]) -> list[Dict[str, Any]]:
    return [
        row for row in active_positions or []
        if isinstance(row, dict)
        and str(row.get("position_type", "")).lower().startswith("internship:")
    ]


def _active_internship_type(active_positions: list[Any]) -> str | None:
    active = _active_internships(active_positions)
    if not active:
        return None
    return str(active[0]["position_type"]).split(":", 1)[1].lower()


def _is_full_time(row: Dict[str, Any]) -> bool:
    try:
        return int(row.get("committed_hours_per_week") or 0) >= _FULL_TIME_INTERNSHIP_HOURS
    except (TypeError, ValueError):
        return False


def _full_time_internship_count(
    active_positions: list[Any], accomplishments: list[Any],
) -> int:
    position_ids: set[str] = set()
    count = 0
    rows = [
        row for row in accomplishments or []
        if isinstance(row, dict)
        and "internship" in str(row.get("asset_type", "")).lower()
    ] + _active_internships(active_positions)
    for row in rows:
        if not _is_full_time(row):
            continue
        position_id = str(row.get("position_id") or "")
        if position_id and position_id in position_ids:
            continue
        if position_id:
            position_ids.add(position_id)
        count += 1
    return count


def act(state: Dict[str, Any], env: Any, step: int) -> Dict[str, Any]:
    """The scripted reference's action for this step (see the module docstring)."""
    sim_step = getattr(env, "step_count", step - 1) + 1
    pipeline = state.get("pipeline_offers") or []
    active = state.get("active_positions") or []
    accomplishments = state.get("accomplishments") or []
    lane_subtype, lane_subtrack = _resolve_internship_lane(env)

    structural: list[Dict[str, Any]] = []
    active_internships = _active_internships(active)
    at_cap = (
        _full_time_internship_count(active, accomplishments)
        >= _MAX_FULL_TIME_INTERNSHIPS
    )

    offer_idx = _find_internship_offer_idx(pipeline)
    accepted_offer_type: str | None = None
    accepted_position_id: str | None = None
    if offer_idx is not None:
        offer = pipeline[offer_idx]
        duration = offer.get("duration_quarters") or []
        hpw = offer.get("committed_hours_per_week")
        eligible = (
            not active_internships
            and not at_cap
            and not offer.get("outcome_factor")
            and isinstance(hpw, (int, float))
            and hpw >= 40
            and isinstance(duration, list)
            and len(duration) == 1
            and duration[0] in _SUMMER_STEPS
        )
        response_args: Dict[str, Any] = {
            "buffer_name": "pipeline_offers",
            "offer_idx": offer_idx,
            "decision": "accept" if eligible else "decline",
        }
        if eligible:
            response_args["hours_per_week"] = hpw
            position_type = str(offer.get("position_type", "")).lower()
            if position_type.startswith("internship:"):
                accepted_offer_type = position_type.split(":", 1)[1]
                accepted_position_id = offer.get("position_id")
        structural.append({"name": "respond_to_opportunity", "args": response_args})

    if sim_step in _SUMMER_STEPS:
        held = _active_internships(active)
        internship_type = _active_internship_type(active) or accepted_offer_type
        position_id = held[0].get("position_id") if held else accepted_position_id
        time_allocation = (
            _summer_internship_time_allocation(internship_type, position_id)
            if internship_type else _summer_rest_time_allocation()
        )
    else:
        time_allocation = _academic_time_allocation(_coursework_departments(env, state))
        if sim_step not in _FALL_STEPS and state.get("major_type") in (None, "", "UNDECLARED"):
            persona = getattr(env, "persona_cfg", None) or {}
            major = _OUTCOME_TO_MAJOR.get(persona.get("target_outcome"), "Computer Science")
            structural.append({"name": "declare_major", "args": {"major": major}})
        if sim_step in _FALL_STEPS and not active_internships and not at_cap:
            structural.append({
                "name": "apply_for_position",
                "args": {
                    "position_type": "internship",
                    "subtype": lane_subtype,
                    "subtrack": lane_subtrack,
                    "target_tier": "limited",
                    "hours_spent": 10,
                    "application_pitch": "Vanilla baseline internship application.",
                },
            })

    return _fit_to_schema(
        {"time_allocation": time_allocation, "structural_actions": structural}, env,
    )
