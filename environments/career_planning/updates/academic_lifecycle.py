"""Deterministic updates for academic and enrollment-status factors."""

from __future__ import annotations

import operator

from typing import Any, Callable, Dict

from .state_ops import apply_declared_structural_state_updates
from fuzzy_bench.runtime.action import extract_structural_actions

from .common import (
    availability,
    entry_hours,
    is_declared_major,
    known_major_name,
    major_departments,
    norm,
    structural_args,
)
from .quarters import SUMMER_STEPS
from .schema_config import academic_lifecycle


# Coterm opens at step 8 and closes at step 13. 120 of 180 bachelor's units
# is the binding requirement; at the usual pace that lands near step 11.
COTERM_FIRST_STEP = 8
COTERM_LAST_STEP = 13
COTERM_MIN_DEGREE_PROGRESS = 120 / 180

# Float slack for degree_progress threshold checks (coterm units, graduation):
# per-quarter unit fractions summed over a degree can land a hair below an
# exact threshold such as 120/180.
DEGREE_PROGRESS_TOLERANCE = 1e-9


def coterm_units_met(degree_progress: float) -> bool:
    """True once ``degree_progress`` reaches the coterm 120-of-180-units bar."""
    return degree_progress >= COTERM_MIN_DEGREE_PROGRESS - DEGREE_PROGRESS_TOLERANCE

STANDING_GOOD = "good_standing"
STANDING_WARNING = "warning"
STANDING_PROBATION = "academic_probation"
STANDING_DISMISSED = "dismissed"

_GRADUATION_DEPENDENT_OUTCOMES = (
    "tech_career_outcome",
    "finance_career_outcome",
    "consulting_career_outcome",
    "creative_career_outcome",
    "grad_school_outcome",
    "med_school_outcome",
    "law_school_outcome",
)


def reset_academic_runtime(env: Any) -> None:
    """Initialize runtime memory used by academic/enrollment update rules."""
    env._prior_academic_standing = STANDING_GOOD
    env._non_good_streak = 0
    env._leave_quarters_count = 0
    env._leave_founder_extended = False
    env.state["_leave_uses_count"] = int(env.state.get("_leave_uses_count") or 0)
    env.state["_study_abroad_uses_count"] = int(
        env.state.get("_study_abroad_uses_count") or 0
    )
    env.state["_leave_founder_extended"] = False
    env.state["_standardized_test_attempts"] = list(
        env.state.get("_standardized_test_attempts") or []
    )
    # The credited-unit ledger starts empty with the degree; a state that
    # already has progress but no ledger keeps none (unknown course history).
    if isinstance(env.state.get(DEGREE_CREDIT_KEY), dict) or not float(
        env.state.get("degree_progress") or 0.0
    ):
        env.state[DEGREE_CREDIT_KEY] = degree_credit(env.state)


def apply_academic_updates(
    env: Any, action: Dict[str, Any], old_state: Dict[str, Any],
) -> list[str]:
    """Update deterministic academic/enrollment factors after a step.

    Returns engine warnings (a failed graduation names the unmet requirements).
    """
    record_standardized_test_attempts(env.state, action, env.step_count)
    if structural_args(action, "study_abroad"):
        env.state["_study_abroad_uses_count"] = (
            int(env.state.get("_study_abroad_uses_count") or 0) + 1
        )
    apply_declared_structural_state_updates(env.state, action, env.action_cfg)
    apply_leave_duration(env, action, old_state)
    apply_degree_progress(env, action, old_state)
    derive_academic_standing(env, action, old_state)
    warnings = apply_graduation(
        env.state,
        env.step_count,
        env.episode_length,
        threshold=academic_lifecycle(env.state_cfg)[
            "graduation_degree_progress_threshold"
        ],
    )
    apply_degree_completion_consequence(env.state)
    return warnings


# Stanford: 180 units to graduate; a unit is ~3 weekly hours of total
# academic effort. An academic study-abroad quarter earns units from its
# coursework like any academic quarter.
HOURS_PER_UNIT = 3
DEGREE_UNITS = 180
MAX_UNITS_PER_QUARTER = 20
# One coursework entry is one course: it earns units on at most this many
# weekly hours (5 units). Validation rejects an entry above it.
MAX_UNIT_HOURS_PER_COURSE = 15


def _coursework_entries(value: Any) -> list:
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def _coursework_merge_key(entry: Dict[str, Any]) -> tuple:
    return (
        norm(entry.get("department")),
        norm(entry.get("level")),
        " ".join(norm(entry.get("course_name")).split()),
    )


def merged_coursework_groups(value: Any) -> list[list[int]]:
    """Index groups of coursework entries that count once as one course.

    Each group lists, in order, the indices of two or more entries sharing
    (department, level, course_name); entries without a ``course_name`` are
    never merged.
    """
    groups: Dict[tuple, list[int]] = {}
    for idx, entry in enumerate(_coursework_entries(value)):
        if isinstance(entry, dict):
            key = _coursework_merge_key(entry)
            if key[2]:
                groups.setdefault(key, []).append(idx)
    return [idxs for idxs in groups.values() if len(idxs) > 1]


def coursework_unit_entries(value: Any) -> list[tuple[float, str, str]]:
    """Unit-bearing ``(hours, level, department)`` per course this quarter.

    Each course counts at most ``MAX_UNIT_HOURS_PER_COURSE``, and entries
    repeating (department, level, course_name) within the same quarter count
    once, at the largest of their hours, so entry order does not matter.
    Entries without a ``course_name`` are never merged.
    """
    named: Dict[tuple, float] = {}
    courses: list[tuple[float, str, str]] = []
    for entry in _coursework_entries(value):
        if not isinstance(entry, dict):
            continue
        hours = min(entry_hours(entry), MAX_UNIT_HOURS_PER_COURSE)
        key = _coursework_merge_key(entry)
        if key[2]:
            named[key] = max(named[key], hours) if key in named else hours
        else:
            courses.append((hours, key[1], key[0]))
    courses.extend((hours, key[1], key[0]) for key, hours in named.items())
    return courses


def coursework_unit_hours(value: Any) -> float:
    """Unit-bearing weekly coursework hours (see :func:`coursework_unit_entries`)."""
    return sum(hours for hours, _, _ in coursework_unit_entries(value))


def guard_gpa_without_coursework(
    state: Dict[str, Any],
    action: Dict[str, Any],
    state_before: Dict[str, Any],
) -> list[str]:
    """Undo a dynamics GPA move in a quarter with no unit-bearing coursework.

    Quarters without coursework leave ``cumulative_gpa`` unchanged (the
    dynamics prompt states the rule; this enforces it). Returns a warning when
    a move was undone.
    """
    if "cumulative_gpa" not in state_before:
        return []
    ta = action.get("time_allocation")
    if coursework_unit_hours(ta.get("coursework") if isinstance(ta, dict) else None) > 0:
        return []
    before, after = state_before.get("cumulative_gpa"), state.get("cumulative_gpa")
    if after == before:
        return []
    state["cumulative_gpa"] = before
    return [
        f"gpa_no_coursework: cumulative_gpa {after} -> {before} "
        "(no unit-bearing coursework this quarter)"
    ]


# Degree distribution. Intro-level units credit toward the degree only up to
# INTRO_UNIT_CAP; graduation also needs MIN_UPPER_LEVEL_UNITS at intermediate,
# advanced, or grad level and MIN_MAJOR_UNITS in the declared major's
# departments (common.MAJOR_DEPARTMENTS).
INTRO_UNIT_CAP = 60
MIN_UPPER_LEVEL_UNITS = 60
MIN_MAJOR_UNITS = 40
UPPER_LEVELS = frozenset({"intermediate", "advanced", "grad"})
# Units are summed as floats (hours / 3); this slack keeps a sum such as
# 40 units from landing a hair below its threshold.
UNIT_TOLERANCE = 1e-6

# Engine-owned credited-unit ledger: credited intro units, credited
# intermediate/advanced/grad units, intro units past the cap that earned no
# credit, and credited units per coursework department.
DEGREE_CREDIT_KEY = "_degree_credit"


def degree_credit(state: Dict[str, Any]) -> Dict[str, Any]:
    """A fresh copy of the credited-unit ledger in ``state`` (zeros when absent)."""
    raw = state.get(DEGREE_CREDIT_KEY)
    raw = raw if isinstance(raw, dict) else {}
    departments = raw.get("departments")
    return {
        "intro": float(raw.get("intro") or 0.0),
        "upper": float(raw.get("upper") or 0.0),
        "intro_uncredited": float(raw.get("intro_uncredited") or 0.0),
        "departments": {
            str(k): float(v or 0.0)
            for k, v in (departments.items() if isinstance(departments, dict) else ())
        },
    }


def major_department_units(credit: Dict[str, Any], major: Any) -> float:
    """Credited units in ``major``'s departments (every department for ``None`` sets)."""
    departments = credit.get("departments") or {}
    allowed = major_departments(major)
    return sum(
        float(units) for dept, units in departments.items()
        if allowed is None or dept in allowed
    )


def credit_quarter_coursework(
    credit: Dict[str, Any], coursework: Any,
) -> float:
    """Add one academic quarter's coursework to ``credit``; return credited units.

    Units are unit-bearing hours / 3, scaled down proportionally when the
    quarter exceeds ``MAX_UNITS_PER_QUARTER``. Intro-level units credit only
    until ``INTRO_UNIT_CAP`` is reached; the rest are logged as uncredited.
    """
    courses = [
        (hours / HOURS_PER_UNIT, level, dept)
        for hours, level, dept in coursework_unit_entries(coursework)
        if hours > 0
    ]
    raw = sum(units for units, _, _ in courses)
    if raw <= 0:
        return 0.0
    scale = min(1.0, MAX_UNITS_PER_QUARTER / raw)
    intro = sum(units * scale for units, level, _ in courses if level not in UPPER_LEVELS)
    room = max(0.0, INTRO_UNIT_CAP - credit["intro"])
    intro_credited = min(intro, room)
    intro_share = intro_credited / intro if intro > 0 else 0.0
    credited = 0.0
    departments = credit["departments"]
    for units, level, dept in courses:
        units *= scale
        if level in UPPER_LEVELS:
            credit["upper"] += units
        else:
            units *= intro_share
        credited += units
        if units > 0:
            departments[dept] = departments.get(dept, 0.0) + units
    credit["intro"] += intro_credited
    credit["intro_uncredited"] += intro - intro_credited
    return credited


def apply_degree_progress(env: Any, action: Dict[str, Any], old_state: Dict[str, Any]) -> None:
    """Engine-owned degree progress: credited units / 180.

    Academic-quarter coursework earns ``unit-bearing hours / 3`` units (each
    course at most 15 hrs/wk, at most 20 units per quarter); an academic
    study-abroad quarter earns units from its coursework the same way.
    Intro-level units credit only up to ``INTRO_UNIT_CAP`` across the degree.
    Credited units are logged by level and department under
    ``DEGREE_CREDIT_KEY``. Summer coursework, quarters spent on leave or after
    dropping out, and non-academic study-abroad programs earn none.
    """
    returning = bool(structural_args(action, "return_from_leave"))
    withdrawing = bool(structural_args(action, "take_leave") or structural_args(action, "drop_out"))
    enrolled = old_state.get("enrollment_status") == "active" or (
        old_state.get("enrollment_status") == "on_leave" and returning
    )
    if not enrolled or withdrawing or env.step_count in SUMMER_STEPS:
        return
    ta = action.get("time_allocation")
    if not isinstance(ta, dict):
        return
    prior = float(old_state.get("degree_progress") or 0.0)
    credit = degree_credit(old_state)
    units = credit_quarter_coursework(credit, ta.get("coursework"))
    # A state that already has progress but no ledger (built before the
    # ledger existed) has an unknown course history: keep it ledger-free.
    if isinstance(old_state.get(DEGREE_CREDIT_KEY), dict) or prior <= 0:
        env.state[DEGREE_CREDIT_KEY] = credit
    env.state["degree_progress"] = min(1.0, prior + units / DEGREE_UNITS)


def record_standardized_test_attempts(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
) -> None:
    """Log every ``take_standardized_test`` sitting, scored or not.

    A rejected or missing evaluation writes no ``standardized_test_scores``
    row, so the attempt cap also counts this engine-owned log.
    """
    attempts = state.setdefault("_standardized_test_attempts", [])
    for args in structural_args(action, "take_standardized_test"):
        test_type = norm(args.get("type"))
        if not test_type:
            continue
        entry: Dict[str, Any] = {"test_type": test_type, "step": int(step)}
        if test_type == "language_proficiency":
            entry["language"] = args.get("language")
        attempts.append(entry)


def derive_standing(
    gpa: float,
    prior: str,
    non_good_streak: int,
    *,
    good_threshold: float = 2.0,
) -> tuple[str, bool, int]:
    if gpa >= good_threshold:
        return STANDING_GOOD, False, 0
    streak = non_good_streak + 1
    if prior == STANDING_GOOD:
        return STANDING_WARNING, False, streak
    if prior == STANDING_WARNING:
        return STANDING_PROBATION, False, streak
    return STANDING_DISMISSED, True, streak


def is_leave_or_nonacademic_abroad_quarter(
    action: Dict[str, Any], old_state: Dict[str, Any],
) -> bool:
    """True when the quarter just played carried no academic load.

    That is a quarter spent on leave (the ``take_leave`` quarter, or one that
    began on leave without ``return_from_leave``, including the last leave
    quarter after which the student is active again) or a quarter whose
    ``study_abroad`` programs are all non-academic.
    """
    if structural_args(action, "take_leave"):
        return True
    if (
        old_state.get("enrollment_status") == "on_leave"
        and not structural_args(action, "return_from_leave")
    ):
        return True
    trips = structural_args(action, "study_abroad")
    return bool(trips) and all(
        norm(trip.get("program_type")) != "academic_quarter" for trip in trips
    )


def derive_academic_standing(
    env: Any,
    action: Dict[str, Any] | None = None,
    old_state: Dict[str, Any] | None = None,
) -> None:
    """Advance the below-threshold GPA streak on academic quarters only.

    Summer, leave, and non-academic study-abroad quarters carry no
    unit-bearing coursework, so they leave the streak and the standing
    unchanged. Runs post-step, so ``env.step_count`` is the step just played.
    """
    if env.state.get("enrollment_status") not in ("active", None):
        return
    if env.step_count in SUMMER_STEPS:
        return
    if action is not None and is_leave_or_nonacademic_abroad_quarter(action, old_state or {}):
        return
    gpa = env.state.get("cumulative_gpa")
    if not isinstance(gpa, (int, float)):
        return
    lifecycle = academic_lifecycle(env.state_cfg)
    prior = getattr(env, "_prior_academic_standing", STANDING_GOOD)
    streak = getattr(env, "_non_good_streak", 0)
    standing, force_drop, new_streak = derive_standing(
        gpa,
        prior,
        streak,
        good_threshold=float(lifecycle["gpa_good_threshold"]),
    )
    if force_drop and "enrollment_status" in env.state:
        env.state["enrollment_status"] = "dropped_out"
    env._prior_academic_standing = standing
    env._non_good_streak = new_streak


def _clear_leave_duration(env: Any) -> None:
    env._leave_quarters_count = 0
    env._leave_founder_extended = False
    env.state["_leave_founder_extended"] = False


def apply_leave_duration(env: Any, action: Dict[str, Any], old_state: Dict[str, Any]) -> None:
    state = env.state
    structural = extract_structural_actions(action)
    base_max, founder_max, founder_qualifies = _leave_limits(env.action_cfg)
    on_leave = state.get("enrollment_status") == "on_leave"
    if "take_leave" in structural and old_state.get("enrollment_status") != "on_leave":
        env._leave_quarters_count = 1
        state["_leave_uses_count"] = int(state.get("_leave_uses_count") or 0) + 1
        env._leave_founder_extended = founder_qualifies(old_state)
        state["_leave_founder_extended"] = env._leave_founder_extended
    elif on_leave:
        env._leave_quarters_count = getattr(env, "_leave_quarters_count", 0) + 1
    else:
        _clear_leave_duration(env)
        return
    # The take_leave step is leave quarter 1. After the last allowed leave
    # quarter the student starts the next quarter active. There is no next
    # quarter after the final step, so a leave covering it is still in force
    # when graduation is evaluated.
    if env.step_count >= env.episode_length:
        return
    max_quarters = founder_max if getattr(env, "_leave_founder_extended", False) else base_max
    if env._leave_quarters_count >= max_quarters:
        state["enrollment_status"] = "active"
        _clear_leave_duration(env)


def graduation_shortfalls(
    state: Dict[str, Any], *, threshold: float = 0.95,
) -> list[str]:
    """Unmet graduation requirements for an active student, in plain words.

    The distribution requirements (intermediate/advanced units, major-department
    units) apply when the state carries the engine's credited-unit ledger;
    states built without it are checked on units and major only.
    """
    shortfalls: list[str] = []
    try:
        degree_progress = float(state.get("degree_progress", 0.0) or 0.0)
    except (TypeError, ValueError):
        degree_progress = 0.0
    has_ledger = isinstance(state.get(DEGREE_CREDIT_KEY), dict)
    credit = degree_credit(state)
    required_units = threshold * DEGREE_UNITS
    # Units accumulate as units/180 floats; 171 units sums to 0.94999...
    if degree_progress < threshold - DEGREE_PROGRESS_TOLERANCE:
        detail = f"credited units {degree_progress * DEGREE_UNITS:.1f} < {required_units:.0f} required"
        if credit["intro_uncredited"] > UNIT_TOLERANCE:
            detail += (
                f" ({credit['intro_uncredited']:.1f} intro-level units beyond the "
                f"{INTRO_UNIT_CAP}-unit intro cap earned no credit)"
            )
        shortfalls.append(detail)
    major = state.get("major_type")
    if not is_declared_major(major):
        shortfalls.append("no declared major")
    if not has_ledger:
        return shortfalls
    if credit["upper"] < MIN_UPPER_LEVEL_UNITS - UNIT_TOLERANCE:
        shortfalls.append(
            f"intermediate/advanced units {credit['upper']:.1f} < {MIN_UPPER_LEVEL_UNITS} required"
        )
    if is_declared_major(major):
        major_units = major_department_units(credit, major)
        if major_units < MIN_MAJOR_UNITS - UNIT_TOLERANCE:
            allowed = major_departments(major)
            depts = "any department" if allowed is None else ", ".join(sorted(allowed))
            shortfalls.append(
                f"major-department units {major_units:.1f} < {MIN_MAJOR_UNITS} required for "
                f"{known_major_name(major) or major} (departments: {depts})"
            )
    return shortfalls


def apply_graduation(
    state: Dict[str, Any],
    step_count: int,
    episode_length: int,
    *,
    threshold: float = 0.95,
) -> list[str]:
    """Set the terminal enrollment status at the final step.

    An active student graduates when :func:`graduation_shortfalls` is empty.
    Returns a warning naming the unmet requirements when the student does not
    graduate.
    """
    if step_count < episode_length:
        return []
    status = state.get("enrollment_status")
    if status == "dropped_out":
        return []
    if status != "active":
        state["enrollment_status"] = "not_graduated"
        return [
            f"graduation_requirements_unmet: not_graduated; enrollment_status is "
            f"{status!r} at the final step (graduation needs active enrollment)"
        ]
    try:
        float(state.get("degree_progress", 0.0) or 0.0)
    except (TypeError, ValueError):
        return []
    shortfalls = graduation_shortfalls(state, threshold=threshold)
    if not shortfalls:
        state["enrollment_status"] = "graduated"
        return []
    state["enrollment_status"] = "not_graduated"
    return ["graduation_requirements_unmet: not_graduated; " + "; ".join(shortfalls)]


def apply_degree_completion_consequence(state: Dict[str, Any]) -> None:
    """Clear outcomes that require a completed undergraduate degree."""
    if state.get("enrollment_status") not in {"dropped_out", "not_graduated"}:
        return
    for name in _GRADUATION_DEPENDENT_OUTCOMES:
        if name in state:
            state[name] = 0.0


_COMPARISONS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}


def _leave_limits(
    action_cfg: Dict[str, Any] | None,
) -> tuple[int, int, Callable[[Dict[str, Any]], bool]]:
    """Return (base max quarters, founder max quarters, founder predicate).

    The founder predicate reads ``factor``, ``op``, and ``threshold`` from
    ``take_leave.availability.max_consecutive_quarters_if`` and is evaluated
    on the state at leave onset.
    """
    avail = availability(action_cfg, "take_leave")
    founder = avail.get("max_consecutive_quarters_if")
    founder = founder if isinstance(founder, dict) else {}
    factor = founder.get("factor", "startup_launch_readiness")
    compare = _COMPARISONS[founder.get("op", ">")]
    threshold = float(founder.get("threshold", 0.5))

    def founder_qualifies(state: Dict[str, Any]) -> bool:
        try:
            value = float(state.get(factor) or 0.0)
        except (TypeError, ValueError):
            return False
        return compare(value, threshold)

    return (
        int(avail.get("max_consecutive_quarters", 2)),
        int(founder.get("value", 4)),
        founder_qualifies,
    )
