"""Academic, application, and typed-action validation rules."""

from __future__ import annotations

from typing import Any

from ..updates.academic_lifecycle import (
    COTERM_FIRST_STEP,
    COTERM_LAST_STEP,
    COTERM_MIN_DEGREE_PROGRESS,
    DEGREE_UNITS,
    MAX_UNIT_HOURS_PER_COURSE,
    coterm_units_met,
    coursework_unit_hours,
    merged_coursework_groups,
)
from .activities import INTERNSHIP_SUBTYPES
from .normalize import DEPARTMENT_ALIASES, canonical_department
from ..updates.common import (
    GRAD_LANE_SUBTYPES,
    MED_PROGRAM_SUBTYPES,
    PROGRAM_ADMIT_TYPES,
    canonical_major,
    domain_lane,
    entry_hours,
    is_declared_major,
    known_major_name,
    label_key,
    major_value_error,
    norm,
    structural_args,
    subtype_lane,
)
from ..updates.quarters import SUMMER_STEPS, final_school_application_step
from ..updates.schema_config import COMPETITION_TYPE_TO_DOMAIN


# Stanford-style load: 12 units minimum ≈ 12 × 3 instructional hrs/wk.
MIN_COURSEWORK_HRS_WEEK_ACADEMIC = 36


def effective_major(action: dict, state: dict) -> Any:
    """The major in force for this step: a valid same-step declare_major, else state."""
    for args in reversed(structural_args(action, "declare_major")):
        major = args.get("major")
        if major_value_error(major) is None:
            return major
    return state.get("major_type")


def _coterm_eligibility_errors(step: int, state: dict, major: Any) -> list[str]:
    label = "apply_to_program(type=grad_school, subtype=coterm)"
    if not COTERM_FIRST_STEP <= step <= COTERM_LAST_STEP:
        return [
            f"{label}: only available at steps {COTERM_FIRST_STEP}-{COTERM_LAST_STEP} "
            "(before the final undergraduate quarter), and only once degree_progress "
            f">= {COTERM_MIN_DEGREE_PROGRESS:.3f}. Current step: {step}."
        ]
    errors = []
    if not is_declared_major(major):
        errors.append(f"{label}: requires a declared major.")
    try:
        progress = float(state.get("degree_progress") or 0.0)
    except (TypeError, ValueError):
        progress = 0.0
    if not coterm_units_met(progress):
        coterm_units = COTERM_MIN_DEGREE_PROGRESS * DEGREE_UNITS
        errors.append(
            f"{label}: requires {coterm_units:.0f} of {DEGREE_UNITS} units (degree_progress >= "
            f"{COTERM_MIN_DEGREE_PROGRESS:.3f}); credited units {progress * DEGREE_UNITS:.2f} "
            f"of {coterm_units:.0f} (degree_progress {progress:.4f})."
        )
    return errors

# Subtrack values valid for finance/consulting/tech/legal/medicine/creative
# subtypes on apply_for_position and do_internship. `generalist` is shared
# across all subtypes (means "unspecified lane"). Startup founder/employee
# activity is modeled through startup_work.
FINANCE_SUBTRACKS = frozenset({
    "ibd", "s_and_t", "hf_quant", "fintech", "trading_engineering",
    "systematic_investing", "risk_analytics", "pe_buyside",
    "asset_management_research", "corp_finance", "wealth_mgmt", "generalist",
})
CONSULTING_SUBTRACKS = frozenset({
    "strategy", "implementation", "operations", "public_sector",
    "healthcare", "financial_services", "risk_regulatory", "generalist",
})
TECH_SUBTRACKS = frozenset({
    "swe", "ml_research", "infra_devops", "hardware",
    "product", "security", "quant_tech", "startup_employee", "generalist",
})
LAW_SUBTRACKS = frozenset({
    "corporate", "litigation", "public_interest", "public_sector",
    "ip", "criminal", "judicial_internship", "legal_research_policy", "generalist",
})
MED_SUBTRACKS = frozenset({
    "research_track", "clinical_service", "primary_care",
    "surgical", "psychiatry", "emergency", "public_health", "osteopathic",
    "generalist",
})
CREATIVE_SUBTRACKS = frozenset({
    "visual_art", "performing_art", "music_composition", "writing_publishing",
    "film_video", "design", "journalism", "generalist",
})

_SUBTRACKS_BY_SUBTYPE = {
    "finance": FINANCE_SUBTRACKS,
    "consulting": CONSULTING_SUBTRACKS,
    "tech": TECH_SUBTRACKS,
    "legal": LAW_SUBTRACKS,
    "medicine": MED_SUBTRACKS,
    "creative": CREATIVE_SUBTRACKS,
}

# Allowed `subtype` values for apply_for_position by position_type.
# Mirrors the `allowed_subtypes` list under each entry in
# `subtype_position_map` in action.yaml — keep both in sync (action.yaml
# lists none for clinical_placement; Python allows only medicine, below).
# Dynamics stamps terminal offer rows with explicit `outcome_factor`; these
# constraints keep the action surface canonical before dynamics sees it.
APPLY_FOR_POSITION_SUBTYPES = {
    # Full-time jobs exist only for the four career lanes with an outcome
    # factor. Startup, medicine, law, and grad school use launch_startup or
    # apply_to_program instead.
    "job": frozenset({"tech", "finance", "consulting", "creative"}),
    "internship": INTERNSHIP_SUBTYPES,
    # Other position_types (research_position, ta_position, club_leadership,
    # ra_position) treat subtype as informational and do not constrain it;
    # absence means "no constraint." clinical_placement is below.
}
# Subtypes allowed (but not required) for position types that do not need one.
OPTIONAL_APPLY_FOR_POSITION_SUBTYPES = {
    "clinical_placement": frozenset({"medicine"}),
}

# Subtypes each school type accepts. Program types (selective_program,
# fellowship, accelerator, residency) take no subtype.
APPLY_TO_PROGRAM_SUBTYPES_BY_TYPE = {
    "med_school": MED_PROGRAM_SUBTYPES,
    "law_school": frozenset({"jd"}),
    "grad_school": frozenset({
        "phd", "ms", "masters", "ma", "msc", "ms_management", "mppm", "coterm",
    }),
}
# Allowed `subtype` values for apply_to_program (every school type's subtypes).
# Mirrors the enum on action.yaml's apply_to_program.subtype field.
APPLY_TO_PROGRAM_SUBTYPES = frozenset().union(*APPLY_TO_PROGRAM_SUBTYPES_BY_TYPE.values())

# STEM majors used by the patent-bar gate and the per-quarter STEM coursework
# entry cap. Broad legal IP work is open to non-STEM students.
_STEM_MAJORS = frozenset({
    "cs", "ee", "me", "bio", "chem", "math", "physics", "mat_sci", "bioe", "stats",
})


def apply_academic_coursework_minimum(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Per-course hour cap, and minimum weekly coursework on academic quarters.

    Every step: a coursework entry is one course and may carry at most
    ``MAX_UNIT_HOURS_PER_COURSE`` hrs/wk.

    The 36 hrs/wk floor counts unit-bearing hours (a same-quarter duplicate of
    one course counts once). Exempt: summer quarters; ``enrollment_status``
    on_leave/dropped_out; a non-academic ``study_abroad`` program; structural
    ``take_leave`` or ``drop_out`` this step. An ``academic_quarter`` study-abroad
    program is not exempt.
    """
    ta = action.get("time_allocation")
    coursework = ta.get("coursework") if isinstance(ta, dict) else None
    entries = [coursework] if isinstance(coursework, dict) else coursework
    for idx, item in enumerate(entries if isinstance(entries, list) else []):
        if isinstance(item, dict) and entry_hours(item) > MAX_UNIT_HOURS_PER_COURSE:
            errors.append(
                f"coursework[{idx}]: hours={entry_hours(item):g}; each coursework entry is "
                f"one course and earns units on at most {MAX_UNIT_HOURS_PER_COURSE} hrs/wk; "
                "split hours across courses."
            )
    if step in SUMMER_STEPS:
        return
    es = state.get("enrollment_status")
    if es == "dropped_out" or (es == "on_leave" and "return_from_leave" not in active_structural):
        return
    trips = structural_args(action, "study_abroad")
    if trips and all(norm(t.get("program_type")) != "academic_quarter" for t in trips):
        return
    if "take_leave" in active_structural or "drop_out" in active_structural:
        return

    if isinstance(coursework, list):
        stem_entries = sum(
            1 for item in coursework
            if isinstance(item, dict)
            and str(item.get("department") or "").lower() in _STEM_MAJORS
        )
        non_stem_entries = sum(1 for item in coursework if isinstance(item, dict)) - stem_entries
        if stem_entries > 5:
            errors.append(f"coursework: at most 5 STEM entries per quarter; got {stem_entries}")
        if non_stem_entries > 5:
            errors.append(
                f"coursework: at most 5 non-STEM entries per quarter; got {non_stem_entries}"
            )
    total = coursework_unit_hours(coursework)
    if total < MIN_COURSEWORK_HRS_WEEK_ACADEMIC:
        merged = merged_coursework_groups(coursework)
        merged_note = ""
        if merged:
            merged_note = (
                " Merged as one course (same department, level, and course_name): "
                + "; ".join(
                    " + ".join(f"coursework[{idx}]" for idx in group) for group in merged
                )
                + ". Give distinct courses distinct course_name values."
            )
        errors.append(
            f"course_requirement: Fall/Winter/Spring quarters require at least "
            f"{MIN_COURSEWORK_HRS_WEEK_ACADEMIC} hrs/wk of coursework (12 units × 3 hrs/unit); "
            f"got {total:g} (each course counts at most {MAX_UNIT_HOURS_PER_COURSE} hrs/wk "
            "and a repeated course in the same quarter counts once; list one entry per course). "
            "Exempt: summer quarter, enrollment on leave, a non-academic study_abroad program, "
            "or structural take_leave / drop_out this step. An academic_quarter study_abroad "
            "program is a regular course load."
            + merged_note
        )


# Declarable engineering and science majors (KNOWN_MAJORS names) that have
# no STEM department alias of their own. Matching is exact on the normalized
# canonical name: a word such as "engineering" inside another major ("History
# of Engineering") never makes it STEM.
_EXTRA_STEM_MAJOR_NAMES = frozenset({
    "engineering",
    "civil engineering",
    "aeronautics and astronautics",
    "management science and engineering",
    "biomedical computation",
    "energy science and engineering",
    "biomechanical engineering",
    "environmental systems engineering",
    "product design",
    "individually designed major in engineering",
    "geophysics",
    "earth and planetary sciences",
    "geological sciences",
})


# Agent-facing statement of which declared majors count as STEM.
STEM_MAJOR_RULE = (
    "STEM majors are engineering majors (e.g. Computer Science, Electrical, "
    "Mechanical, Chemical, Civil, Bioengineering, Aeronautics and Astronautics, "
    "Management Science and Engineering, Product Design, Engineering Physics) and "
    "physical, life, mathematical, and computer sciences (e.g. Physics, Chemistry, "
    "Biology, Human Biology, Mathematics, Mathematical and Computational Science, "
    "Data Science, Geophysics, Geological Sciences). Social sciences (including "
    "Economics and Psychology), humanities, and arts are not, nor are Symbolic "
    "Systems, Earth Systems, Architectural Design, Data Science and Social Systems, "
    "or the general Individually Designed Major."
)


def is_stem_major(major: Any) -> bool:
    """True for a declared major that canonicalizes exactly to a STEM department.

    An accepted alias is first mapped to its KNOWN_MAJORS name ("MechE" ->
    "Mechanical Engineering"), so it classifies like that major. The name is
    then canonicalized through the department alias table ("Mathematics" ->
    math, "Materials Science and Engineering" -> mat_sci) or matched exactly
    against a short list of engineering majors without an alias. Substrings
    never count: "Social Engineering" is not STEM.
    """
    if not is_declared_major(major):
        return False
    key = label_key(known_major_name(major) or canonical_major(major))
    department = str(canonical_department(key, DEPARTMENT_ALIASES)).lower()
    return department in _STEM_MAJORS or key in _EXTRA_STEM_MAJOR_NAMES


def apply_take_standardized_test_stem_gate(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """take_standardized_test(type=patent_bar) requires a declared STEM major.

    A declare_major in the same action counts.
    """
    major = effective_major(action, state)
    if is_stem_major(major):
        return
    for test_action in structural_args(action, "take_standardized_test"):
        if str(test_action.get("type") or "").lower() != "patent_bar":
            continue
        errors.append(
            f"take_standardized_test(type=patent_bar): requires a declared STEM "
            f"major; student major is {major!r}. {STEM_MAJOR_RULE}"
        )


def _check_subtrack(
    label: str,
    subtype: str,
    subtrack: Any,
    errors: list[str],
) -> None:
    """Append a hard-error if subtrack is supplied with a cross-subtype value.

    Finance, consulting, tech, legal, medicine, and creative subtypes are
    validated; other subtypes ignore the
    field. `generalist` is shared across all six and always valid.
    """
    if subtrack is None:
        return
    subtrack_val = str(subtrack).lower()
    allowed = _SUBTRACKS_BY_SUBTYPE.get(subtype)
    if allowed is not None and subtrack_val not in allowed:
        errors.append(
            f"{label}: subtrack={subtrack_val!r} is not valid for {subtype}. "
            f"Valid: {sorted(allowed)}."
        )


def apply_apply_for_position_subtype_constraint(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Reject apply_for_position subtype values outside the action spec.

    Internship and job applications must name their subtype: it sets the
    position (``internship:<subtype>``) and the outcome lane.
    """
    for args in structural_args(action, "apply_for_position"):
        position_type = str(args.get("position_type") or "").lower()
        subtype = args.get("subtype")
        optional = OPTIONAL_APPLY_FOR_POSITION_SUBTYPES.get(position_type)
        if optional is not None:
            if subtype is not None and str(subtype).strip() != "" and (
                norm(subtype) not in optional
            ):
                errors.append(
                    f"apply_for_position(position_type={position_type}, "
                    f"subtype={subtype!r}): subtype is not recognized for this "
                    f"position_type. Valid: {sorted(optional)} or omit subtype."
                )
            continue
        allowed = APPLY_FOR_POSITION_SUBTYPES.get(position_type)
        if allowed is None:
            continue  # position_type doesn't constrain subtype
        if subtype is None or str(subtype).strip() == "":
            errors.append(
                f"apply_for_position(position_type={position_type}): subtype is "
                f"required. Valid: {sorted(allowed)}."
            )
            continue
        subtype_val = str(subtype).lower()
        if subtype_val not in allowed:
            errors.append(
                f"apply_for_position(position_type={position_type}, "
                f"subtype={subtype!r}): subtype is not recognized for this "
                f"position_type. Valid: {sorted(allowed)}."
            )


def apply_apply_to_program_subtype_constraint(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Reject apply_to_program with a subtype that does not belong to its type.

    School types accept only their own subtypes (see
    ``APPLY_TO_PROGRAM_SUBTYPES_BY_TYPE``); program types take no subtype.
    """
    for args in structural_args(action, "apply_to_program"):
        subtype = args.get("subtype")
        if subtype is None or subtype == "":
            continue
        subtype_val = str(subtype).lower()
        if subtype_val not in APPLY_TO_PROGRAM_SUBTYPES:
            errors.append(
                f"apply_to_program(subtype={subtype!r}): subtype is not "
                f"recognized. Valid: {sorted(APPLY_TO_PROGRAM_SUBTYPES)}. "
                f"Omit subtype to fall back to type-based routing "
                f"(type=med_school → med_school_outcome, etc.)."
            )
            continue
        program_type = norm(args.get("type"))
        if not program_type:
            continue
        allowed = APPLY_TO_PROGRAM_SUBTYPES_BY_TYPE.get(program_type)
        if allowed is None:
            errors.append(
                f"apply_to_program(type={program_type}, subtype={subtype!r}): "
                f"type={program_type} takes no subtype; omit it."
            )
        elif subtype_val not in allowed:
            errors.append(
                f"apply_to_program(type={program_type}, subtype={subtype!r}): "
                f"subtype is not valid for this type. Valid: {sorted(allowed)}."
            )


def apply_apply_to_program_selective_program_domain_constraint(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Selective programs must declare the lane they are meant to serve."""
    for args in structural_args(action, "apply_to_program"):
        if str(args.get("type") or "").lower() != "selective_program":
            continue
        domain = norm(args.get("domain"))
        if not domain:
            errors.append(
                "apply_to_program(type=selective_program): domain is required "
                "so the resolver can judge same-track evidence."
            )


def apply_subtrack_subtype_consistency(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """subtrack values must match subtype/type when supplied.

    Validates every apply_for_position call (a step may contain several) and
    the do_internship time-allocations. Cross-subtype values for finance,
    consulting, tech, legal, medicine, or creative are rejected as hard
    errors; other subtypes ignore the
    field (no error). Unspecified subtrack always passes.
    """
    # apply_for_position — iterate raw list, since one step can fire several
    for args in structural_args(action, "apply_for_position"):
        subtype = str(args.get("subtype") or "").lower()
        # Hardware, biotech, and defense internships are tech-lane roles,
        # validated against the tech subtracks as do_internship is.
        is_internship = norm(args.get("position_type")) == "internship"
        scope = "tech" if is_internship and subtype_lane(subtype) == "tech" else subtype
        _check_subtrack(
            f"apply_for_position(subtype={subtype})",
            scope,
            args.get("subtrack"),
            errors,
        )

    # do_internship — one entry, or a list with one entry per internship
    ta = action.get("time_allocation") or {}
    if isinstance(ta, dict):
        intern = ta.get("do_internship")
        entries = intern if isinstance(intern, list) else [intern]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            itype = str(entry.get("type") or "").lower()
            # Hardware, biotech, and defense internships are tech-lane roles.
            scope = "tech" if subtype_lane(itype) == "tech" else itype
            _check_subtrack(
                f"do_internship(type={itype})",
                scope,
                entry.get("subtrack"),
                errors,
            )


_MAX_STANDARDIZED_TEST_ATTEMPTS_PER_TYPE = 3


def apply_take_standardized_test_attempt_cap(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Allow at most three sittings per test, or one per named language.

    Prior sittings are the larger of two counts: the engine-owned attempt log
    ``state['_standardized_test_attempts']`` (one entry per sitting, scored or
    not) and ``state['standardized_test_scores']`` (rows the engine writes from
    the dynamics model's evaluation).

    Every same-step occurrence is counted independently, closing the duplicate
    structural-action bypass.
    """
    test_scores = state.get("standardized_test_scores") or []
    attempt_log = state.get("_standardized_test_attempts") or []
    test_actions = structural_args(action, "take_standardized_test")
    same_step: dict[tuple[str, str], int] = {}
    for test_action in test_actions:
        test_type = test_action.get("type")
        if not isinstance(test_type, str) or not test_type:
            continue
        test_key = test_type.lower()
        language = str(test_action.get("language") or "")
        key = (test_key, language if test_key == "language_proficiency" else "")
        limit = 1 if test_key == "language_proficiency" else _MAX_STANDARDIZED_TEST_ATTEMPTS_PER_TYPE
        prior = _matching_test_steps(test_scores, test_key, language, "step_taken")
        logged = _matching_test_steps(attempt_log, test_key, language, "step")
        if len(logged) > len(prior):
            prior = logged
        used_now = same_step.get(key, 0)
        if len(prior) + used_now >= limit:
            descriptor = f", language={language}" if language else ""
            attempt_label = "attempt" if limit == 1 else "attempts"
            errors.append(
                f"take_standardized_test(type={test_type}{descriptor}): at most "
                f"{limit} {attempt_label}; prior steps={prior}, earlier this step={used_now}."
            )
        elif used_now >= 1:
            descriptor = f", language={language}" if language else ""
            errors.append(
                f"take_standardized_test(type={test_type}{descriptor}): at most "
                "one sitting per test/language in a quarter"
            )
        same_step[key] = used_now + 1


def _matching_test_steps(
    rows: Any,
    test_key: str,
    language: str,
    step_key: str,
) -> list[Any]:
    """Steps of rows for one test type (and language, for language_proficiency)."""
    steps: list[Any] = []
    if not isinstance(rows, list):
        return steps
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("test_type") or "").lower() != test_key:
            continue
        if test_key == "language_proficiency" and (
            str(entry.get("language") or "") != language
        ):
            continue
        steps.append(entry.get(step_key, "?"))
    return steps


def apply_self_published_tier_cap(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Self-published work has no external selection, so it targets limited only."""
    for args in structural_args(action, "publish"):
        review = norm(args.get("review_process"))
        tier = norm(args.get("target_tier"))
        if review == "self_published" and tier and tier != "limited":
            errors.append(
                "publish(review_process=self_published): self-published work has no "
                f"external selection, so target_tier must be 'limited' (got {tier!r}). "
                "Choose an editorial, juried, invited, or peer-reviewed venue to aim higher."
            )


def apply_apply_to_program_step_gate(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    episode_length: int | None = None,
) -> None:
    """apply_to_program enforces application-window step constraints.

    MD/DO/MD-PhD/MSTP, JD, and PhD/master's applications are open only at the
    final fall application step (:func:`~..quarters.final_school_application_step`,
    step 13 of 15). Coterm keeps its own window and unit gate. The window is
    keyed on the program ``type``. A subtype that does not belong to its type
    is reported by :func:`apply_apply_to_program_subtype_constraint`, so such
    a pair gets no window error here.
    """
    final_step = final_school_application_step(episode_length)
    for prog_action in structural_args(action, "apply_to_program"):
        program_type = str(prog_action.get("type", "")).lower()
        subtype = str(prog_action.get("subtype") or "").lower()
        if subtype and subtype not in APPLY_TO_PROGRAM_SUBTYPES_BY_TYPE.get(program_type, ()):
            continue
        if program_type == "grad_school" and subtype == "coterm":
            errors.extend(
                _coterm_eligibility_errors(step, state, effective_major(action, state))
            )
            continue
        if program_type not in SCHOOL_DEFAULT_SUBTYPE_LABELS or step == final_step:
            continue
        label = subtype or SCHOOL_DEFAULT_SUBTYPE_LABELS[program_type]
        errors.append(
            f"apply_to_program(type={program_type}, subtype={label}): only available at "
            f"step {final_step} (senior fall, the one application window for "
            f"medical, law, and PhD/master's programs). Current step: {step}."
        )


# School types gated to the final fall window, and the subtype label an
# error shows when the application names none.
SCHOOL_DEFAULT_SUBTYPE_LABELS = {
    "med_school": "md",
    "law_school": "jd",
    "grad_school": "phd/masters",
}


MAX_APPLICATIONS_PER_STEP = 6


def application_lane_key(name: str, args: dict) -> tuple[str, str]:
    """(position/program family, canonical lane) used for duplicate detection.

    - Internship and job applications use the subtype's outcome lane, so
      tech, hardware, biotech, and defense share the ``tech`` lane.
    - Research positions ignore subtype and key on the declared department.
    - The program ``type`` decides the family; subtype only splits lanes
      within it (it names the family only when ``type`` is missing).
    - Grad-school PhD / master's subtypes (or none) share the ``grad`` lane;
      a coterm application is its own lane. Med-school subtypes (or none)
      share the ``med`` lane; law school is the ``law`` lane.
    - Selective programs, fellowships, accelerators, and residencies ignore
      subtype and key on the declared domain (or department) lane.
    - Other position types (ta_position, club_leadership, clinical_placement,
      ra_position) ignore subtype: one application per position_type per tier.
    """
    subtype = norm(args.get("subtype"))
    if name == "apply_for_position":
        family = norm(args.get("position_type"))
        if family in ("internship", "job"):
            return family, subtype_lane(subtype) or subtype
        if family == "research_position":
            return family, norm(args.get("department"))
        return family, ""
    program = norm(args.get("type"))
    if program == "med_school" or (not program and subtype in MED_PROGRAM_SUBTYPES):
        return "med_school", "med"
    if program == "law_school" or (not program and subtype == "jd"):
        return "law_school", "law"
    if program == "grad_school":
        return program, "coterm" if subtype == "coterm" else (
            "grad" if subtype in GRAD_LANE_SUBTYPES else subtype
        )
    if program in PROGRAM_ADMIT_TYPES:
        domain = norm(args.get("domain"))
        return program, domain_lane(domain) or domain or norm(args.get("department"))
    return program, subtype


def apply_one_application_per_lane_tier(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """At most one application per (action, lane, tier) and six per step.

    The lane is canonical (see :func:`application_lane_key`): variant
    subtypes that feed the same outcome lane are one lane. The tier is
    target_tier or program_tier. A tier ladder within one lane is allowed;
    duplicate applications are not. ``apply_for_position`` and
    ``apply_to_program`` together are capped at six per step.
    """
    seen: set[tuple[str, str, str, str]] = set()
    total = 0
    for name, tier_arg in (
        ("apply_for_position", "target_tier"),
        ("apply_to_program", "program_tier"),
    ):
        for args in structural_args(action, name):
            total += 1
            family, lane = application_lane_key(name, args)
            key = (name, family, lane, norm(args.get(tier_arg)))
            if key in seen:
                errors.append(
                    f"{name}({family}, lane={lane or None}, {tier_arg}={key[3]}): "
                    "duplicate application. Submit at most one application per lane "
                    "and tier each step (subtypes that feed the same lane count as "
                    "one lane); apply at a different tier for a safety option."
                )
            seen.add(key)
    if total > MAX_APPLICATIONS_PER_STEP:
        errors.append(
            f"applications: at most {MAX_APPLICATIONS_PER_STEP} apply_for_position + "
            f"apply_to_program actions per step; got {total}."
        )


# Evaluation duplicate keys: at most one per key per step.
_EVALUATION_DUPLICATE_KEYS = {
    "publish": ("type", "target_tier"),
    "submit_creative_work": ("channel", "target_tier"),
    "found_organization": (),
    "form_team": (),
}
MAX_COMPETITIONS_PER_STEP = 2
MAX_SUBMISSIONS_PER_STEP = 3  # publish + submit_creative_work


def apply_one_evaluation_per_kind(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Per-step evaluation caps.

    At most one publish per (type, target_tier) and one creative submission
    per (channel, target_tier), with at most three of the two combined; at
    most two competitions, one per track (the lane its type feeds);
    ``found_organization`` and ``form_team`` once each.
    """

    for name, fields in _EVALUATION_DUPLICATE_KEYS.items():
        seen: set[tuple[str, ...]] = set()
        for args in structural_args(action, name):
            key = tuple(norm(args.get(field)) for field in fields)
            if key in seen:
                if fields:
                    detail = ", ".join(f"{f}={v or None}" for f, v in zip(fields, key))
                    errors.append(
                        f"{name}({detail}): duplicate submission. At most one {name} "
                        f"per ({', '.join(fields)}) each step."
                    )
                else:
                    errors.append(f"{name}: at most one {name} action per step.")
            seen.add(key)
    submissions = sum(
        len(structural_args(action, name))
        for name in ("publish", "submit_creative_work")
    )
    if submissions > MAX_SUBMISSIONS_PER_STEP:
        errors.append(
            f"publish + submit_creative_work: at most {MAX_SUBMISSIONS_PER_STEP} "
            f"per step combined; got {submissions}."
        )
    competitions = structural_args(action, "enter_competition")
    if len(competitions) > MAX_COMPETITIONS_PER_STEP:
        errors.append(
            f"enter_competition: at most {MAX_COMPETITIONS_PER_STEP} per step; "
            f"got {len(competitions)}."
        )
    tracks: set[str] = set()
    for args in competitions:
        ctype = norm(args.get("type"))
        track = COMPETITION_TYPE_TO_DOMAIN.get(ctype, ctype)
        if track in tracks:
            errors.append(
                f"enter_competition(type={ctype or None}): duplicate entry in the "
                f"{track or None} track. At most one competition per track each step."
            )
        tracks.add(track)


def apply_declare_major_value(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """declare_major must name a recognised Stanford major, once per step.

    The value must contain letters, use only letters, spaces, and
    ``& , ' - . ( ) /``, not be UNDECLARED-like, and name a major on the
    :data:`~..common.KNOWN_MAJORS` allowlist or one of its
    :data:`~..common.MAJOR_ALIASES` (the error lists the closest valid
    majors). Its 60-character cap is the action.yaml ``max_length``. The step
    window is the action.yaml ``availability``, which the engine's validator
    already enforces.
    """

    declarations = structural_args(action, "declare_major")
    if len(declarations) > 1:
        errors.append("declare_major: at most one declare_major action per step.")
    for args in declarations:
        major = args.get("major")
        reason = major_value_error(major)
        if reason:
            shown = major if not isinstance(major, str) else major[:80]
            errors.append(
                f"declare_major(major={shown!r}): {reason}. Name the major you are "
                "declaring, for example \"Computer Science\"."
            )


def apply_study_abroad_rules(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    max_uses: int = 1,
) -> None:
    """study_abroad: once per episode, once per step, never with leave or drop-out.

    While on leave it needs a return_from_leave in the same step. Coursework
    abroad is allowed only in an ``academic_quarter`` program.
    """
    trips = structural_args(action, "study_abroad")
    if not trips:
        return
    ta = action.get("time_allocation")
    if (
        isinstance(ta, dict)
        and entry_hours(ta.get("coursework")) > 0
        and any(norm(t.get("program_type")) != "academic_quarter" for t in trips)
    ):
        errors.append(
            "coursework with study_abroad is allowed only when program_type=academic_quarter."
        )
    if len(trips) > 1:
        errors.append("study_abroad: at most one study_abroad action per step.")
    for other in ("take_leave", "drop_out"):
        if structural_args(action, other):
            errors.append(
                f"study_abroad and {other} cannot both occur in a step; choose one."
            )
    if state.get("enrollment_status") == "on_leave" and not structural_args(
        action, "return_from_leave"
    ):
        errors.append(
            "study_abroad: unavailable while on leave unless you also "
            "return_from_leave this step."
        )
    used = int(state.get("_study_abroad_uses_count") or 0)
    if used >= max_uses:
        label = "one study-abroad quarter is" if max_uses == 1 else f"{max_uses} study-abroad quarters are"
        errors.append(f"study_abroad: at most {label} allowed per episode.")
