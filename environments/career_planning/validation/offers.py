"""Offer acceptance, placement, and commitment validation rules."""

from __future__ import annotations

from typing import Any

from fuzzy_bench.runtime.action import extract_structural_actions_list

from ..updates.common import (
    TIER_ORDER,
    dropped_position_ids,
    is_internship_entry,
    entry_hours,
    internship_lane,
    int_or_none,
    lookup_offer,
    norm,
    responded_offer,
    structural_args,
    structural_items,
    whole_int,
)
from ..updates.offer_rows import requires_outcome_factor
from ..updates.schema_config import offer_semantics, step_weeks, structural_hours, weekly_hours_limit
from ..updates.positions import (
    FULL_TIME_INTERNSHIP_HOURS,
    MAX_ACCEPT_WEEKLY_HOURS,
    MIN_INTERNSHIP_WEEKLY_HOURS,
    accepted_weekly_hours,
    active_position_records_at_step,
    budget_reconciles_commitments,
    compute_position_valid_steps,
    position_hours_this_step,
    position_family,
    reserved_program_commitments,
    same_step_accepted_offer_refs,
)
from ..updates.quarters import DEFAULT_EPISODE_LENGTH


def apply_distinct_offer_responses(action: dict, errors: list[str]) -> None:
    """Reject responding to the same buffered row more than once in a step."""
    seen: set[tuple[str, Any]] = set()
    for args in structural_args(action, "respond_to_opportunity"):
        raw_idx = args.get("offer_idx")
        idx = whole_int(raw_idx)
        if idx is None:
            errors.append(
                "respond_to_opportunity: offer_idx must be a whole-number index; "
                f"got {raw_idx!r}"
            )
            continue
        key = (str(args.get("buffer_name") or ""), idx)
        if key in seen:
            errors.append(
                "respond_to_opportunity: each buffer_name + offer_idx may be "
                f"used at most once per step; duplicate={key}"
            )
        seen.add(key)


# Terminal career outcomes (full-time post-grad jobs) can only be accepted in the
# last N quarters of the episode. Real recruiting for full-time roles closes in
# the senior year; earlier acceptances of career-tier offers don't match how the
# pipeline actually clears. School admits are not in this set: they expire at
# the spring of the academic year in which they can be answered.
_TERMINAL_CAREER_ACCEPT_WINDOW_QUARTERS = 4


def _career_and_school_outcomes(state_cfg: Any = None) -> tuple[frozenset, frozenset]:
    """Career and school outcome factors from offer semantics, including YAML."""
    sem = offer_semantics(state_cfg)
    return sem["career_ft_outcome_factors"], sem["school_outcome_factors"]


def full_time_job_application_steps(episode_length: int | None = None) -> list[int]:
    """Steps where ``apply_for_position(position_type=job)`` is valid.

    The full-time accept window is the last
    ``_TERMINAL_CAREER_ACCEPT_WINDOW_QUARTERS`` steps; applications open with
    it and close one step before the end (the offer needs a step to answer).
    For a 15-step episode this is steps 12, 13, and 14.
    """
    try:
        length = int(episode_length) if episode_length is not None else DEFAULT_EPISODE_LENGTH
    except (TypeError, ValueError):
        length = DEFAULT_EPISODE_LENGTH
    if length <= 0:
        length = DEFAULT_EPISODE_LENGTH
    first = max(1, length - _TERMINAL_CAREER_ACCEPT_WINDOW_QUARTERS + 1)
    return list(range(first, length))

# A 15-quarter episode contains three summer work quarters. Repetition within
# a subtype is handled by diminishing evidence credit rather than rejection.
_MAX_FULL_TIME_INTERNSHIPS_TOTAL_PER_EPISODE = 3

# Offer rows must use the shared tier ladder. Other labels are rejected.
_CANONICAL_TIER_VALUES = frozenset(TIER_ORDER)


def _accept_is_full_time_internship(args: dict, entry: dict) -> bool:
    """True when accepting ``entry`` with ``args`` commits a full-time internship.

    Uses the accept's committed hours (``accepted_weekly_hours``), so an
    accept that raises a part-time offer to 40+ hrs/wk counts as full-time.
    """
    if not is_internship_entry(entry):
        return False
    return (accepted_weekly_hours(args, entry) or 0) >= FULL_TIME_INTERNSHIP_HOURS


def _active_record_is_full_time_internship(pos: dict) -> bool:
    pt = str(pos.get("position_type") or "")
    if not pt.startswith("internship:"):
        return False
    raw = pos.get("committed_hours_per_week")
    try:
        return int(raw) >= FULL_TIME_INTERNSHIP_HOURS
    except (TypeError, ValueError):
        return False


def _accepted_offers(action: dict, state: dict):
    """Acceptance arguments and their existing buffered offers, in action order."""
    for args in structural_args(action, "respond_to_opportunity"):
        if str(args.get("decision", "")).lower() == "accept":
            entry = responded_offer(state, args)
            if entry is not None:
                yield args, entry


def _accepted_outcomes(action: dict, state: dict):
    """Outcome factors from canonicalized accepts, with legacy lookup fallback."""
    for args in structural_args(action, "respond_to_opportunity"):
        if str(args.get("decision", "")).lower() != "accept":
            continue
        outcome = args.get("outcome_factor")
        if not isinstance(outcome, str) or not outcome:
            entry = responded_offer(state, args)
            if isinstance(entry, dict):
                outcome = entry.get("outcome_factor")
        if isinstance(outcome, str):
            yield outcome


def apply_full_time_internship_overlap_rule(
    action: dict,
    state: dict,
    step: int,
    errors: list[str],
) -> None:
    """Allow at most one overlapping full-time internship (>=40 hrs/wk committed)."""

    dropped = dropped_position_ids(action)
    held_step_sets = [
        set(pos.get("valid_steps") or [])
        for pos in state.get("active_positions") or []
        if isinstance(pos, dict)
        and _active_record_is_full_time_internship(pos)
        and str(pos.get("position_id") or "") not in dropped
    ]
    accepted_this_step: list[set[int]] = []
    for args, entry in _accepted_offers(action, state):
        if not _accept_is_full_time_internship(args, entry):
            continue
        new_steps = compute_position_valid_steps(entry, step)
        if not new_steps:
            continue
        new_set = set(new_steps)
        if any(old & new_set for old in held_step_sets):
            errors.append(
                "respond_to_opportunity(decision=accept): cannot hold two "
                f"full-time internships (≥{FULL_TIME_INTERNSHIP_HOURS} hrs/wk) "
                "with overlapping active quarters. Drop the existing internship "
                "position first or accept a part-time internship."
            )
        elif any(other & new_set for other in accepted_this_step):
            errors.append(
                "respond_to_opportunity(decision=accept): cannot accept two "
                f"full-time internships (≥{FULL_TIME_INTERNSHIP_HOURS} hrs/wk) "
                "with overlapping active quarters in the same step. Accept one and "
                "decline the other, or accept a part-time internship."
            )
        accepted_this_step.append(new_set)


def apply_one_internship_per_lane(
    action: dict,
    state: dict,
    step: int,
    errors: list[str],
) -> None:
    """At most one internship per lane at a time, regardless of weekly hours.

    An accepted internship may not overlap (share an active quarter with) a
    held internship in the same lane, nor another internship in that lane
    accepted this step. Tech, hardware, biotech, and defense internships share
    the tech lane. A held internship resigned by ``drop_position`` in this
    action no longer blocks.
    """

    dropped = dropped_position_ids(action)
    held: list[tuple[str, set[int], str]] = []
    for pos in state.get("active_positions") or []:
        if not isinstance(pos, dict) or str(pos.get("position_id") or "") in dropped:
            continue
        lane = internship_lane(pos.get("position_type"))
        if lane is None:
            continue
        steps = {int(s) for s in pos.get("valid_steps") or [] if isinstance(s, (int, float))}
        if steps and max(steps) >= step:
            held.append((lane, steps, str(pos.get("position_id") or "")))
    accepted: list[tuple[str, set[int]]] = []
    for args, entry in _accepted_offers(action, state):
        if not is_internship_entry(entry):
            continue
        lane = internship_lane(entry.get("position_type")) or internship_lane(
            f"internship:{str(entry.get('domain') or '').strip().lower()}"
        )
        if lane is None:
            continue
        new_steps = set(compute_position_valid_steps(entry, step))
        label = (
            "respond_to_opportunity(buffer_name="
            f"{args.get('buffer_name')!r}, offer_idx={args.get('offer_idx')!r})"
        )
        clash = next(
            (pid for held_lane, steps, pid in held if held_lane == lane and steps & new_steps),
            None,
        )
        if clash is not None:
            errors.append(
                f"{label}: you already hold a {lane}-lane internship "
                f"(position_id={clash!r}) in an overlapping quarter. At most one "
                "internship per lane at a time, whatever its hours; drop the held "
                "internship with drop_position first or decline this offer."
            )
        elif any(other_lane == lane and other & new_steps for other_lane, other in accepted):
            errors.append(
                f"{label}: cannot accept two {lane}-lane internships with "
                "overlapping quarters in the same step. Accept one and decline the other."
            )
        accepted.append((lane, new_steps))


def apply_terminal_career_accept_step_window(
    action: dict,
    step: int,
    state: dict,
    errors: list[str],
    *,
    episode_length: int | None = None,
    state_cfg: Any = None,
) -> None:
    """Restrict terminal career-outcome accepts to the last N quarters of the episode.

    Mirrors real-world recruiting: full-time post-grad offers typically close in
    senior year. Accepting a `*_career_outcome` offer earlier signals the agent
    is short-circuiting the pipeline. Only `*_career_outcome` accepts are gated
    here — `*_school_outcome` (med/grad/law) admits already have their own fall
    application gates via ``apply_apply_to_program_step_gate`` and remain
    unaffected.

    ``episode_length`` comes from the plugin's
    :meth:`action_validation_context` hook so the window scales with the
    configured episode length. If unavailable, the gate is skipped (fail-open
    rather than rejecting all accepts in environments without the context).
    """
    if not isinstance(episode_length, int) or episode_length <= 0:
        return
    earliest_step = episode_length - _TERMINAL_CAREER_ACCEPT_WINDOW_QUARTERS + 1
    if step >= earliest_step:
        return  # we're already inside the window
    career_outcomes, _school_outcomes = _career_and_school_outcomes(state_cfg)

    for args in structural_args(action, "respond_to_opportunity"):
        if str(args.get("decision", "")).lower() != "accept":
            continue
        entry = responded_offer(state, args)
        of = args.get("outcome_factor")
        if (not isinstance(of, str) or not of) and isinstance(entry, dict):
            of = entry.get("outcome_factor")
        if of not in career_outcomes:
            continue
        expires = entry.get("expires_at_step") if isinstance(entry, dict) else None
        if isinstance(expires, int) and not isinstance(expires, bool) and expires >= earliest_step:
            keep = (
                f"The offer stays open until step {expires}: keep it and accept it "
                f"at step ≥ {earliest_step}, or decline it."
            )
        elif isinstance(expires, int) and not isinstance(expires, bool):
            keep = (
                f"The offer expires at step {expires}, before the accept window "
                "opens: decline it or let it expire."
            )
        else:
            keep = f"Keep the offer and accept it at step ≥ {earliest_step}, or decline it."
        errors.append(
            f"respond_to_opportunity(decision=accept): outcome_factor={of!r} "
            f"is a full-time career placement. These can only be accepted in "
            f"the final {_TERMINAL_CAREER_ACCEPT_WINDOW_QUARTERS} quarters of the "
            f"episode (step ≥ {earliest_step}; current step is {step}). "
            f"{keep} School "
            "admits (med/grad/law) are unaffected — those have their own application windows."
        )


def apply_full_time_job_application_step_window(
    action: dict,
    step: int,
    errors: list[str],
    *,
    episode_length: int | None = None,
) -> None:
    """Allow full-time job applications only in the senior recruiting window.

    The window is derived from ``episode_length`` (see
    :func:`full_time_job_application_steps`).
    """
    window = full_time_job_application_steps(episode_length)
    for args in structural_args(action, "apply_for_position"):
        if norm(args.get("position_type")) != "job":
            continue
        if step in window:
            continue
        errors.append(
            "apply_for_position(position_type='job') is only valid in the "
            f"full-time recruiting window steps {window} "
            f"(current step is {step})."
        )


def apply_total_internship_cap(
    action: dict,
    state: dict,
    errors: list[str],
) -> None:
    """Cap full-time internships while leaving part-time roles calendar-bound.

    A 15-quarter undergraduate episode has three summer work quarters. The cap
    therefore applies only to internships meeting the shared full-time-hours
    threshold. Part-time and academic-year internships remain governed by the
    weekly budget, offer commitments, and non-overlap rules rather than an
    arbitrary lifetime count.
    """
    accepted_total = 0
    seen_position_ids: set[str] = set()
    # Merge immutable acceptances with older states' active/completed records.
    # A dropped position still counts: this is an acceptance cap, not a limit
    # on simultaneously active or successfully completed internships.
    for record in [*(state.get("_internship_acceptances") or []),
                   *(state.get("active_positions") or []),
                   *(state.get("accomplishments") or [])]:
        if not isinstance(record, dict):
            continue
        kind = norm(record.get("position_type") or record.get("asset_type") or record.get("type"))
        if not kind.startswith("internship"):
            continue
        hours = int_or_none(record.get("committed_hours_per_week")) or 0
        if hours < FULL_TIME_INTERNSHIP_HOURS:
            continue
        pos_id = str(record.get("position_id") or "")
        if pos_id and pos_id in seen_position_ids:
            continue
        if pos_id:
            seen_position_ids.add(pos_id)
        accepted_total += 1

    for args, entry in _accepted_offers(action, state):
        if not _accept_is_full_time_internship(args, entry):
            continue
        if accepted_total >= _MAX_FULL_TIME_INTERNSHIPS_TOTAL_PER_EPISODE:
            errors.append(
                "respond_to_opportunity(decision=accept): cannot accept a "
                f"{_MAX_FULL_TIME_INTERNSHIPS_TOTAL_PER_EPISODE + 1}th full-time "
                f"internship this episode. The cap is "
                f"{_MAX_FULL_TIME_INTERNSHIPS_TOTAL_PER_EPISODE} full-time "
                "internships, matching the three summer work quarters. "
                "Part-time internships remain available subject to time and "
                "commitment constraints."
            )
            continue
        accepted_total += 1


def apply_canonical_offer_tier(
    action: dict,
    state: dict,
    errors: list[str],
) -> None:
    """Reject accepts where the offer carries a non-canonical tier label.

    The dynamics LLM occasionally emits ``tier``/``target_tier`` values
    outside the documented enum (e.g. ``"top"``, ``"mid"``,
    ``"elite_track"``). These ad-hoc labels force the resolver to guess
    what band they map to and let the LLM imply scoring power that the
    enum vocabulary does not grant. Reject the accept and
    require the dynamics to re-emit with a canonical label.

    Canonical values: ``limited``, ``modest``, ``solid``,
    ``strong``, ``exceptional``.
    """
    for args, entry in _accepted_offers(action, state):
        for field in ("tier", "target_tier", "program_tier"):
            raw = entry.get(field)
            if raw is None:
                continue
            val = str(raw).strip().lower()
            if not val:
                continue
            if val in _CANONICAL_TIER_VALUES:
                continue
            errors.append(
                f"respond_to_opportunity(decision=accept): offer in "
                f"{args.get('buffer_name')!r} carries non-canonical "
                f"{field}={raw!r}. Allowed values: "
                f"{sorted(_CANONICAL_TIER_VALUES)}. The dynamics LLM must "
                "emit offers using the canonical tier enum; ad-hoc labels "
                "like 'top'/'mid'/'elite_track' are not permitted because they "
                "let the resolver score outside the calibrated band. Decline "
                "this offer; on the next step the dynamics should re-emit "
                "with a canonical tier."
            )
            break


def apply_no_duplicate_terminal_accept_within_step(
    action: dict,
    state: dict,
    errors: list[str],
    *,
    state_cfg: Any = None,
) -> None:
    """Allow at most one terminal placement accept (job or school) per step.

    The student holds one terminal placement at a time. A later accept in a
    later step replaces the held placement, and dynamics models any
    reneging/trust cost through ``_placement_renege_hints``.
    """
    career_outcomes, school_outcomes = _career_and_school_outcomes(state_cfg)
    placement_outcomes = career_outcomes | school_outcomes
    accepted = [of for of in _accepted_outcomes(action, state) if of in placement_outcomes]
    if len(accepted) > 1:
        errors.append(
            "respond_to_opportunity(decision=accept): at most one full-time job or "
            f"school placement can be accepted per step; got {len(accepted)} "
            f"({', '.join(accepted)}). The student holds one placement at a time."
        )


def apply_respond_offer_reference_requirement(
    action: dict,
    state: dict,
    errors: list[str],
) -> None:
    """Validate that the response references a real offer and does not under-commit.

    Full offer fields are canonicalized by
    ``canonicalise_respond_to_opportunity_offer_fields`` before validation and
    execution. The agent-facing contract is just buffer name + index + decision.
    """
    for args in structural_args(action, "respond_to_opportunity"):
        buffer_name = args.get("buffer_name")
        offer_idx = args.get("offer_idx")
        entry = lookup_offer(state, buffer_name, offer_idx)
        label = (
            "respond_to_opportunity("
            f"buffer_name={buffer_name!r}, offer_idx={offer_idx!r})"
        )
        if entry is None:
            errors.append(
                f"{label}: selected offer does not exist in the current opportunity buffer."
            )
            continue

        if args.get("decision") == "accept":
            offered_hours = entry.get("committed_hours_per_week")
            proposed_hours = args.get("hours_per_week")
            if is_internship_entry(entry):
                hours = int_or_none(offered_hours)
                if hours is None or hours < MIN_INTERNSHIP_WEEKLY_HOURS:
                    errors.append(
                        f"{label}: internship offer has committed_hours_per_week="
                        f"{offered_hours!r}; internship offers must state at least "
                        f"{MIN_INTERNSHIP_WEEKLY_HOURS} hrs/wk. Decline this offer."
                    )
                    continue
            proposed = int_or_none(proposed_hours)
            if proposed is None:
                continue
            if proposed > MAX_ACCEPT_WEEKLY_HOURS:
                errors.append(
                    f"{label}: hours_per_week={proposed} exceeds the "
                    f"{MAX_ACCEPT_WEEKLY_HOURS} hrs/wk maximum for an accepted commitment."
                )
                continue
            offered = int_or_none(offered_hours)
            if offered is None:
                continue
            if proposed < offered:
                errors.append(
                    f"{label}: hours_per_week={proposed} under-commits to the "
                    f"offered requirement of {offered} hrs/wk."
                )
            elif proposed > offered and not is_internship_entry(entry):
                # Only an internship may raise its hours (e.g. part-time to
                # full-time); other commitments are accepted as offered.
                errors.append(
                    f"{label}: hours_per_week={proposed} raises the offered "
                    f"commitment of {offered} hrs/wk; only internships may raise "
                    f"their hours (up to {MAX_ACCEPT_WEEKLY_HOURS}). Omit "
                    "hours_per_week or set it to the offered hours."
                )


def apply_drop_position_reference(action: dict, state: dict, errors: list[str]) -> None:
    """``drop_position`` must name a held position or held terminal placement.

    A ``startup_founder`` position ends only through ``shut_down_startup``, so
    the venture flag and the founder position never disagree.
    """
    founder_ids = {
        str(row.get("position_id"))
        for row in (state.get("active_positions") or [])
        if isinstance(row, dict) and row.get("position_type") == "startup_founder"
    }
    held = {
        str(row.get("position_id"))
        for key in ("active_positions", "_episode_placement_accepted_positions")
        for row in (state.get(key) or [])
        if isinstance(row, dict) and row.get("position_id")
    }
    for args in structural_args(action, "drop_position"):
        pid = str(args.get("position_id") or "").strip()
        if pid in founder_ids:
            errors.append(
                f"drop_position(position_id={pid!r}): this is the startup_founder "
                "position; use shut_down_startup to end the venture."
            )
        elif pid not in held:
            errors.append(
                f"drop_position(position_id={pid!r}): no held position or placement "
                f"has this id. Held ids: {sorted(held) or 'none'}."
            )


def _committed_activity_hours(activity_name: str, committed_action: dict, value: Any) -> float:
    """Hours in ``value`` that work a committed action (type-aware for
    internships, role-aware for a cofounder role's employee startup_work)."""
    if activity_name == "do_internship" and committed_action.get("type"):
        return position_hours_this_step(
            f"internship:{str(committed_action.get('type')).strip().lower()}", value,
        )
    if activity_name == "startup_work" and norm(committed_action.get("role")) == "employee":
        # A cofounder role is worked as an employee; founder hours do not count.
        return position_hours_this_step("cofounder", value)
    return entry_hours(value)


# Position families whose weekly hours ``activities.apply_activity_position_gates``
# checks (same-step accepts included).
_POSITION_GATED_FAMILIES = frozenset({
    "internship", "research_position", "ta_position", "club_leadership",
    "ra_position", "cofounder", "clinical_placement",
})


def _position_gates_run(action: dict, state: dict) -> bool:
    """Whether ``apply_activity_position_gates`` checks positions this step.

    Mirrors that gate's early returns: no position system, a dropped-out
    student, a leave without return_from_leave, or a take_leave, drop_out, or
    study_abroad this step skips it.
    """
    if "active_positions" not in state:
        return False
    if not isinstance(action.get("time_allocation") or {}, dict):
        return False
    names = {item.get("name") for item in structural_items(action)}
    status = state.get("enrollment_status")
    if status == "dropped_out" or (
        status == "on_leave" and "return_from_leave" not in names
    ):
        return False
    return not names & {"take_leave", "drop_out", "study_abroad"}


def apply_acceptance_step_commitments(
    action: dict,
    step: int,
    state: dict,
    errors: list[str],
) -> None:
    """Require work hours when an accepted offer starts in the current step.

    Offers whose position the activity position gates check this step are
    left to those gates, so a shortfall is reported once.
    """

    gates_run = _position_gates_run(action, state)
    dropped = dropped_position_ids(action)
    required_by_activity: dict[tuple[str, str], int] = {}
    labels_by_activity: dict[tuple[str, str], list[str]] = {}
    committed_by_activity: dict[tuple[str, str], dict] = {}

    for args in structural_args(action, "respond_to_opportunity"):
        if args.get("decision") != "accept":
            continue

        buffer_name = args.get("buffer_name")
        offer_idx = args.get("offer_idx")
        entry = lookup_offer(state, buffer_name, offer_idx)
        if entry is None:
            continue

        # Terminal offers (full-time jobs, school admits, job-shaped return
        # offers) resolve at acceptance via the outcome resolver — there is no
        # in-quarter work obligation to enforce, even when duration_quarters
        # lists the accept step. Skip the work-hours requirement for these.
        # Non-terminal program admits (offer_class=program_admit) are not
        # skipped here.
        if requires_outcome_factor(entry):
            continue

        duration = entry.get("duration_quarters")
        if not isinstance(duration, list) or step not in duration:
            continue

        if (
            gates_run
            and position_family(entry.get("position_type")) in _POSITION_GATED_FAMILIES
            and str(entry.get("position_id") or "") not in dropped
        ):
            continue

        committed_action = entry.get("committed_action")
        if not isinstance(committed_action, dict):
            continue
        activity_name = committed_action.get("name")
        if not activity_name:
            continue

        required_hours = accepted_weekly_hours(args, entry)
        if required_hours is None:
            required_hours = 1

        key = (str(activity_name), norm(committed_action.get("type")))
        required_by_activity[key] = required_by_activity.get(key, 0) + required_hours
        committed_by_activity[key] = committed_action
        label = (
            "respond_to_opportunity("
            f"buffer_name={buffer_name!r}, offer_idx={offer_idx!r})"
        )
        labels_by_activity.setdefault(key, []).append(label)

    if not required_by_activity:
        return

    ta = action.get("time_allocation") or {}
    if not isinstance(ta, dict):
        ta = {}
    for key, required_hours in required_by_activity.items():
        activity_name, activity_type = key
        allocated = _committed_activity_hours(
            activity_name, committed_by_activity[key], ta.get(activity_name),
        )
        if allocated < required_hours:
            labels = ", ".join(labels_by_activity.get(key, []))
            typed = f"(type={activity_type})" if activity_type else ""
            errors.append(
                f"{labels}: accepted offer is active in step {step}; "
                f"time_allocation.{activity_name}{typed} must include at least "
                f"{required_hours} hrs this step (got {allocated:g})."
            )


# The engine's budget check allows this much float error (limit + 1e-6).
_BUDGET_TOLERANCE = 1e-6


def _sum_time_allocation_hours(action: dict, weeks: float) -> float:
    """Compute the same total the engine uses for the weekly_hours budget check.

    Mirrors runtime/action.py's budget summation: time_allocation entries
    (dict, list-of-dicts, or scalar hours) plus structural-action hours
    (``structural_hours``) divided by ``weeks`` (state.yaml ``step_weeks``).
    """
    ta = action.get("time_allocation") or {}
    total = 0.0
    if isinstance(ta, dict):
        for v in ta.values():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        try:
                            total += float(item.get("hours", 0) or 0)
                        except (TypeError, ValueError):
                            pass
            elif isinstance(v, dict):
                try:
                    total += float(v.get("hours", 0) or 0)
                except (TypeError, ValueError):
                    pass
            elif isinstance(v, (int, float)):
                total += float(v)
    for _, args in extract_structural_actions_list(action):
        if isinstance(args, dict):
            try:
                th = float(structural_hours(args) or 0)
            except (TypeError, ValueError):
                continue
            if th > 0:
                total += th / weeks
    return total


def apply_overbudget_commitment_conflict(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    state_cfg: dict | None = None,
) -> None:
    """Surface budget-vs-commitment conflicts with actionable feedback.

    The engine emits a generic "Budget 'weekly_hours': X > 148" when total
    allocations exceed budget. When the agent has active position
    commitments (internship/research/etc.) that consume part of the budget,
    the over-budget condition is often unsatisfiable without dropping a
    position — but the generic message gives no hint of that. Agents have
    been observed oscillating: try 0 hrs (fails commitment check) → try
    full committed hrs (fails budget) → repeat. This surfaces the conflict
    explicitly with the position_id needed to call drop_position.
    """
    if "active_positions" not in state:
        return
    if not budget_reconciles_commitments(state, action):
        return

    budget = weekly_hours_limit()
    allocated_hrs = _sum_time_allocation_hours(action, step_weeks(state_cfg))
    # Programs (fellowship, residency, accelerator, selective_program) have no
    # time_allocation activity, so their committed hours are reserved here in
    # every scheduled quarter.
    reserved = reserved_program_commitments(state, step, action)
    reserved_total = sum(hrs for _, _, hrs in reserved)
    total_hrs = allocated_hrs + reserved_total
    if total_hrs <= budget + _BUDGET_TOLERANCE:
        return  # within budget once program hours are reserved

    commitments: list[tuple[str, str, int]] = []  # (position_type, position_id, hrs)
    total_committed = 0
    for rec in active_position_records_at_step(state, step, action):
        pt = str(rec.get("position_type") or "")
        hrs = int(rec.get("committed_hours_per_week") or 0)
        if hrs > 0:
            commitments.append(
                (pt, str(rec.get("position_id") or "<unknown>"), hrs)
            )
            total_committed += hrs

    if not commitments:
        return  # no committed positions; standard budget overflow is sufficient

    avail = max(0, budget - total_committed)
    overage = total_hrs - budget
    breakdown = "; ".join(
        f"{pt} {hrs} hrs (position_id={pid!r})" for pt, pid, hrs in commitments
    )
    # A position accepted in this action is not held yet; drop_position
    # cannot name it, so suggest not accepting the offer instead.
    accepted_refs = same_step_accepted_offer_refs(state, action)
    drop_suggestions = " OR ".join(
        f"drop_position(position_id={pid!r})"
        for _, pid, _ in commitments
        if pid not in accepted_refs
    )
    releases = [f"resign a commitment via {drop_suggestions}"] if drop_suggestions else []
    releases += [
        f"do not accept offer {accepted_refs[pid]} this step"
        for _, pid, _ in commitments
        if pid in accepted_refs
    ]
    if reserved:
        reserved_breakdown = "; ".join(
            f"{pt} position_id={pid!r} reserves {hrs} hrs/wk" for pt, pid, hrs in reserved
        )
        total_label = (
            f"time_allocation = {allocated_hrs:.1f} hrs/wk plus {reserved_total} hrs/wk "
            f"reserved by accepted programs ({reserved_breakdown}) = {total_hrs:.1f} hrs/wk"
        )
        reserved_note = (
            "Programs have no time_allocation entry; their committed hours are "
            "reserved in the weekly budget in every quarter they are scheduled. "
        )
    else:
        total_label = f"total time_allocation = {total_hrs:.1f} hrs/wk"
        reserved_note = ""
    errors.append(
        f"Budget conflict: {total_label} "
        f"exceeds the {budget:g} hr/wk weekly budget by "
        f"{overage:.1f} hrs. Active position commitments consume "
        f"{total_committed} hrs/wk total ({breakdown}), leaving only "
        f"{avail:g} hrs/wk for non-committed activities (sleep, coursework, "
        f"research outside positions, exercise, etc.). {reserved_note}"
        f"To resolve: either reduce time_allocation entries by "
        f"{overage:.1f} hrs, OR {' OR '.join(releases)}. "
        f"Allocating 0 hrs to a committed activity is NOT a valid escape — "
        f"the position validator requires the committed hours until the "
        f"position is dropped."
    )
