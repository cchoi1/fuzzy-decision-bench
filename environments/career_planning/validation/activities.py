"""Activity-to-position and startup lifecycle validation rules."""

from __future__ import annotations

from ..updates.common import entry_hours, norm, structural_args, time_allocation_entries
from ..updates.schema_config import step_weeks, weekly_hours_limit
from ..updates.ventures import startup_launched
from ..updates.positions import (
    active_position_records_at_step,
    position_family,
    position_hours_this_step,
    position_record_at_step,
    same_step_accepted_offer_refs,
)

# do_internship.type must name an internship subtype that apply_for_position
# can produce (action.yaml subtype_position_map.internship.allowed_subtypes).
INTERNSHIP_SUBTYPES = frozenset({
    "tech", "finance", "consulting", "creative", "legal",
    "medicine", "biotech", "hardware", "defense",
})


def apply_activity_position_gates(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Enforce active_positions for activities that require a prior accepted offer.

    Positions are matched by family (``clinical_placement`` matches
    ``clinical_placement:medicine``) and, for internships, by subtype: every
    internship position active this step needs ``do_internship`` hours of its
    own subtype. Positions dropped by ``drop_position`` in this same action
    need no hours.

    If state["active_positions"] is absent (bare dict states in tests/fuzzers that
    lack it), all position checks are skipped.
    """
    _apply_founder_work_gate(action, step, state, active_structural, errors)
    if "active_positions" not in state:
        return  # position system not initialized; skip

    # Exempt: student exiting, on leave, or dropped out. A return_from_leave
    # step is an active quarter, so its positions are checked.
    es = state.get("enrollment_status")
    if es == "dropped_out" or (
        es == "on_leave" and "return_from_leave" not in active_structural
    ):
        return
    if any(k in active_structural for k in ("take_leave", "drop_out", "study_abroad")):
        return

    ta = action.get("time_allocation") or {}
    if not isinstance(ta, dict):
        return

    records = active_position_records_at_step(state, step, action)
    active = {str(rec.get("position_type") or "") for rec in records}
    families = {position_family(pt) for pt in active}

    # Sum committed hours from every position active this step. Used by
    # error messages to surface the budget conflict directly: an agent
    # over-allocated because they couldn't reconcile committed hours with
    # the 148 hr/wk budget needs to know their available non-committed
    # budget and the position_id to drop, not just "requires X hrs/wk".
    _total_committed = sum(
        int(r.get("committed_hours_per_week") or 0) for r in records
    )
    _budget = weekly_hours_limit()
    _budget_label = f"{_budget:g}"

    _accepted_refs = same_step_accepted_offer_refs(state, action)

    def _commitment_ctx(pos_type: str) -> str:
        rec = position_record_at_step(state, step, pos_type, action) or {}
        pid = rec.get("position_id") or "<unknown>"
        avail = max(0, _budget - _total_committed)
        # A position accepted in this action is not held yet; drop_position
        # cannot name it, so suggest not accepting the offer instead.
        ref = _accepted_refs.get(str(pid))
        release = (
            f"or do not accept offer {ref} this step."
            if ref else
            f"or use drop_position(position_id={pid!r}) to resign this position."
        )
        return (
            f"position_id={pid!r}; "
            f"total committed across all active positions: {_total_committed} hrs/wk; "
            f"weekly budget: {_budget_label} hrs; "
            f"available for non-committed activities: {avail:g} hrs. "
            f"To free up budget, either reduce other time_allocation entries "
            + release
        )

    def _committed_hours(pos_type: str) -> int:
        wanted = pos_type.lower()
        by_family = ":" not in wanted
        return sum(
            int(rec.get("committed_hours_per_week") or 0)
            for rec in records
            if str(rec.get("position_type") or "").lower() == wanted
            or (by_family and position_family(rec.get("position_type")) == wanted)
        )

    def _check_commitment(pos_type: str, activity_label: str, allocated_hrs: float) -> None:
        committed = _committed_hours(pos_type)
        if committed and allocated_hrs < committed:
            errors.append(
                f"{activity_label}: committed to {committed} hrs/wk; "
                f"must allocate at least {committed} hrs (got {allocated_hrs:g}). "
                + _commitment_ctx(pos_type)
            )

    def _require_activity(pos_type: str, activity_label: str, allocated_hrs: float) -> None:
        """Enforce that an active position's committed hours are being worked."""
        committed = _committed_hours(pos_type)
        if committed and allocated_hrs < committed:
            errors.append(
                f"{activity_label}: active position (type={pos_type}) requires "
                f"{committed} hrs/wk; got {allocated_hrs:g}. "
                + _commitment_ctx(pos_type)
            )
        elif not committed and allocated_hrs <= 0:
            errors.append(
                f"{activity_label}: active position (type={pos_type}) requires "
                "a positive weekly hour allocation until it expires or is dropped. "
                + _commitment_ctx(pos_type)
            )

    # ── do_internship ──────────────────────────────────────────────
    internship_entries = time_allocation_entries(ta.get("do_internship"))
    worked_types: set[str] = set()
    for entry in internship_entries:
        if entry_hours(entry) <= 0:
            continue
        itype = norm(entry.get("type"))
        if itype not in INTERNSHIP_SUBTYPES:
            errors.append(
                f"do_internship(type={itype or None}): type must be one of "
                f"{sorted(INTERNSHIP_SUBTYPES)}, matching an accepted internship's subtype."
            )
            continue
        worked_types.add(itype)
    for itype in sorted(worked_types):
        needed = f"internship:{itype}"
        hours = position_hours_this_step(needed, internship_entries)
        if needed not in active:
            errors.append(
                f"do_internship(type={itype}): no active position for step {step}. "
                "Apply via apply_for_position(position_type=internship) "
                "and accept an offer before working the internship."
            )
        else:
            _check_commitment(needed, f"do_internship(type={itype})", hours)
    # Every internship active this step must be worked under its own subtype.
    for pt in sorted(active):
        if position_family(pt) != "internship":
            continue
        subtype = pt.split(":", 1)[1] if ":" in pt else ""
        if subtype not in worked_types:
            _require_activity(pt, f"do_internship(type={subtype})", 0)

    # ── research / TA / club leadership / residential advisor ─────
    for activity, family in (
        ("research", "research_position"),
        ("ta_section_leading", "ta_position"),
        ("club_leadership", "club_leadership"),
        ("resident_advisor_work", "ra_position"),
    ):
        hours = entry_hours(ta.get(activity))
        if hours:
            if family not in families:
                errors.append(
                    f"{activity}: no active position for step {step}. "
                    f"Apply via apply_for_position(position_type={family}) "
                    "and accept an offer first."
                )
            else:
                _check_commitment(family, activity, hours)
        elif family in families:
            _require_activity(family, activity, 0)

    # ── startup_work (a held cofounder role) ───────────────────────
    # startup_work also serves the student's own venture, so hours without a
    # cofounder position are not an error here. Only role=employee hours work
    # a cofounder role; founder hours on the student's own venture do not.
    if "cofounder" in families:
        sw = ta.get("startup_work")
        hours = position_hours_this_step("cofounder", sw)
        founder_hours = sum(
            entry_hours(entry) for entry in time_allocation_entries(sw)
            if norm(entry.get("role")) == "founder"
        )
        if founder_hours and _committed_hours("cofounder") > hours:
            errors.append(
                f"startup_work(role=founder, hours={founder_hours:g}): founder hours on your "
                "own venture do not work an accepted cofounder role, which is worked "
                "as startup_work(role=employee). startup_work takes one role per quarter, "
                "so a quarter cannot cover both the cofounder role and founder work on "
                "your own venture; work the cofounder role as role=employee, or "
                "drop_position the cofounder role. " + _commitment_ctx("cofounder")
            )
        elif hours:
            _check_commitment("cofounder", "startup_work(role=employee)", hours)
        else:
            _require_activity("cofounder", "startup_work(role=employee)", 0)

    def _has_clinical_certification() -> bool:
        certs = {"emt_certification", "cna_certification"}
        # Score rows are written only for non-rejected sittings, so any row is a pass.
        for entry in state.get("standardized_test_scores") or []:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("test_type") or "").lower() in certs:
                return True
        return False

    def _claims_trained_clinical_role(items: list[dict]) -> bool:
        return any(
            str(item.get("responsibility_level") or "").lower() == "trained_role"
            for item in items
        )

    # ── volunteering (clinical types only) ────────────────────────
    vol = ta.get("volunteering")
    vol_hrs = entry_hours(vol)
    clinical_active = "clinical_placement" in families
    if vol_hrs:
        vol_items = time_allocation_entries(vol)
        vtypes: list[str] = []
        for item in vol_items:
            raw_types = item.get("types") or []
            if isinstance(raw_types, str):
                vtypes.append(raw_types)
            elif isinstance(raw_types, list):
                vtypes.extend(str(v) for v in raw_types)
        vtypes = [v.lower() for v in vtypes]
        if clinical_active:
            if "clinical" not in vtypes:
                errors.append(
                    f"volunteering: active clinical_placement for step {step} "
                    "must be allocated as volunteering(types=[clinical, ...]). "
                    + _commitment_ctx("clinical_placement")
                )
            else:
                _check_commitment(
                    "clinical_placement",
                    "volunteering(types=[clinical])",
                    position_hours_this_step("clinical_placement", vol),
                )
        elif "clinical" in vtypes and _claims_trained_clinical_role(vol_items) and not _has_clinical_certification():
            errors.append(
                "volunteering(types=[clinical]): direct clinical volunteering without an accepted "
                "clinical_placement or EMT/CNA certification is ordinary service/shadowing and "
                "cannot claim responsibility_level=trained_role. Use regular_volunteer/client_facing, "
                "or first obtain/accept the relevant credentialed clinical role."
            )
        # Clinical volunteering without an accepted clinical_placement is allowed:
        # it represents ordinary low-bar volunteering/shadowing/service rather than
        # a selected committed role. Dynamics should reward it by contact level,
        # responsibility, and continuity, not unsupported trained-role labels.
    elif clinical_active:
        _require_activity("clinical_placement", "volunteering(types=[clinical])", 0)


def _apply_founder_work_gate(
    action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Founder ``startup_work`` needs a live venture, on leave or not."""
    ta = action.get("time_allocation") or {}
    sw = ta.get("startup_work") if isinstance(ta, dict) else None
    if not (isinstance(sw, dict) and sw.get("role") == "founder" and entry_hours(sw)):
        return
    if "launch_startup" in (active_structural or {}) or startup_launched(state, step):
        return
    errors.append(
        f"startup_work(role=founder): no live venture at step {step}. "
        "Use launch_startup first."
    )


def apply_launch_startup_one_time_gate(
    coerced_action: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    episode_length: int | None = None,
) -> None:
    """One launch per venture, never on the final step; shut-down needs a live venture.

    Also rejects final-step non-job ``apply_for_position`` and every
    ``apply_to_program``: no later step remains to answer the offer (job
    applications already close a step earlier).
    """
    if episode_length is not None and step >= int(episode_length):
        for name in ("apply_for_position", "apply_to_program"):
            for args in structural_args(coerced_action, name):
                if name == "apply_for_position" and norm(args.get("position_type")) == "job":
                    continue
                errors.append(
                    f"{name}: unavailable at the final step; no later step remains "
                    "to accept an offer."
                )
    launches = structural_args(coerced_action, "launch_startup")
    shutdowns = structural_args(coerced_action, "shut_down_startup")
    live = startup_launched(state, step)
    if len(shutdowns) > 1:
        errors.append("shut_down_startup: at most one shut-down action may occur in a step")
    if shutdowns and not live:
        errors.append(
            "shut_down_startup: no live venture to shut down; it is available only "
            "after launch_startup and before the venture is shut down."
        )
    if not launches:
        return
    if len(launches) > 1:
        errors.append("launch_startup: at most one launch action may occur in a step")
    if shutdowns:
        errors.append(
            "launch_startup and shut_down_startup cannot both occur in a step; "
            "a new venture may be launched in a later step."
        )
    if episode_length is not None and step >= int(episode_length):
        errors.append(
            "launch_startup: unavailable at the final step; no quarter remains to "
            "work the venture."
        )
    if live:
        errors.append(
            "launch_startup: a launched venture is still live. "
            "Use startup_work, apply_to_program(type=accelerator), publish, "
            "fundraising/networking, or shut_down_startup; repeated launch_startup "
            "does not create a new product launch or improve startup_outcome."
        )


# Time-allocation activities open while on leave (action.yaml take_leave
# constraints); a founder-extended leave also opens the founder extras.
LEAVE_ACTIVITIES = frozenset({"sleep", "social_time", "exercise", "rest", "therapy"})
LEAVE_FOUNDER_EXTRAS = frozenset({"startup_work", "independent_work", "networking"})


# A leave quarter frees the coursework floor (36 hrs/wk,
# ``academic.MIN_COURSEWORK_HRS_WEEK_ACADEMIC``) but not more: its total hours
# stay at most the weekly budget minus that floor.
LEAVE_RESERVED_COURSEWORK_HOURS = 36


def leave_weekly_hours_cap() -> float:
    """Weekly-hours cap in a leave quarter: the 148-hour budget minus the coursework floor."""
    return weekly_hours_limit() - LEAVE_RESERVED_COURSEWORK_HOURS


def leave_allowed_activities(state: dict) -> frozenset[str]:
    if bool(state.get("_leave_founder_extended")):
        return LEAVE_ACTIVITIES | LEAVE_FOUNDER_EXTRAS
    return LEAVE_ACTIVITIES


def apply_leave_state_rules(
    action: dict,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    *,
    max_uses: int = 1,
) -> None:
    """Enforce leave lifecycle and the reduced on-leave activity surface.

    ``max_uses`` is ``take_leave.availability.max_uses`` from action.yaml,
    passed in through the plugin's validation context.
    """
    structural = active_structural or {}
    status = state.get("enrollment_status")
    return_actions = structural_args(action, "return_from_leave")
    transitions = [name for name in ("take_leave", "return_from_leave", "drop_out")
                   for _ in structural_args(action, name)]
    if len(transitions) > 1:
        errors.append(
            "Choose one enrollment transition per step: take_leave, "
            "return_from_leave, or drop_out; duplicate transitions are also invalid."
        )
    if "take_leave" in structural:
        if status == "on_leave":
            errors.append("take_leave: student is already on leave")
        if int(state.get("_leave_uses_count") or 0) >= max_uses:
            label = "one leave episode is" if max_uses == 1 else f"{max_uses} leave episodes are"
            errors.append(f"take_leave: at most {label} allowed")

    # A take_leave step and every on-leave quarter without return_from_leave
    # are leave quarters.
    if "take_leave" in structural or (status == "on_leave" and not return_actions):
        _apply_leave_hours_cap(action, errors)
    if status != "on_leave" or return_actions:
        # Returning from leave this step restores the full activity surface.
        return
    allowed = leave_allowed_activities(state)
    time_allocation = action.get("time_allocation") or {}
    if not isinstance(time_allocation, dict):
        return
    for name, value in time_allocation.items():
        # Zero-hour entries ({'hours': 0}) allocate nothing.
        if name in allowed or entry_hours(value) <= 0:
            continue
        errors.append(
            f"'{name}' unavailable while on leave; allowed activities are "
            f"{sorted(allowed)}"
        )


def _apply_leave_hours_cap(action: dict, errors: list[str]) -> None:
    """Reject a leave quarter whose total weekly hours exceed :func:`leave_weekly_hours_cap`.

    Counts the same total as the weekly budget: every time_allocation entry
    (sleep included) plus structural ``hours_spent`` divided by the quarter's
    weeks.
    """
    from .offers import _sum_time_allocation_hours

    cap = leave_weekly_hours_cap()
    weeks = step_weeks()
    total = _sum_time_allocation_hours(action, weeks)
    if total > cap + 1e-6:
        errors.append(
            f"leave quarter: total hours are {total:g} hrs/wk (time_allocation, sleep "
            f"included, plus structural hours_spent / {weeks:g}); a leave quarter allows at most "
            f"{cap:g} hrs/wk (the {weekly_hours_limit():g}-hour budget minus the "
            f"{LEAVE_RESERVED_COURSEWORK_HOURS}-hour coursework floor). Reduce allocations."
        )
