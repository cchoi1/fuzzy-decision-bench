"""Position types and held-position queries.

Parses position families/subtypes, derives their schedules and committed work
actions, and answers which positions are held or accepted at a step.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from .state_ops import collection_factor_names

from .common import (
    OFFER_BUFFERS,
    dropped_position_ids,
    entry_hours,
    int_or_none,
    norm,
    responded_offer,
    structural_args,
)
from .quarters import SUMMER_STEPS
from .schema_config import offer_semantics

# A full-time internship commits at least this many hours per week (summer or
# academic year); every internship offer commits at least the minimum.
FULL_TIME_INTERNSHIP_HOURS = 40
MIN_INTERNSHIP_WEEKLY_HOURS = 10
# A part-time internship that works an academic quarter runs for an academic
# year (three quarters) and completes only after three quarters served.
PART_TIME_INTERNSHIP_MIN_QUARTERS = 3

# Families whose canonical form requires a ":<subtype>" suffix.
SUBTYPED_FAMILIES = frozenset({"internship", "clinical_placement"})

# Plain families that may appear on offer / position rows; offer rows with any
# other family are rejected at ingestion.
KNOWN_PLAIN_FAMILIES = frozenset({
    "publication",
    "creative_publication",
    "job",
    "research_position",
    "ta_position",
    "club_leadership",
    "ra_position",
    "grad_school",
    "med_school",
    "law_school",
    "fellowship",
    "residency",
    "accelerator",
    "selective_program",
    "startup_founder",
    "cofounder",
})

# Domain / alias → canonical subtype. Dynamics may emit
# ``domain="law"`` or ``domain="medical"`` (matching the broader domain
# enum), but the canonical internship subtype is ``legal`` / ``medicine``.
# Doubles as the allowlist when deriving a missing subtype from ``domain``:
# domains absent here (``general``, ``research``, ...) never produce a
# subtype, so canonicalization fails loudly instead of minting a bogus one.
SUBTYPE_ALIASES: Dict[str, str] = {
    "tech": "tech",
    "finance": "finance",
    "consulting": "consulting",
    "creative": "creative",
    "legal": "legal",
    "law": "legal",
    "medicine": "medicine",
    "medical": "medicine",
    "biotech": "biotech",
    "hardware": "hardware",
    "defense": "defense",
}

def split_position_type(position_type: Any) -> tuple[str, str]:
    """Split into ``(family, subtype)``; subtype is ``""`` when absent."""
    pt = norm(position_type)
    family, _, subtype = pt.partition(":")
    return family.strip(), subtype.strip()

def canonicalize_position_type(
    position_type: Any,
    *,
    domain: Any = None,
    source_position_type: Any = None,
) -> str | None:
    """Return the canonical form of ``position_type``, or ``None``.

    Plain families drop any subtype (``job:tech`` -> ``job``).
    Subtyped families get their subtype alias-mapped; a missing subtype is
    derived from ``source_position_type`` (a same-family position the engine
    already knows, e.g. the completed internship behind a return offer) and
    then from ``domain``. Returns ``None`` only when a subtyped family's
    subtype cannot be derived — the caller decides whether that is a hard
    validation error.
    """
    family, subtype = split_position_type(position_type)
    if not family:
        return None
    if family not in SUBTYPED_FAMILIES:
        return family
    if not subtype:
        src_family, src_subtype = split_position_type(source_position_type)
        if src_family == family and src_subtype:
            subtype = src_subtype
        else:
            subtype = SUBTYPE_ALIASES.get(norm(domain), "")
    subtype = SUBTYPE_ALIASES.get(subtype, subtype)
    if not subtype:
        return None
    return f"{family}:{subtype}"

def is_canonical_position_type(position_type: Any) -> bool:
    family, subtype = split_position_type(position_type)
    if family in SUBTYPED_FAMILIES:
        return bool(subtype)
    return family in KNOWN_PLAIN_FAMILIES and not subtype

def position_type_invariant_warnings(state: Mapping[str, Any]) -> List[str]:
    """Flag rows whose ``position_type`` does not parse to canonical form.

    Catches the whole bug class (orphan rows that consumers' family/subtype
    predicates silently skip) for any family, at the step where the row
    appears, instead of steps later at the consumption site.
    """
    warnings: List[str] = []
    for bucket in ("active_positions", *OFFER_BUFFERS):
        rows = state.get(bucket)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            pt = row.get("position_type")
            if pt is None:
                continue
            if not is_canonical_position_type(pt):
                warnings.append(
                    "position_type invariant: "
                    f"{bucket} row position_id={row.get('position_id')!r} "
                    f"has non-canonical position_type={pt!r}"
                )
    return warnings

# An accepted inbound cofounder offer is a joined startup role: worked through
# ``startup_work`` as an employee (founder work needs the student's own live
# venture).
COFOUNDER_COMMITTED_ACTION = {"name": "startup_work", "role": "employee"}
_ENGINE_POSITION_ACTIVITY = {"cofounder": COFOUNDER_COMMITTED_ACTION["name"]}


def time_allocation_key(ptype: str, pos_type_to_ta_key: Dict[str, str]) -> str | None:
    """Look up the time_allocation key for a position type, handling parametric prefixes."""
    engine_key = _ENGINE_POSITION_ACTIVITY.get(norm(ptype))
    if engine_key is not None:
        return engine_key
    ta_key = pos_type_to_ta_key.get(ptype)
    if ta_key is not None:
        return ta_key
    if isinstance(ptype, str):
        base = ptype.split(":")[0]
        return pos_type_to_ta_key.get(base)
    return None


def compute_position_valid_steps(offer: Dict[str, Any], accepted_step: int) -> List[int]:
    """Return active step numbers from LLM-owned duration_quarters."""
    steps = offer.get("duration_quarters")
    if not isinstance(steps, list):
        return []
    return [int(s) for s in steps if isinstance(s, (int, float)) and int(s) >= accepted_step]


def position_hours_this_step(position_type: Any, allocation: Any) -> float:
    """Weekly hours in ``allocation`` that work a position of this type."""
    family, subtype = norm(position_type).partition(":")[::2]
    entries = (
        allocation if isinstance(allocation, list)
        else [allocation] if isinstance(allocation, dict)
        else []
    )
    if family == "internship":
        return sum(
            entry_hours(entry) for entry in entries
            if norm(entry.get("type")) == subtype
        )
    if family == "clinical_placement":
        total = 0.0
        for entry in entries:
            types = entry.get("types") or []
            if isinstance(types, str):
                types = [types]
            if "clinical" in {str(t).strip().lower() for t in types}:
                total += entry_hours(entry)
        return total
    if family == "cofounder":
        # A joined cofounder role is worked as an employee; founder hours on
        # the student's own venture do not work it.
        return sum(
            entry_hours(entry) for entry in entries
            if norm(entry.get("role")) == COFOUNDER_COMMITTED_ACTION["role"]
        )
    return entry_hours(allocation)


def engine_committed_action(
    position_type: Any,
    pos_type_to_ta_key: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Committed weekly action for a position, derived from engine-known fields.

    ``internship:<subtype>`` -> ``do_internship`` of that subtype;
    ``clinical_placement`` -> clinical ``volunteering``; ``cofounder`` ->
    ``startup_work`` as an employee; any other position ->
    its action's ``time_allocation_key``. Full-time jobs, school placements,
    and program admits without a weekly activity get ``{}``.
    """
    ptype = norm(position_type)
    family, _, subtype = ptype.partition(":")
    if family == "internship" and subtype:
        return {"name": "do_internship", "type": subtype}
    if family == "job":
        # A full-time job starts after graduation: no in-episode weekly work.
        return {}
    if family == "clinical_placement":
        return {"name": "volunteering", "types": ["clinical"]}
    if family == "cofounder":
        return dict(COFOUNDER_COMMITTED_ACTION)
    ta_key = time_allocation_key(ptype, pos_type_to_ta_key or {}) if family not in {
        "grad_school", "med_school", "law_school",
    } else None
    return {"name": ta_key} if ta_key else {}


def build_position_activity_map(structural_actions: list) -> Dict[str, str]:
    """Build a position_type -> time_allocation_key map from action.yaml."""
    pos_type_to_ta_key: Dict[str, str] = {}
    for action_def in structural_actions:
        subtype_map = action_def.get("subtype_position_map")
        if isinstance(subtype_map, dict):
            for subtype_key, mapping in subtype_map.items():
                if not isinstance(mapping, dict):
                    continue
                ta_key = mapping.get("time_allocation_key")
                if not ta_key:
                    continue
                position_type = mapping.get("position_type")
                template = mapping.get("position_type_template")
                if template:
                    base = template.split("{")[0].rstrip(":_-")
                    pos_type_to_ta_key[base] = ta_key
                elif position_type:
                    pos_type_to_ta_key[position_type] = ta_key
                else:
                    pos_type_to_ta_key[subtype_key] = ta_key
            continue
        position_type = action_def.get("position_type")
        template = action_def.get("position_type_template")
        ta_key = action_def.get("time_allocation_key")
        if not ta_key:
            continue
        if template:
            pos_type_to_ta_key[template.split("{")[0].rstrip(":_-")] = ta_key
        elif position_type:
            pos_type_to_ta_key[position_type] = ta_key
    return pos_type_to_ta_key


def accepted_weekly_hours(args: dict, entry: dict) -> int | None:
    """Weekly hours an accept commits to: the offer's stated commitment.

    The first explicitly stated offer field wins (0 is a real value, not
    missing). An accept's ``hours_per_week`` may raise the commitment but
    never lower it (lowering is rejected at validation).
    """
    offered = None
    for key in ("committed_hours_per_week", "time_commitment_hours_per_week", "hours_per_week"):
        offered = int_or_none(entry.get(key))
        if offered is not None:
            break
    proposed = int_or_none((args or {}).get("hours_per_week"))
    if offered is None:
        return proposed
    if proposed is not None and proposed > offered:
        return proposed
    return offered


def position_family(position_type: Any) -> str:
    """``internship:tech`` -> ``internship``; plain families pass through."""
    return split_position_type(position_type)[0]


# Non-terminal admits with no weekly time_allocation activity. Their
# committed hours are reserved in the weekly budget in every scheduled quarter.
PROGRAM_FAMILIES = frozenset({"fellowship", "residency", "accelerator", "selective_program"})
# An accept's ``hours_per_week`` never exceeds this.
MAX_ACCEPT_WEEKLY_HOURS = 60
# Statuses and structural actions under which the weekly budget does not
# reconcile commitments (leave, dropping out, study abroad).
_BUDGET_EXEMPT_STATUSES = frozenset({"on_leave", "dropped_out"})
BUDGET_EXEMPT_ACTIONS = ("take_leave", "drop_out", "study_abroad")


def reserves_weekly_hours(record: Mapping[str, Any]) -> bool:
    """A held or accepted program whose committed hours the budget reserves."""
    if position_family(record.get("position_type")) not in PROGRAM_FAMILIES:
        return False
    if record.get("outcome_factor"):
        return False
    committed = record.get("committed_action")
    return not (isinstance(committed, Mapping) and committed.get("name"))


def budget_reconciles_commitments(state: Mapping[str, Any], action: Mapping[str, Any] | None) -> bool:
    """Whether this quarter's weekly budget reconciles position commitments.

    State still reads ``on_leave`` on a return_from_leave step (also during
    post-dynamics), so the action decides whether the leave is over.
    """
    status = state.get("enrollment_status")
    if status in _BUDGET_EXEMPT_STATUSES and not (
        status == "on_leave" and structural_args(action or {}, "return_from_leave")
    ):
        return False
    return not any(structural_args(action or {}, name) for name in BUDGET_EXEMPT_ACTIONS)


def reserved_program_commitments(
    state: dict, step: int, action: dict | None = None,
) -> list[tuple[str, str, int]]:
    """``(position_type, position_id, hours)`` for programs reserving hours at ``step``."""
    out: list[tuple[str, str, int]] = []
    for rec in active_position_records_at_step(state, step, action):
        hours = int_or_none(rec.get("committed_hours_per_week")) or 0
        if hours > 0 and reserves_weekly_hours(rec):
            out.append((
                str(rec.get("position_type") or ""),
                str(rec.get("position_id") or "<unknown>"),
                hours,
            ))
    return out


def active_position_records_at_step(
    state: dict, step: int, action: dict | None = None
) -> list[dict]:
    """Held and same-step-accepted positions active at ``step``.

    Positions resigned by ``drop_position`` in this same action are excluded,
    so a drop lifts that position's weekly-hours requirement immediately.
    """
    dropped = dropped_position_ids(action)
    records = [
        g for g in (state.get("active_positions") or [])
        if isinstance(g, dict)
        and g.get("position_type")
        and step in (g.get("valid_steps") or [])
        and str(g.get("position_id") or "") not in dropped
    ]
    if action is not None:
        records.extend(
            rec for rec in _accepted_offer_position_records_at_step(state, action, step)
            if rec.get("position_type")
            and str(rec.get("position_id") or "") not in dropped
        )
    return records


def position_record_at_step(
    state: dict, step: int, position_type: str, action: dict | None = None
) -> dict | None:
    """Return the record active at ``step`` for an exact type or a bare family.

    ``clinical_placement`` matches ``clinical_placement:medicine``; an exact
    compound type such as ``internship:tech`` matches only that subtype.
    """
    wanted = norm(position_type)
    by_family = ":" not in wanted
    for rec in active_position_records_at_step(state, step, action):
        held = norm(rec.get("position_type"))
        if held == wanted or (by_family and position_family(held) == wanted):
            return rec
    return None


def _accepted_offer_position_records_at_step(
    state: dict, action: dict, step: int
) -> list[dict]:
    """Project offers accepted in this action as active for validation."""
    records: list[dict] = []
    for args in structural_args(action, "respond_to_opportunity"):
        if args.get("decision") != "accept":
            continue
        entry = responded_offer(state, args)
        if entry is None:
            continue
        duration = entry.get("duration_quarters")
        position_type = entry.get("position_type")
        if not position_type or not isinstance(duration, list) or step not in duration:
            continue

        committed = accepted_weekly_hours(args, entry)

        records.append({
            "position_type": position_type,
            "valid_steps": duration,
            "committed_hours_per_week": committed,
            "position_id": entry.get("position_id"),
        })
    return records


def same_step_accepted_offer_refs(state: dict, action: dict | None) -> dict[str, str]:
    """``position_id -> "buffer_name[offer_idx]"`` for offers accepted in this action.

    Such a position is not held yet, so ``drop_position`` cannot name it;
    error messages suggest not accepting the offer instead.
    """
    refs: dict[str, str] = {}
    for args in structural_args(action or {}, "respond_to_opportunity"):
        if args.get("decision") != "accept":
            continue
        entry = responded_offer(state, args)
        if entry is not None and entry.get("position_id"):
            refs[str(entry["position_id"])] = (
                f"{args.get('buffer_name')}[{args.get('offer_idx')}]"
            )
    return refs


def active_positions_name(state_cfg: Dict[str, Any] | None) -> str:
    """The declared active-position collection (the first, sorted, if several)."""
    names = collection_factor_names(
        state_cfg or {},
        collection_roles={"active_position"},
    )
    if names:
        return sorted(names)[0]
    return "active_positions"


def committed_weekly_hours(
    offer: Mapping[str, Any],
    row: Mapping[str, Any] | None = None,
) -> int | None:
    """Read an explicit weekly commitment. Missing or null hours are not 40.

    Unlike ``accepted_weekly_hours`` (an accept's commitment), this reads only
    ``committed_hours_per_week`` and coerces with ``int()``.
    """
    raw = offer.get("committed_hours_per_week")
    if raw is None and isinstance(row, Mapping):
        raw = row.get("committed_hours_per_week")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def summer_only_schedule(steps: Any) -> bool:
    """A non-empty schedule whose every quarter is a summer step.

    The one definition of a summer role: a part-time internship on such a
    schedule is a summer part-time internship, on the offer side (schedule
    normalization) and the position side (completion logging) alike.
    """
    quarters = [q for q in steps or [] if isinstance(q, int) and not isinstance(q, bool)]
    return bool(quarters) and all(q in SUMMER_STEPS for q in quarters)


def is_part_time_internship_position(position: Mapping[str, Any]) -> bool:
    """An accepted internship under 40 hrs/wk that works an academic quarter.

    A position does not keep its request's ``internship_schedule``; a part-time
    internship whose schedule is all summer steps is a summer part-time one.
    """
    if not str(position.get("position_type") or "").lower().startswith("internship"):
        return False
    hours = committed_weekly_hours(position)
    if hours is None or hours >= FULL_TIME_INTERNSHIP_HOURS:
        return False
    steps = position.get("valid_steps") or []
    return any(isinstance(q, int) for q in steps) and not summer_only_schedule(steps)


def quarters_served(position: Mapping[str, Any], step: int) -> int:
    """Active quarters of ``position`` up to and including ``step``."""
    return sum(
        1 for q in position.get("valid_steps") or []
        if isinstance(q, int) and q <= step
    )


def internship_completes(position: Mapping[str, Any], step: int) -> bool:
    """Whether an internship expiring at ``step`` counts as completed.

    A part-time academic-quarter internship completes only after
    ``PART_TIME_INTERNSHIP_MIN_QUARTERS`` quarters served; one cut short by
    the episode end or a late accept is experience, not a completed
    internship. Full-time and summer part-time internships always complete.
    Shared by completion logging and return-offer requests.
    """
    return not (
        is_part_time_internship_position(position)
        and quarters_served(position, step) < PART_TIME_INTERNSHIP_MIN_QUARTERS
    )


def completed_internship_positions(
    state: Dict[str, Any],
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Internship positions whose last active quarter is ``step`` and that
    complete under :func:`internship_completes` (the rule that logs
    ``internship_completed``).

    Unlike :func:`active_positions_name`, this reads every declared
    active-position collection.
    """
    out: List[Dict[str, Any]] = []
    names = collection_factor_names(
        state_cfg or {},
        collection_roles={"active_position"},
    ) or {"active_positions"}
    positions: List[Any] = []
    for name in names:
        rows = state.get(name)
        if isinstance(rows, list):
            positions.extend(rows)
    for position in positions:
        if not isinstance(position, dict):
            continue
        position_type = str(position.get("position_type") or "")
        if not position_type.startswith("internship:"):
            continue
        valid_steps = position.get("valid_steps") or []
        if not isinstance(valid_steps, list) or not valid_steps:
            continue
        try:
            max_step = max(
                int(value) for value in valid_steps if isinstance(value, (int, float))
            )
        except (TypeError, ValueError):
            continue
        if max_step == step and internship_completes(position, step):
            out.append(position)
    return out


def placement_dedup_key(
    offer: Dict[str, Any],
    state_cfg: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Stable key for same-step accept dedup and active-position replacement.

    Resolver-routed rows use ``(outcome_factor, canonical_lane)`` so e.g. MD and
    PhD admits in one step are never merged. Non-terminal rows use
    ``("", position_type)``.
    """
    canonical_types = offer_semantics(state_cfg)["outcome_factor_position_types"]
    of_raw = offer.get("outcome_factor")
    of = str(of_raw) if of_raw is not None else ""
    if of in canonical_types:
        return (of, canonical_types[of])
    pt = offer.get("position_type")
    return ("", str(pt) if pt is not None else "")
