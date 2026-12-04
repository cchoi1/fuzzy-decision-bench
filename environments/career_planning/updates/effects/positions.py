"""Deterministic updates for the ``active_positions`` factor: accept, drop, and expire."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from ..state_ops import (
    apply_declared_action_state_ops,
    attach_selected_row_snapshots,
    expire_declared_collections,
    iter_selected_collection_rows,
)

from ..common import dropped_position_ids
from ..evidence.log import log_expired_position_accomplishments
from ..positions import (
    accepted_weekly_hours,
    active_positions_name,
    budget_reconciles_commitments,
    canonicalize_position_type,
    compute_position_valid_steps,
    engine_committed_action,
    placement_dedup_key,
    position_hours_this_step,
    reserves_weekly_hours,
    time_allocation_key,
)
from ..schema_config import offer_semantics, tier_order_index

logger = logging.getLogger(__name__)

_EPISODE_PLACEMENT_ACCEPTED_POSITIONS = "_episode_placement_accepted_positions"


def _append_placement_renege_hint(
    env: Any,
    *,
    bucket: str,
    step: int,
    replaced_rows: List[Dict[str, Any]],
) -> None:
    """Signal placement switches for trust modeling and outcome replacement.

    The dynamics prompt reads these hints to apply trust / reputation costs.
    ``evidence.terminal.resolve_outcome_scores`` reads
    ``replaced_outcome_factors`` so the new placement's score replaces the
    abandoned one instead of keeping the max.
    """
    hints = env.state.setdefault("_placement_renege_hints", [])
    if not isinstance(hints, list):
        hints = []
        env.state["_placement_renege_hints"] = hints
    ids = [
        str(r.get("position_id", "")).strip()
        for r in replaced_rows
        if isinstance(r, dict) and r.get("position_id")
    ]
    factors = sorted({
        str(r.get("outcome_factor"))
        for r in replaced_rows
        if isinstance(r, dict) and r.get("outcome_factor")
    })
    hints.append({
        "bucket": bucket,
        "step": step,
        "replaced_position_ids": ids,
        "replaced_outcome_factors": factors,
    })
    logger.info(
        "add_accepted_positions: placement renege hint bucket=%s step=%s n_replaced=%s",
        bucket,
        step,
        len(ids),
    )


def _prior_bucket_rows(
    env: Any,
    *,
    memory_key: str,
    active_rows: List[Dict[str, Any]],
    winners: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return prior accepted rows, including terminal rows already expired."""
    winner_ids = {
        str(row.get("position_id") or "")
        for row in winners
        if isinstance(row, dict) and row.get("position_id")
    }
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for source in (active_rows, env.state.get(memory_key) or []):
        if not isinstance(source, list):
            continue
        for row in source:
            if not isinstance(row, dict):
                continue
            pos_id = str(row.get("position_id") or "")
            if pos_id and pos_id in winner_ids:
                continue
            dedupe_key = pos_id or repr(sorted(row.items()))
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            rows.append(row)
    return rows


def _record_internship_acceptances(
    state: Dict[str, Any], winners: List[Dict[str, Any]],
) -> None:
    # Acceptance is a durable event, independent of later resignation or completion.
    history = state.setdefault("_internship_acceptances", [])
    recorded_ids = {row.get("position_id") for row in history if isinstance(row, dict)}
    for position in winners:
        if (
            str(position.get("position_type", "")).startswith("internship:")
            and position["position_id"] not in recorded_ids
        ):
            history.append({key: position[key] for key in (
                "position_id", "position_type", "accepted_at_step", "committed_hours_per_week",
            )})
            recorded_ids.add(position["position_id"])


def add_accepted_positions(env: Any, action: Dict[str, Any]) -> None:
    """Create active_positions entries before dynamics clears offer buffers.

    Multiple accepts for the same **placement dedup key** in **one step** are
    merged: the entry with the **highest tier rank** wins (explicit, not
    last-wins). Keys come from :func:`positions.placement_dedup_key` so concurrent
    admits on different resolver tracks (e.g. MD vs PhD) are never collapsed.

    The student holds at most one terminal placement (full-time job or school
    program). Replacing a held placement appends to
    ``state['_placement_renege_hints']`` for dynamics-only trust penalties.
    """
    env.state["_placement_renege_hints"] = []

    attach_selected_row_snapshots(
        env.state,
        action,
        env.action_cfg,
        env.state_cfg,
        collection_roles={"offer_buffer"},
    )
    current_step = env.step_count + 1
    pos_type_to_ta_key = getattr(getattr(env, "_plugin", None), "_pos_type_to_ta_key", {}) or {}

    semantics = offer_semantics(env.state_cfg)
    career_ft_factors = semantics["career_ft_outcome_factors"]
    school_factors = semantics["school_outcome_factors"]
    terminal_factors = set(career_ft_factors) | set(school_factors)

    collected: List[Dict[str, Any]] = []
    for selected in iter_selected_collection_rows(
        env.state,
        action,
        env.action_cfg,
        env.state_cfg,
        collection_roles={"offer_buffer"},
    ):
        args = selected.args
        if args.get("decision") != "accept":
            continue
        offer = selected.row

        valid_steps = compute_position_valid_steps(offer, current_step)
        of_raw = offer.get("outcome_factor")
        is_terminal_placement = isinstance(of_raw, str) and of_raw in terminal_factors
        # Terminal placements can be post-graduation commitments with no active
        # senior-year work quarters, but they still count for renege memory.
        if not valid_steps and not is_terminal_placement:
            continue
        position_type = offer.get("position_type")
        if not position_type:
            continue
        position_type = canonicalize_position_type(
            position_type,
            domain=offer.get("domain"),
        ) or position_type

        pos_id = offer.get("position_id")
        if not pos_id:
            continue
        committed_hours = accepted_weekly_hours(args, offer)

        collected.append({
            "position_id": pos_id,
            "position_type": position_type,
            "outcome_factor": of_raw if isinstance(of_raw, str) else "",
            # Engine-owned: derived from the position type and its action's
            # time_allocation_key, never copied from the resolver's row.
            "committed_action": engine_committed_action(
                position_type,
                pos_type_to_ta_key,
            ),
            "committed_hours_per_week": committed_hours,
            "valid_steps": valid_steps,
            "accepted_at_step": current_step,
            "source_action": offer.get("source_action", ""),
            "tier": offer.get("tier", ""),
            "domain": offer.get("domain", "general"),
            "org": offer.get("source") or offer.get("org_name") or offer.get("company") or "",
            **({"department": offer["department"]} if offer.get("department") else {}),
        })

    if not collected:
        return

    # Terminal placements share one slot keyed by placement lane; every other
    # accepted position is keyed by its own position_id, so accepting a role
    # never evicts a held role of the same type (validation decides whether
    # the accept is allowed at all).
    def _entry_key(entry: Dict[str, Any]) -> Tuple[str, str]:
        if entry.get("outcome_factor") in terminal_factors:
            return placement_dedup_key(entry, env.state_cfg)
        return ("position_id", str(entry.get("position_id") or ""))

    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for entry in collected:
        key = _entry_key(entry)
        prev = by_key.get(key)
        r_new = tier_order_index(entry.get("tier"), env.state_cfg)
        if prev is None or r_new > tier_order_index(prev.get("tier"), env.state_cfg):
            if prev is not None and prev.get("position_id") != entry.get("position_id"):
                logger.info(
                    "add_accepted_positions: same-step duplicate placement_key=%s — "
                    "keeping tier=%r (rank %s) over tier=%r (rank %s)",
                    key,
                    entry.get("tier"),
                    r_new,
                    prev.get("tier"),
                    tier_order_index(prev.get("tier"), env.state_cfg),
                )
            by_key[key] = entry

    winners = list(by_key.values())
    _record_internship_acceptances(env.state, winners)

    winner_ids = {str(w.get("position_id") or "") for w in winners}

    # One terminal placement slot across full-time jobs and school programs:
    # accepting any terminal placement replaces whichever one is held.
    terminal_winners = [
        w for w in winners
        if isinstance(w, dict) and w.get("outcome_factor") in terminal_factors
    ]
    active_name = active_positions_name(env.state_cfg)
    active = list(env.state.get(active_name) or [])
    if terminal_winners:
        prior_slots = _prior_bucket_rows(
            env,
            memory_key=_EPISODE_PLACEMENT_ACCEPTED_POSITIONS,
            active_rows=[
                p for p in active
                if isinstance(p, dict) and p.get("outcome_factor") in terminal_factors
            ],
            winners=terminal_winners,
        )
        # Hints are labeled by the kind of placement given up, which decides
        # whether the dynamics model charges industry or faculty trust.
        for bucket, factors in (
            ("career_ft", career_ft_factors),
            ("school", school_factors),
        ):
            replaced = [r for r in prior_slots if r.get("outcome_factor") in factors]
            if replaced:
                _append_placement_renege_hint(
                    env, bucket=bucket, step=current_step, replaced_rows=replaced,
                )
        active = [
            p for p in active
            if not (isinstance(p, dict) and p.get("outcome_factor") in terminal_factors)
        ]
    active = [
        p for p in active
        if not (isinstance(p, dict) and str(p.get("position_id") or "") in winner_ids)
    ]
    # Empty-duration terminal placements are accepted commitments, not active
    # weekly positions.
    active.extend(w for w in winners if w.get("valid_steps"))
    env.state[active_name] = active
    if terminal_winners:
        env.state[_EPISODE_PLACEMENT_ACCEPTED_POSITIONS] = [
            dict(row) for row in terminal_winners if row.get("position_id")
        ]


def drop_held_placements(env: Any, action: Dict[str, Any]) -> List[str]:
    """Release held terminal placements named by ``drop_position``.

    A held full-time job or school placement may be resigned like any other
    position. Its outcome is zeroed (like a renege) and it leaves the
    placement memory. Returns the outcome factors to zero.
    """
    dropped_ids = dropped_position_ids(action)
    if not dropped_ids:
        return []
    semantics = offer_semantics(env.state_cfg)
    terminal_factors = set(semantics["career_ft_outcome_factors"]) | set(
        semantics["school_outcome_factors"]
    )
    factors: set[str] = set()
    memory = env.state.get(_EPISODE_PLACEMENT_ACCEPTED_POSITIONS)
    kept: List[Dict[str, Any]] = []
    for row in memory if isinstance(memory, list) else []:
        if isinstance(row, dict) and str(row.get("position_id") or "") in dropped_ids:
            factor = str(row.get("outcome_factor") or "")
            if factor in terminal_factors:
                factors.add(factor)
            continue
        kept.append(row)
    if isinstance(memory, list):
        env.state[_EPISODE_PLACEMENT_ACCEPTED_POSITIONS] = kept
    for row in env.state.get(active_positions_name(env.state_cfg)) or []:
        if (
            isinstance(row, dict)
            and str(row.get("position_id") or "") in dropped_ids
            and str(row.get("outcome_factor") or "") in terminal_factors
        ):
            factors.add(str(row["outcome_factor"]))
    return sorted(factors)


def remove_dropped_positions(env: Any, action: Dict[str, Any]) -> None:
    """Remove entries for explicit drop_position actions and implicit drops."""
    active_name = active_positions_name(env.state_cfg)
    active = env.state.get(active_name)
    if not active:
        return

    explicitly_dropped_ids = dropped_position_ids(action)
    # Raw ids here; collect_return_offer_requests str()-coerces its own copy.
    implicitly_dropped_ids = {
        d.get("position_id", "")
        for d in (action.get("_implicit_drops") or [])
        if isinstance(d, dict)
    }
    remove_ids = explicitly_dropped_ids | implicitly_dropped_ids
    if not remove_ids:
        return
    env.state[active_name] = [
        p for p in active
        if not (isinstance(p, dict) and p.get("position_id", "") in remove_ids)
    ]


# Steps at which a held program's reserved hours were charged to the budget.
PROGRAM_SERVED_STEPS = "served_steps"


def record_program_quarters_served(env: Any, action: Dict[str, Any]) -> None:
    """Mark this quarter served on each held program scheduled now.

    A quarter counts only when the weekly budget reserved the program's
    hours (not on leave, not dropping out, not abroad); positions dropped
    this step were already removed.
    """
    if not budget_reconciles_commitments(env.state, action):
        return
    step = env.step_count + 1
    for position in env.state.get(active_positions_name(env.state_cfg)) or []:
        if (
            isinstance(position, dict)
            and reserves_weekly_hours(position)
            and step in (position.get("valid_steps") or [])
        ):
            served = [s for s in position.get(PROGRAM_SERVED_STEPS) or [] if isinstance(s, int)]
            if step not in served:
                position[PROGRAM_SERVED_STEPS] = served + [step]


# Role families whose served quarters are recorded (``evidence.log`` reports
# them on the role_completed row), and the time_allocation key that works
# each one.
SUSTAINED_ROLE_TA_KEYS = {"research_position": "research", "clinical_placement": "volunteering"}


def record_role_quarters_served(env: Any, action: Dict[str, Any]) -> None:
    """Mark this quarter served on each held research or clinical role
    worked at no less than its committed weekly hours.

    Stored in the same ``served_steps`` list programs use; positions dropped
    this step (explicitly or for zero hours) were already removed.
    """
    step = env.step_count + 1
    ta = action.get("time_allocation") or {}
    if not isinstance(ta, dict):
        return
    pos_type_to_ta_key = getattr(getattr(env, "_plugin", None), "_pos_type_to_ta_key", {}) or {}
    for position in env.state.get(active_positions_name(env.state_cfg)) or []:
        if not isinstance(position, dict) or step not in (position.get("valid_steps") or []):
            continue
        ptype = str(position.get("position_type") or "")
        family = ptype.split(":", 1)[0]
        if family not in SUSTAINED_ROLE_TA_KEYS:
            continue
        committed = position.get("committed_hours_per_week")
        if not isinstance(committed, (int, float)) or isinstance(committed, bool) or committed <= 0:
            continue
        ta_key = time_allocation_key(ptype, pos_type_to_ta_key) or SUSTAINED_ROLE_TA_KEYS[family]
        if position_hours_this_step(ptype, ta.get(ta_key)) < committed:
            continue
        served = [s for s in position.get(PROGRAM_SERVED_STEPS) or [] if isinstance(s, int)]
        if step not in served:
            position[PROGRAM_SERVED_STEPS] = served + [step]


def expire_positions(env: Any) -> None:
    """Expire positions whose active window has ended."""
    step = env.step_count + 1
    expired = expire_declared_collections(
        env.state,
        step,
        env.state_cfg,
        collection_roles={"active_position"},
    )
    for rows in expired.expired_rows.values():
        log_expired_position_accomplishments(env.state, rows, step, env.state_cfg)


def annotate_implicit_position_drops(env: Any, action: Dict[str, Any]) -> Dict[str, Any]:
    """Add ``_implicit_drops`` for active positions not worked this step.

    Matching is type-aware: an ``internship:<subtype>`` position counts as
    worked only when ``do_internship`` hours of that subtype are allocated, and
    a ``clinical_placement`` only when clinical volunteering hours are. Terminal
    placements (full-time jobs) need no weekly hours and are never dropped
    here.
    """
    active = env.state.get(active_positions_name(env.state_cfg)) or []
    if not active:
        return action

    current_step = env.step_count + 1
    ta = action.get("time_allocation", {}) or {}
    pos_type_to_ta_key = getattr(getattr(env, "_plugin", None), "_pos_type_to_ta_key", {})
    terminal_factors = set(offer_semantics(env.state_cfg)["terminal_outcome_factors"])

    explicitly_dropped_ids = dropped_position_ids(action)

    implicit_drops = []
    for pos in active:
        if not isinstance(pos, dict):
            continue
        valid_steps = pos.get("valid_steps") or []
        if valid_steps and current_step not in valid_steps:
            continue
        if str(pos.get("outcome_factor") or "") in terminal_factors:
            continue
        # A launched venture stays live through quarters without startup_work
        # hours (leave, study abroad, busy quarters); only shut_down_startup
        # ends the founder position.
        if str(pos.get("position_type") or "") == "startup_founder":
            continue
        pos_id = pos.get("position_id", "")
        if pos_id in explicitly_dropped_ids:
            continue
        ptype = pos.get("position_type", "")
        ta_key = time_allocation_key(ptype, pos_type_to_ta_key)
        if ta_key is None:
            continue
        if position_hours_this_step(ptype, ta.get(ta_key)) <= 0:
            implicit_drops.append({
                "position_id": pos_id,
                "position_type": ptype,
                "ta_key": ta_key,
                "tier": pos.get("tier", ""),
                "org": pos.get("org", ""),
            })

    return dict(action, _implicit_drops=implicit_drops) if implicit_drops else action


def update_opportunity_buffers(env: Any, action: Dict[str, Any]) -> None:
    """Apply declared offer-buffer ops, then expire offers whose deadline passed."""
    apply_declared_action_state_ops(env.state, action, env.action_cfg)
    expire_declared_collections(
        env.state,
        env.step_count,
        env.state_cfg,
        collection_roles={"offer_buffer"},
    )
