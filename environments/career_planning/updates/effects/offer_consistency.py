"""Consistency between buffered offers and selection events.

The unified dynamics call emits decisions; the effects package materializes
offers and selection events. Transition validation strips dynamics-written
events, while reconciliation checks the materialized records against their
events.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Set

from ..common import OFFER_BUFFERS
from ..schema_config import action_resolution_specs, offer_semantics


def _strip_gated_events(
    dynamics_meta: Dict[str, Any],
    action_cfg: Mapping[str, Any] | None = None,
) -> None:
    """Strip application and competition events written directly by dynamics.

    The decision arrays own these events; the engine re-emits them."""
    specs = action_resolution_specs(action_cfg)
    apply_sources = {
        name for name, spec in specs.items() if spec.get("group") == "applications"
    }
    # Competition events are also resolver-gated; strip dynamics-emitted
    # selection_events for those actions to avoid retry loops.
    gated_event_actions = apply_sources | {
        name for name, spec in specs.items() if spec.get("group") == "competitions"
    }
    if isinstance(dynamics_meta, dict):
        events = dynamics_meta.get("selection_events")
        if isinstance(events, list):
            dynamics_meta["selection_events"] = [
                ev for ev in events
                if not (
                    isinstance(ev, dict)
                    and str(ev.get("action", "")) in gated_event_actions
                )
            ]


_REJECTION_OUTCOMES = frozenset({"rejected", "declined"})


def _strip_ungated_rejection_events(
    dynamics_meta: Dict[str, Any],
    action_cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """Drop dynamics-emitted rejected/declined events for ungated actions.

    Only resolver-gated actions (applications, competitions, evaluations)
    have a selection decision that can reject. Any other action (for example
    ``world_inbound`` or ``do_internship``) produces no rejection the
    dynamics model may report; the engine's own rejection events (inbound or
    return-offer invariants) are added after this check runs."""
    events = dynamics_meta.get("selection_events")
    if not isinstance(events, list) or not events:
        return []
    gated = {
        name for name, spec in action_resolution_specs(action_cfg).items()
        if spec.get("group") in ("applications", "competitions", "evaluations")
    }
    kept: list[Any] = []
    warnings: list[str] = []
    for ev in events:
        if (
            isinstance(ev, dict)
            and str(ev.get("outcome") or "").lower() in _REJECTION_OUTCOMES
            and str(ev.get("action") or "") not in gated
        ):
            warnings.append(
                f"selection_events: dropped {str(ev.get('outcome')).lower()} event "
                f"for an action with no selection gate (action={ev.get('action')!r})"
            )
            continue
        kept.append(ev)
    if len(kept) != len(events):
        dynamics_meta["selection_events"] = kept
    return warnings


def _strip_unbacked_selection_events(
    old_state: Dict[str, Any],
    new_state: Dict[str, Any],
    dynamics_meta: Dict[str, Any],
    state_cfg: Mapping[str, Any] | None = None,
    requests: Mapping[str, Any] | None = None,
) -> list[str]:
    """Drop dynamics-emitted selection events the engine cannot back.

    The engine writes selection events from the resolution arrays, so a
    dynamics-emitted event is kept only when it is backed: an ``offered``
    event needs a matching new offer row, and a ``direct`` event needs a
    resolution request for its action this step. Unbacked events are
    stripped with a warning instead of failing the step.
    """
    events = dynamics_meta.get("selection_events")
    if not isinstance(events, list) or not events:
        return []
    requested_actions = {
        str(item.get("name") or "")
        for group in ("applications", "evaluations")
        for item in ((requests or {}).get(group) or [])
        if isinstance(item, dict)
    }
    if (requests or {}).get("competitions"):
        requested_actions.add("enter_competition")
    offered_problems: list[tuple[Dict[str, Any], str]] = []
    _validate_offered_events_have_rows(
        old_state, new_state, dynamics_meta, offered_problems, state_cfg,
    )
    unbacked_offered = {id(ev) for ev, _ in offered_problems}
    kept: list[Any] = []
    warnings: list[str] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        outcome = str(ev.get("outcome", "")).lower()
        if id(ev) in unbacked_offered:
            warnings.append(
                "selection_events: dropped unbacked offered event "
                f"(action={ev.get('action')!r}, position_id={ev.get('position_id')!r})"
            )
            continue
        needs_request = outcome == "direct" or _is_non_buffer_offered_event(ev, state_cfg)
        if needs_request and str(ev.get("action") or "") not in requested_actions:
            warnings.append(
                f"selection_events: dropped {outcome} event with no resolution request "
                f"(action={ev.get('action')!r})"
            )
            continue
        kept.append(ev)
    if len(kept) != len(events):
        dynamics_meta["selection_events"] = kept
    return warnings


def _validate_offered_events_have_rows(
    old_state: Dict[str, Any],
    new_state: Dict[str, Any],
    dynamics_meta: Dict[str, Any],
    errors: list,
    state_cfg: Mapping[str, Any] | None = None,
) -> None:
    """Collect (event, message) pairs for offered events without a matching row."""
    events = dynamics_meta.get("selection_events") or []
    if not isinstance(events, list):
        return
    offered_events = [
        ev for ev in events
        if isinstance(ev, dict)
        and str(ev.get("outcome", "")).lower() in ("offered", "accepted")
    ]
    if not offered_events:
        return

    old_sigs = _record_offer_signatures(old_state)
    old_position_ids = _visible_position_ids(old_state)
    new_offers = [
        offer
        for buf_name in OFFER_BUFFERS
        for offer in (new_state.get(buf_name) or [])
        if isinstance(new_state.get(buf_name), list)
        and isinstance(offer, dict)
        and (buf_name, _offer_signature(offer)) not in old_sigs
    ]
    new_offer_ids = {
        str(offer.get("position_id"))
        for offer in new_offers
        if offer.get("position_id")
    }
    new_offers_by_action: Dict[str, int] = {}
    for offer in new_offers:
        sa = str(offer.get("source_action", ""))
        if sa:
            new_offers_by_action[sa] = new_offers_by_action.get(sa, 0) + 1
    used_actions: Dict[str, int] = {}

    for ev in offered_events:
        if _is_non_buffer_offered_event(ev, state_cfg):
            continue
        ev_pid = ev.get("position_id")
        if isinstance(ev_pid, str) and ev_pid:
            if ev_pid in old_position_ids or ev_pid in new_offer_ids:
                continue
            errors.append((
                ev,
                f"selection_events: outcome=offered for position_id={ev_pid!r} "
                "but no matching new offer row in pipeline_offers/unsolicited_offers.",
            ))
            continue
        action_name = str(ev.get("action", "") or "")
        if not action_name:
            continue
        used = used_actions.get(action_name, 0)
        avail = new_offers_by_action.get(action_name, 0)
        if used >= avail:
            errors.append((
                ev,
                f"selection_events: outcome=offered for action={action_name!r} "
                "(no position_id) but no unmatched new offer row from this "
                "source_action exists in pipeline_offers/unsolicited_offers.",
            ))
        else:
            used_actions[action_name] = used + 1


def reconcile_offers_and_events(
    state: Dict[str, Any],
    dynamics_meta: Dict[str, Any] | None,
    old_state: Dict[str, Any],
    state_cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """Remove phantom offered events and new offers without supporting events.

    Called after decision materialization; returns warnings for the trace."""
    if not isinstance(dynamics_meta, dict):
        return []
    events = dynamics_meta.get("selection_events")
    if not isinstance(events, list):
        return []

    warnings: list[str] = []

    # All rows currently present in the agent-visible buffers + active.
    new_offers_by_pid: Dict[str, Dict[str, Any]] = {}
    new_offers_by_src: Dict[str, list[Dict[str, Any]]] = {}
    old_sigs = _record_offer_signatures(old_state)
    for buf_name in OFFER_BUFFERS:
        buf = state.get(buf_name)
        if not isinstance(buf, list):
            continue
        for offer in buf:
            if not isinstance(offer, dict):
                continue
            if (buf_name, _offer_signature(offer)) in old_sigs:
                continue  # pre-existing row; not new this step
            pid = offer.get("position_id")
            if isinstance(pid, str) and pid:
                new_offers_by_pid[pid] = offer
            src = str(offer.get("source_action") or "")
            if src:
                new_offers_by_src.setdefault(src, []).append(offer)

    # All position_ids visible anywhere (incl. active and pre-existing).
    visible_pids = _visible_position_ids(state)

    # 1. Phantom-event sweep: drop offered events with no matching row.
    kept_events: list[Dict[str, Any]] = []
    matched_pids: set[str] = set()
    matched_src_counts: Dict[str, int] = {}
    for ev in events:
        if not isinstance(ev, dict):
            kept_events.append(ev)
            continue
        outcome = str(ev.get("outcome") or "").lower()
        if outcome not in ("offered", "accepted"):
            kept_events.append(ev)
            continue
        if _is_non_buffer_offered_event(ev, state_cfg):
            kept_events.append(ev)
            continue
        ev_pid = ev.get("position_id")
        if isinstance(ev_pid, str) and ev_pid:
            if ev_pid in visible_pids:
                kept_events.append(ev)
                matched_pids.add(ev_pid)
                continue
            warnings.append(
                f"reconcile: dropped phantom selection_event "
                f"(action={ev.get('action')!r}, outcome={outcome!r}, "
                f"position_id={ev_pid!r}) — no matching offer row."
            )
            continue
        # No position_id: try to match by source_action against any new row.
        src = str(ev.get("action") or "")
        avail = new_offers_by_src.get(src) or []
        used = matched_src_counts.get(src, 0)
        if used < len(avail):
            kept_events.append(ev)
            matched_src_counts[src] = used + 1
            matched_pid = avail[used].get("position_id")
            if isinstance(matched_pid, str):
                matched_pids.add(matched_pid)
            continue
        warnings.append(
            f"reconcile: dropped phantom selection_event "
            f"(action={src!r}, outcome={outcome!r}, no position_id) "
            f"— no unmatched offer row from this source_action."
        )

    # 2. Orphan-row sweep: drop new offer rows with no offered event tying them.
    orphan_pids: set[str] = set()
    for pid, offer in new_offers_by_pid.items():
        if pid in matched_pids:
            continue
        src = str(offer.get("source_action") or "")
        # If we matched a source_action above without a position_id, that
        # counts as covering this row.
        if matched_src_counts.get(src, 0) > 0 and src in new_offers_by_src:
            # Heuristic: position match is the most informative; if any event
            # cited this src and didn't carry a pid, accept the row as covered.
            continue
        warnings.append(
            f"reconcile: dropped orphan new offer (position_id={pid!r}, "
            f"source_action={src!r}) — no matching offered selection_event."
        )
        orphan_pids.add(pid)

    # Apply the sweeps.
    if len(kept_events) != len(events):
        dynamics_meta["selection_events"] = kept_events
    if orphan_pids:
        for buf_name in OFFER_BUFFERS:
            buf = state.get(buf_name)
            if not isinstance(buf, list):
                continue
            state[buf_name] = [
                o for o in buf
                if not (
                    isinstance(o, dict)
                    and o.get("position_id") in orphan_pids
                )
            ]

    return warnings


def _is_non_buffer_offered_event(
    event: Dict[str, Any],
    state_cfg: Mapping[str, Any] | None = None,
) -> bool:
    non_buffer_actions = offer_semantics(state_cfg)["non_buffer_offered_event_actions"]
    return (
        str(event.get("outcome") or "").lower() == "offered"
        and str(event.get("action") or "") in non_buffer_actions
        and not event.get("position_id")
    )


def _visible_position_ids(state: Dict[str, Any]) -> set[str]:
    return {
        str(row["position_id"])
        for key in ("active_positions", *OFFER_BUFFERS)
        for row in (state.get(key) or [])
        if isinstance(state.get(key), list)
        and isinstance(row, dict) and row.get("position_id")
    }


def _record_offer_signatures(state: Dict[str, Any]) -> Set[tuple]:
    return {
        (buf_name, _offer_signature(e))
        for buf_name in OFFER_BUFFERS
        for e in (state.get(buf_name) or [])
        if isinstance(state.get(buf_name), list) and isinstance(e, dict)
    }


def _offer_signature(offer: Dict[str, Any]) -> tuple:
    return (
        offer.get("position_id", ""),
        offer.get("source_action", ""),
        offer.get("offer_type", ""),
        offer.get("domain", ""),
        offer.get("expires_at_step", ""),
    )


def strip_dynamics_selection_events(
    old_state: Dict[str, Any],
    new_state: Dict[str, Any],
    dynamics_meta: Dict[str, Any] | None,
    *,
    state_cfg: Mapping[str, Any] | None = None,
    action_cfg: Mapping[str, Any] | None = None,
    requests: Mapping[str, Any] | None = None,
) -> None:
    """Strip dynamics-emitted selection events the engine owns or cannot back.

    Offer buffers and accomplishments are ``dynamics: postprocess``, so the
    dynamics model never writes offer rows; only its events need checking."""
    if dynamics_meta is None:
        return
    _strip_gated_events(dynamics_meta, action_cfg)
    event_warnings = _strip_ungated_rejection_events(dynamics_meta, action_cfg)
    event_warnings += _strip_unbacked_selection_events(
        old_state, new_state, dynamics_meta, state_cfg, requests,
    )
    if event_warnings:
        dynamics_meta.setdefault("warnings", []).extend(event_warnings)
