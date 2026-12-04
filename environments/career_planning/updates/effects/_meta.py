"""Shared helpers for writing engine selection events and warnings to ``dynamics_meta``."""

from __future__ import annotations

from typing import Any, Dict, List


def rejected_event(action: Any, reason: str, **fields: Any) -> Dict[str, Any]:
    """A rejected selection event for the agent's history."""
    return {"action": action, **fields, "outcome": "rejected", "reason": reason}


def rejected_row_event(row: Dict[str, Any], reason: str) -> Dict[str, Any]:
    return rejected_event(row.get("name", ""), reason, action_index=row.get("action_index"))


def transition_meta(transition: Any) -> Dict[str, Any]:
    meta = getattr(transition, "dynamics_meta", None)
    return meta if isinstance(meta, dict) else {}


def store_meta(transition: Any, meta: Dict[str, Any]) -> None:
    try:
        transition.dynamics_meta = meta
    except (AttributeError, TypeError):
        pass


def _append_events(meta: Dict[str, Any], events: List[Dict[str, Any]]) -> None:
    existing = meta.get("selection_events")
    meta["selection_events"] = (existing if isinstance(existing, list) else []) + events


def _append_warnings(meta: Dict[str, Any], warnings: List[str]) -> None:
    existing = meta.get("warnings")
    meta["warnings"] = (existing if isinstance(existing, list) else []) + warnings


def record_events(transition: Any, events: List[Dict[str, Any]] = (), warnings: List[str] = ()) -> None:
    """Append engine selection events and warnings to the transition's dynamics_meta."""
    if not events and not warnings:
        return
    meta = transition_meta(transition)
    _append_events(meta, list(events))
    _append_warnings(meta, list(warnings))
    store_meta(transition, meta)


def drop_resolver_events(meta: Dict[str, Any], actions: set[str] | frozenset[str]) -> List[Dict[str, Any]]:
    """Remove resolver-written selection events for ``actions`` (the engine re-emits them)."""
    events = meta.get("selection_events")
    events = events if isinstance(events, list) else []
    dropped = [e for e in events if isinstance(e, dict) and str(e.get("action", "")) in actions]
    meta["selection_events"] = [
        e for e in events if not (isinstance(e, dict) and str(e.get("action", "")) in actions)
    ]
    return dropped
