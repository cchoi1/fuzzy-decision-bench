"""Action-shape helpers for the NFL head coach environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class EventRow:
    """One parsed event-list row, preserving its original list index."""

    index: int
    name: str
    args: Dict[str, Any]


class ActionShapeError(ValueError):
    """Raised when action shapes are malformed."""


def _handle_shape_error(parse_errors: List[str] | None, message: str) -> None:
    """Record malformed-shape details, raising only outside validation collection."""
    if parse_errors is not None:
        parse_errors.append(message)
        return
    raise ActionShapeError(message)


def event_rows(
    action: Dict[str, Any],
    group_name: str,
    *,
    expected_name: str,
    parse_errors: List[str] | None = None,
) -> List[EventRow]:
    """Parse canonical `{"name": ..., "args": {...}}` event-list rows."""
    if not isinstance(action, dict):
        _handle_shape_error(
            parse_errors,
            "action must be an object.",
        )
        return []

    data = action.get(group_name)
    if data is None:
        return []

    if not isinstance(data, list):
        _handle_shape_error(
            parse_errors,
            f"{group_name} must be a list of event rows.",
        )
        return []

    out: List[EventRow] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            _handle_shape_error(
                parse_errors,
                f"{group_name}[{idx}] must be an object with 'name' and 'args'.",
            )
            continue

        extra_keys = set(item) - {"name", "args"}
        if extra_keys:
            keys = ", ".join(sorted(extra_keys))
            _handle_shape_error(
                parse_errors,
                f"{group_name}[{idx}] has unexpected top-level keys: {keys}; "
                "put arguments inside 'args'.",
            )
            continue

        name = item.get("name")
        if name != expected_name:
            _handle_shape_error(
                parse_errors,
                f"{group_name}[{idx}] must have name '{expected_name}'.",
            )
            continue

        raw_args = item.get("args")
        if not isinstance(raw_args, dict):
            _handle_shape_error(
                parse_errors,
                f"{group_name}[{idx}].args must be an object.",
            )
            continue

        out.append(EventRow(index=idx, name=str(name), args=dict(raw_args)))
    return out


def get_trade_priorities(
    action: Dict[str, Any],
    *,
    parse_errors: List[str] | None = None,
) -> List[Any]:
    """Return canonical trade-target priority values or raise on malformed shape."""
    if not isinstance(action, dict):
        _handle_shape_error(parse_errors, "action must be a dict.")
        return []

    if "trade_priorities" not in action:
        return []

    group = action.get("trade_priorities")
    if not isinstance(group, dict):
        _handle_shape_error(
            parse_errors,
            "trade_priorities must be a dict with trade_target_positions.priorities.",
        )
        return []

    target = group.get("trade_target_positions")
    if not isinstance(target, dict):
        _handle_shape_error(
            parse_errors,
            "trade_priorities.trade_target_positions must be a dict.",
        )
        return []

    priorities = target.get("priorities")
    if not isinstance(priorities, list):
        _handle_shape_error(
            parse_errors,
            "trade_priorities.trade_target_positions.priorities must be a list.",
        )
        return []
    return priorities
