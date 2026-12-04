"""Generic deterministic state operations declared in environment YAML.

The primitives here deliberately stay small. They know about collections,
selected rows, expiration predicates, and declarative state updates, but not
about any domain nouns such as offers, positions, grants, or jobs.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, Mapping


@dataclass
class StateOpResult:
    """Rows affected by generic state operations."""

    removed_rows: Dict[str, list[Dict[str, Any]]] = field(default_factory=dict)
    expired_rows: Dict[str, list[Dict[str, Any]]] = field(default_factory=dict)

    def extend(self, other: "StateOpResult") -> None:
        for name, rows in other.removed_rows.items():
            self.removed_rows.setdefault(name, []).extend(rows)
        for name, rows in other.expired_rows.items():
            self.expired_rows.setdefault(name, []).extend(rows)


@dataclass(frozen=True)
class SelectedRow:
    """A structural action's selected collection row."""

    action_name: str
    args: Dict[str, Any]
    collection_name: str
    index: int
    row: Dict[str, Any]


def apply_declared_structural_state_updates(
    state: Dict[str, Any],
    action: Dict[str, Any],
    action_cfg: Mapping[str, Any] | None,
) -> None:
    """Apply generic ``sets_state`` / ``sets_state_from_arg`` declarations."""
    defs_by_name = _structural_action_defs_by_name(action_cfg)
    for name, args in iter_structural_action_args(action):
        action_def = defs_by_name.get(name)
        if not action_def:
            continue
        for state_key, value in (action_def.get("sets_state") or {}).items():
            state[state_key] = value
        for state_key, arg_name in (action_def.get("sets_state_from_arg") or {}).items():
            value = args.get(arg_name)
            if value is not None:
                state[state_key] = value


def apply_declared_action_state_ops(
    state: Dict[str, Any],
    action: Dict[str, Any],
    action_cfg: Mapping[str, Any] | None,
) -> StateOpResult:
    """Run generic ``state_ops`` attached to fired structural actions."""
    result = StateOpResult()
    defs_by_name = _structural_action_defs_by_name(action_cfg)
    pending_row_removals: list[tuple[str, int]] = []
    snapshots: Dict[str, list[Any]] = {}
    for name, args in iter_structural_action_args(action):
        action_def = defs_by_name.get(name)
        if not action_def:
            continue
        for raw_op in action_def.get("state_ops") or []:
            if not isinstance(raw_op, Mapping):
                continue
            if raw_op.get("op") == "remove_selected_row":
                selected = _selected_row_ref(state, args, raw_op, snapshots)
                if selected is not None:
                    pending_row_removals.append(selected)
    _apply_pending_row_removals(state, pending_row_removals, snapshots, result)
    return result


def expire_declared_collections(
    state: Dict[str, Any],
    step: int,
    state_cfg: Mapping[str, Any] | None,
    *,
    factor_names: Iterable[str] | None = None,
    collection_roles: Iterable[str] | None = None,
) -> StateOpResult:
    """Expire rows for list factors that declare ``collection.expire`` rules."""
    result = StateOpResult()
    if not isinstance(state_cfg, Mapping):
        return result
    allowed = collection_factor_names(
        state_cfg,
        factor_names=factor_names,
        collection_roles=collection_roles,
    )
    for factor in state_cfg.get("factors", []) or []:
        if not isinstance(factor, Mapping):
            continue
        name = str(factor.get("name") or factor.get("id") or "")
        if not name or (allowed is not None and name not in allowed):
            continue
        collection = factor.get("collection")
        if not isinstance(collection, Mapping):
            continue
        expire = collection.get("expire")
        if not isinstance(expire, Mapping):
            continue
        rows = state.get(name)
        if not isinstance(rows, list):
            continue
        kept: list[Any] = []
        expired: list[Dict[str, Any]] = []
        for row in rows:
            if isinstance(row, dict) and _row_is_expired(row, expire, step):
                expired.append(row)
            else:
                kept.append(row)
        if expired:
            state[name] = kept
            result.expired_rows[name] = expired
    return result


def collection_factor_names(
    state_cfg: Mapping[str, Any] | None,
    *,
    factor_names: Iterable[str] | None = None,
    collection_roles: Iterable[str] | None = None,
) -> set[str] | None:
    """Return collection factor names selected by explicit names and/or roles.

    ``None`` means all declared collections are allowed. Supplying both filters
    returns their union so callers can mix migration-era explicit names with
    newer role declarations.
    """
    selected: set[str] = set(factor_names or [])
    roles = {str(role) for role in (collection_roles or [])}
    if roles and isinstance(state_cfg, Mapping):
        for factor in state_cfg.get("factors", []) or []:
            if not isinstance(factor, Mapping):
                continue
            collection = factor.get("collection")
            if not isinstance(collection, Mapping):
                continue
            role = collection.get("role") or collection.get("kind")
            if str(role or "") not in roles:
                continue
            name = str(factor.get("name") or factor.get("id") or "")
            if name:
                selected.add(name)
    if factor_names is None and collection_roles is None:
        return None
    return selected


def attach_selected_row_snapshots(
    state: Dict[str, Any],
    action: Dict[str, Any],
    action_cfg: Mapping[str, Any] | None,
    state_cfg: Mapping[str, Any] | None = None,
    *,
    collection_roles: Iterable[str] | None = None,
) -> None:
    """Attach pre-mutation selected-row snapshots to structural action args.

    Snapshot field names are declared on ``state_ops`` via ``snapshot_arg``.
    This is useful when dynamics may append new rows before the selected row is
    removed: later generic removal can still target the row the agent saw.
    """
    structural = _structural_slot(action)
    if not isinstance(structural, list):
        return
    allowed = collection_factor_names(
        state_cfg or {},
        collection_roles=collection_roles,
    ) if state_cfg is not None or collection_roles is not None else None
    defs_by_name = _structural_action_defs_by_name(action_cfg)
    for item in structural:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        action_def = defs_by_name.get(name)
        if not action_def:
            continue
        if not isinstance(item.get("args"), dict):
            item["args"] = {k: v for k, v in item.items() if k != "name"}
        args = item["args"]
        for raw_op in action_def.get("state_ops") or []:
            if not isinstance(raw_op, Mapping) or raw_op.get("op") != "remove_selected_row":
                continue
            collection_name = _resolve_collection_name(args, raw_op)
            if not _collection_allowed(collection_name, allowed):
                continue
            snapshot_arg = _snapshot_arg(raw_op)
            if snapshot_arg in args:
                continue
            selected = _selected_row_by_index(state, args, raw_op)
            if selected is not None:
                args[snapshot_arg] = deepcopy(selected.row)


def iter_selected_collection_rows(
    state: Dict[str, Any],
    action: Mapping[str, Any],
    action_cfg: Mapping[str, Any] | None,
    state_cfg: Mapping[str, Any] | None = None,
    *,
    collection_roles: Iterable[str] | None = None,
) -> Iterator[SelectedRow]:
    """Yield rows selected by declarative ``remove_selected_row`` operations."""
    allowed = collection_factor_names(
        state_cfg or {},
        collection_roles=collection_roles,
    ) if state_cfg is not None or collection_roles is not None else None
    defs_by_name = _structural_action_defs_by_name(action_cfg)
    for name, args in iter_structural_action_args(action):
        action_def = defs_by_name.get(name)
        if not action_def:
            continue
        for raw_op in action_def.get("state_ops") or []:
            if not isinstance(raw_op, Mapping) or raw_op.get("op") != "remove_selected_row":
                continue
            collection_name = _resolve_collection_name(args, raw_op)
            if not _collection_allowed(collection_name, allowed):
                continue
            selected = _selected_row_from_args_or_state(
                state,
                name,
                args,
                raw_op,
                collection_name,
            )
            if selected is not None:
                yield selected


def _structural_slot(action: Mapping[str, Any]) -> Any:
    """The generic structural slot via the engine's canonical extractor
    (``structural_actions``; legacy ``structural`` only when it is the sole key)."""
    from fuzzy_bench.runtime.action import iter_structural_slot_values

    slots = iter_structural_slot_values(dict(action), None)
    return slots[0][2] if slots else None


def iter_structural_action_args(
    action: Mapping[str, Any],
) -> Iterator[tuple[str, Dict[str, Any]]]:
    """Yield structural action names and flattened args from either supported shape."""
    structural = _structural_slot(action)
    if isinstance(structural, list):
        for item in structural:
            if isinstance(item, str):
                yield item, {}
                continue
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "")
            if not name:
                continue
            merged = {key: value for key, value in item.items() if key not in {"name", "args"}}
            nested = item.get("args")
            if isinstance(nested, Mapping):
                merged.update(nested)
            yield name, merged
    elif isinstance(structural, Mapping):
        for name, args in structural.items():
            yield str(name), dict(args) if isinstance(args, Mapping) else {}


def _structural_action_defs_by_name(
    action_cfg: Mapping[str, Any] | None,
) -> Dict[str, Mapping[str, Any]]:
    if not action_cfg:
        return {}
    return {
        str(item.get("name")): item
        for item in action_cfg.get("parameters", []) or []
        if isinstance(item, Mapping)
        and item.get("parameter_group") == "structural"
        and item.get("name")
    }


def _selected_row_ref(
    state: Dict[str, Any],
    args: Mapping[str, Any],
    op: Mapping[str, Any],
    snapshots: Dict[str, list[Any]],
) -> tuple[str, int] | None:
    collection_name = _resolve_collection_name(args, op)
    if not collection_name:
        return None
    rows = state.get(collection_name)
    if not isinstance(rows, list):
        return None
    preselected = _snapshot_row_from_args(args, op)
    if isinstance(preselected, Mapping):
        for idx, row in enumerate(rows):
            if isinstance(row, Mapping) and _row_matches_reference(row, preselected):
                snapshots.setdefault(collection_name, list(rows))
                return collection_name, idx
        return None
    index_arg = str(op.get("index_arg") or "")
    if not index_arg:
        return None
    try:
        index = int(args.get(index_arg))
    except (TypeError, ValueError):
        return None
    snapshot = snapshots.setdefault(collection_name, list(rows))
    if not (0 <= index < len(snapshot)) or not isinstance(snapshot[index], dict):
        return None
    return collection_name, index


def _selected_row_by_index(
    state: Mapping[str, Any],
    args: Mapping[str, Any],
    op: Mapping[str, Any],
) -> SelectedRow | None:
    collection_name = _resolve_collection_name(args, op)
    selected = _selected_row_from_args_or_state(
        dict(state),
        "",
        args,
        op,
        collection_name,
        use_snapshot=False,
    )
    return selected


def _selected_row_from_args_or_state(
    state: Mapping[str, Any],
    action_name: str,
    args: Mapping[str, Any],
    op: Mapping[str, Any],
    collection_name: str,
    *,
    use_snapshot: bool = True,
) -> SelectedRow | None:
    if not collection_name:
        return None
    index = _selected_index(args, op)
    if index is None:
        return None
    if use_snapshot:
        snapshot = _snapshot_row_from_args(args, op)
        if isinstance(snapshot, Mapping):
            return SelectedRow(
                action_name=action_name,
                args=dict(args),
                collection_name=collection_name,
                index=index,
                row=dict(snapshot),
            )
    rows = state.get(collection_name)
    if not isinstance(rows, list) or not (0 <= index < len(rows)):
        return None
    row = rows[index]
    if not isinstance(row, Mapping):
        return None
    return SelectedRow(
        action_name=action_name,
        args=dict(args),
        collection_name=collection_name,
        index=index,
        row=dict(row),
    )


def _row_matches_reference(row: Mapping[str, Any], reference: Mapping[str, Any]) -> bool:
    """Return True when ``row`` is the same buffered row as ``reference``.

    Some environments append new rows during dynamics and then remove the
    selected pre-step row afterward. Matching on the pre-step row snapshot
    avoids accidentally deleting a newly appended row that now occupies the
    same index.
    """
    row_pid = row.get("position_id")
    ref_pid = reference.get("position_id")
    if row_pid or ref_pid:
        return bool(row_pid and ref_pid and row_pid == ref_pid)
    keys = (
        "source",
        "source_action",
        "offer_type",
        "domain",
        "tier",
        "expires_at_step",
        "offer_class",
    )
    return all(row.get(key) == reference.get(key) for key in keys)


def _apply_pending_row_removals(
    state: Dict[str, Any],
    pending: list[tuple[str, int]],
    snapshots: Mapping[str, list[Any]],
    result: StateOpResult,
) -> None:
    first_seen: Dict[str, list[int]] = {}
    for collection_name, index in pending:
        indices = first_seen.setdefault(collection_name, [])
        if index not in indices:
            indices.append(index)
    for collection_name, indices in first_seen.items():
        rows = state.get(collection_name)
        snapshot = snapshots.get(collection_name) or []
        if not isinstance(rows, list):
            continue
        result.removed_rows[collection_name] = [
            snapshot[index]
            for index in indices
            if 0 <= index < len(snapshot) and isinstance(snapshot[index], dict)
        ]
        for index in sorted(indices, reverse=True):
            if 0 <= index < len(rows):
                rows.pop(index)


def _resolve_collection_name(args: Mapping[str, Any], op: Mapping[str, Any]) -> str:
    arg_name = op.get("collection_from_arg")
    if arg_name:
        return str(args.get(str(arg_name)) or "")
    return str(op.get("collection") or "")


def _selected_index(args: Mapping[str, Any], op: Mapping[str, Any]) -> int | None:
    index_arg = str(op.get("index_arg") or "")
    if not index_arg:
        return None
    try:
        return int(args.get(index_arg))
    except (TypeError, ValueError):
        return None


def _snapshot_arg(op: Mapping[str, Any]) -> str:
    return str(op.get("snapshot_arg") or "_pre_dynamics_offer")


def _snapshot_row_from_args(
    args: Mapping[str, Any],
    op: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    snapshot = args.get(_snapshot_arg(op))
    if isinstance(snapshot, Mapping):
        return snapshot
    legacy = args.get("_pre_dynamics_offer")
    return legacy if isinstance(legacy, Mapping) else None


def _collection_allowed(collection_name: str, allowed: set[str] | None) -> bool:
    return bool(collection_name) and (allowed is None or collection_name in allowed)


def _row_is_expired(row: Mapping[str, Any], rule: Mapping[str, Any], step: int) -> bool:
    field = str(rule.get("field") or "")
    op = str(rule.get("op") or "")
    value = row.get(field)
    if op == "lte_step":
        return isinstance(value, (int, float)) and value <= step
    if op == "no_future_steps":
        if not isinstance(value, list):
            return False
        return not any(
            isinstance(item, (int, float)) and item > step
            for item in value
        )
    return False
