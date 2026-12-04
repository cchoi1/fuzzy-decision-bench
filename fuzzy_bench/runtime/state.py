"""Read `state.yaml`: what each factor is, how it may change, and who may see it.

`state.yaml` lists every state factor: its type, range, update mode and owner.
This file reads that list into `FactorSpec` objects and checks a whole state, or a
single value, against them. It also decides which groups each reader may see.

A reader is called an "audience". Two examples:
- `llm_agents`: the policy model that picks actions.
- `dynamics_prompt`: the model that predicts the next state.

How a group is hidden:
In `state.yaml`, a group can say `visibility: {<audience>: hidden}`.
Every factor in that group is then hidden from that audience.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, Mapping

from fuzzy_bench.runtime.issues import ValidationIssue, issue


class StrEnum(str, Enum):
    """An enum whose members act like plain text.

    `str(member)` gives its value, such as "delta", not "UpdateMode.DELTA".
    """

    def __str__(self) -> str:
        return self.value


class FactorType(StrEnum):
    """The kind of value a state factor holds."""

    CONTINUOUS = "continuous"  # any number, such as 0.75
    INTEGER = "integer"        # a whole number
    ENUM = "enum"              # one choice from a fixed list
    BOOL = "bool"              # True or False
    STRING = "string"          # short text
    TEXT = "text"              # longer text
    RECORD = "record"          # a dict with named fields
    LIST = "list"              # a list of items
    MAP = "map"                # a dict from keys to values


class UpdateMode(StrEnum):
    """How a state factor is allowed to change from one step to the next."""

    DELTA = "delta"            # add an amount to the old value
    ABSOLUTE = "absolute"      # set a new value directly
    SET = "set"                # set a new value directly
    APPEND = "append"          # add an item to the end of a list
    MERGE = "merge"            # add or update keys in a dict
    REPLACE = "replace"        # swap the whole value for a new one
    DERIVED = "derived"        # worked out from other factors; never written directly
    FIXED = "fixed"            # never changes
    RESOLVER = "resolver"      # set by a resolver, which decides outcomes
    ENGINE = "engine"          # set by the engine's own code


class Owner(StrEnum):
    """Who is allowed to write a state factor.

    A change from the wrong owner is rejected. "any" lets anyone write it.
    """

    LLM = "llm"
    CODE = "code"
    ENGINE = "engine"
    PLUGIN = "plugin"
    RESOLVER = "resolver"
    DERIVED = "derived"
    ANY = "any"


@dataclass(frozen=True)
class FactorSpec:
    """The rules for one state factor, read from `state.yaml`."""

    # The factor's unique ID.
    id: str
    # What kind of value it holds.
    type: FactorType
    # A display name. If empty, the last part of the ID is used.
    name: str = ""
    # The group it belongs to, such as "outcomes".
    group: str = ""
    description: str = ""
    # How it is allowed to change.
    update_mode: UpdateMode = UpdateMode.DELTA
    # Who is allowed to change it.
    owner: Owner = Owner.LLM
    # (lowest, highest) allowed number. Either end may be None. None means no range.
    range: tuple[Any, Any] | None = None
    # The allowed choices, for an enum factor.
    values: tuple[Any, ...] = ()
    # Whether the state must contain this factor.
    required: bool = True
    # The value to use if none is given.
    default: Any = None
    # If True, numbers outside the range are moved back inside it.
    clamp: bool = True
    # The shape of each item, for a list or record factor.
    element_schema: dict[str, Any] = field(default_factory=dict)
    # Every other key from the YAML.
    metadata: dict[str, Any] = field(default_factory=dict)


# Other names that YAML files use for the standard factor types.
# For example, "categorical" means the same as "enum".
_TYPE_ALIASES = {
    "categorical": "enum",
    "str": "string",
    "dict": "map",
    "object": "map",
    "array": "list",
}


@dataclass(frozen=True)
class StateSchema:
    """Everything read from `state.yaml`, plus any problems found while reading it."""

    # Factor ID -> the rules for that factor.
    factors: dict[str, FactorSpec]
    # Group name -> the group's config.
    groups: dict[str, dict[str, Any]]
    issues: tuple[ValidationIssue, ...] = ()

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StateSchema":
        """Read the schema from a config dict.

        Problems, such as a duplicate factor ID, are recorded in `issues`, not raised.
        """
        issues: list[ValidationIssue] = []
        groups = {
            str(group.get("name")): dict(group)
            for group in raw.get("groups", []) or []
            if isinstance(group, dict) and group.get("name")
        }
        factors: dict[str, FactorSpec] = {}
        for idx, factor in enumerate(raw.get("factors", []) or []):
            if not isinstance(factor, dict):
                issues.append(issue("factor must be a mapping", path=f"factors[{idx}]"))
                continue
            spec = _parse_factor(factor, f"factors[{idx}]", issues)
            if spec is None:
                continue
            if spec.id in factors:
                issues.append(
                    issue(f"duplicate factor id {spec.id!r}", path=f"factors[{idx}]", code="duplicate_factor")
                )
            factors[spec.id] = spec
        return cls(factors=factors, groups=groups, issues=tuple(issues))

    def validate_state(
        self,
        state: Mapping[str, Any],
        *,
        allow_unknown: bool = False,
    ) -> list[ValidationIssue]:
        """Check a whole state against the schema. Returns a list of problems.

        It checks that:
        - every required factor is present (unless it has a default),
        - every value has the right type and is in range, and
        - there are no unknown keys, unless `allow_unknown` is True.

        Problems found while reading the schema itself are included too.
        """
        issues: list[ValidationIssue] = list(self.issues)
        for factor_id, spec in self.factors.items():
            if factor_id not in state:
                if spec.required and spec.default is None:
                    issues.append(issue("missing required factor", path=factor_id, code="missing_factor"))
                continue
            issues.extend(self.validate_value(spec, state[factor_id], path=factor_id))
        if not allow_unknown:
            for key in state:
                if key not in self.factors:
                    issues.append(issue(f"unknown factor {key!r}", path=str(key), code="unknown_factor"))
        return issues

    def validate_value(
        self,
        spec: FactorSpec,
        value: Any,
        *,
        path: str,
    ) -> list[ValidationIssue]:
        """Check one value against its factor's rules. Returns a list of problems.

        The check has two stages:
        1. Is the value the right type? For numbers, is it in range?
           For an enum, is it one of the allowed choices?
        2. Only if stage 1 passed: for a list or record that has an
           `element_schema`, check each item or field inside it.

        If the factor is marked `nullable`, None is always allowed.
        True and False are never accepted as numbers.
        """
        issues: list[ValidationIssue] = []
        if value is None and spec.metadata.get("nullable"):
            return issues
        # Stage 1: type and range.
        if spec.type == FactorType.CONTINUOUS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [issue("expected number", path=path, code="type_error")]
            issues.extend(_range_issues(spec, float(value), path))
        elif spec.type == FactorType.INTEGER:
            if isinstance(value, bool) or not isinstance(value, int):
                return [issue("expected integer", path=path, code="type_error")]
            issues.extend(_range_issues(spec, value, path))
        elif spec.type == FactorType.ENUM:
            if spec.values and value not in spec.values:
                issues.append(issue(f"expected one of {list(spec.values)!r}", path=path, code="enum_error"))
        elif spec.type == FactorType.BOOL and not isinstance(value, bool):
            issues.append(issue("expected bool", path=path, code="type_error"))
        elif spec.type in {FactorType.STRING, FactorType.TEXT} and not isinstance(value, str):
            issues.append(issue("expected string", path=path, code="type_error"))
        elif spec.type == FactorType.RECORD and not isinstance(value, dict):
            issues.append(issue("expected record/dict", path=path, code="type_error"))
        elif spec.type == FactorType.LIST and not isinstance(value, list):
            issues.append(issue("expected list", path=path, code="type_error"))
        elif spec.type == FactorType.MAP and not isinstance(value, dict):
            issues.append(issue("expected map/dict", path=path, code="type_error"))
        if issues:
            return issues
        # Stage 2: the items inside a list, or the fields inside a record.
        if spec.type == FactorType.LIST and spec.element_schema:
            for idx, item in enumerate(value):
                issues.extend(_validate_nested_value(
                    item,
                    _list_element_schema(spec.element_schema),
                    path=f"{path}[{idx}]",
                ))
        elif spec.type == FactorType.RECORD and spec.element_schema:
            issues.extend(_validate_nested_value(
                value,
                _record_schema(spec.element_schema),
                path=path,
            ))
        return issues


def _parse_factor(
    raw: Mapping[str, Any],
    path: str,
    issues: list[ValidationIssue],
) -> FactorSpec | None:
    """Read one factor from `state.yaml`.

    Returns None if the factor has no `id` or `name`.

    Where each setting comes from, when it is not written out:
    - type: "continuous". An unknown type is recorded as a problem, and "text" is used.
    - update mode: guessed from other keys. See `_infer_update_mode`.
    - owner: guessed from the update mode. See `_infer_owner`.
    - display name: the last part of the ID, after the final dot.

    The update mode, owner, and clamp setting may sit inside an `update:` block,
    or at the top level of the factor.
    """
    factor_id = str(raw.get("id") or raw.get("name") or "")
    if not factor_id:
        issues.append(issue("missing id/name", path=path, code="missing_factor_id"))
        return None
    type_name = str(raw.get("type") or "continuous").lower()
    type_name = _TYPE_ALIASES.get(type_name, type_name)
    try:
        factor_type = FactorType(type_name)
    except ValueError:
        issues.append(issue(f"unknown factor type {type_name!r}", path=f"{path}.type"))
        factor_type = FactorType.TEXT

    update = raw.get("update") if isinstance(raw.get("update"), dict) else {}
    mode = _coerce_enum(
        UpdateMode,
        update.get("mode") or _infer_update_mode(raw),
        UpdateMode.DELTA,
        f"{path}.update.mode",
        issues,
    )
    owner = _coerce_enum(
        Owner,
        update.get("owner") or raw.get("owner") or _infer_owner(raw, mode),
        Owner.LLM,
        f"{path}.update.owner",
        issues,
    )
    return FactorSpec(
        id=factor_id,
        name=str(raw.get("name") or factor_id.split(".")[-1]),
        group=str(raw.get("group") or ""),
        description=str(raw.get("description") or ""),
        type=factor_type,
        update_mode=mode,
        owner=owner,
        range=_parse_range(raw.get("range")),
        values=tuple(raw.get("values") or ()),
        required=bool(raw.get("required", True)),
        default=_default_value(raw),
        clamp=bool(update.get("clamp", raw.get("clamp", True))),
        element_schema=dict(raw.get("element_schema") or {}),
        metadata={k: v for k, v in raw.items() if k not in {"id", "name", "type"}},
    )


def _infer_update_mode(raw: Mapping[str, Any]) -> str:
    """Guess how a factor may change, when `state.yaml` does not say.

    The first matching rule wins:
    - `absolute: true`                         -> "absolute"
    - `dynamics: fixed`                        -> "fixed"
    - `dynamics` is engine / engine_controlled / postprocess -> "engine"
    - `dynamics: outcome_resolver`             -> "resolver"
    - type is a list                           -> "replace"
    - type is a dict or map                    -> "merge"
    - anything else                            -> "delta"
    """
    dynamics = raw.get("dynamics")
    if raw.get("absolute"):
        return "absolute"
    if dynamics == "fixed":
        return "fixed"
    if dynamics in {"engine", "engine_controlled", "postprocess"}:
        return "engine"
    if dynamics == "outcome_resolver":
        return "resolver"
    if raw.get("type") == "list":
        return "replace"
    if raw.get("type") in {"dict", "map"}:
        return "merge"
    return "delta"


def _infer_owner(raw: Mapping[str, Any], mode: UpdateMode) -> str:
    """Guess who may change a factor, from its update mode.

    resolver -> "resolver"; engine or fixed -> "engine"; derived -> "derived";
    anything else -> "llm".
    """
    if mode == UpdateMode.RESOLVER:
        return "resolver"
    if mode in {UpdateMode.ENGINE, UpdateMode.FIXED}:
        return "engine"
    if mode == UpdateMode.DERIVED:
        return "derived"
    return "llm"


def _coerce_enum(enum_cls, value: Any, default, path: str, issues: list[ValidationIssue]):
    """Turn text into a member of `enum_cls`. Case does not matter.

    If the text does not match, a problem is recorded and `default` is returned.
    """
    try:
        return enum_cls(str(value).lower())
    except ValueError:
        issues.append(issue(f"unknown value {value!r}", path=path))
        return default


def _parse_range(value: Any) -> tuple[Any, Any] | None:
    """Read a range like `[0, 10]` as `(0, 10)`. Returns None if it is not a list of at least 2 items."""
    return tuple(value[:2]) if isinstance(value, list) and len(value) >= 2 else None


def _default_value(raw: Mapping[str, Any]) -> Any:
    """Find a factor's default value.

    `init: {value: ...}` is used first. If that is missing, `default` is used.
    """
    init = raw.get("init") if isinstance(raw.get("init"), dict) else {}
    return init.get("value", raw.get("default"))


def _range_issues(spec: FactorSpec, value: float, path: str) -> list[ValidationIssue]:
    """Report a problem if the value is below the factor's lowest or above its highest allowed value."""
    if spec.range is None:
        return []
    lo, hi = spec.range
    issues: list[ValidationIssue] = []
    if lo is not None and value < lo:
        issues.append(issue(f"{value!r} below min {lo!r}", path=path, code="range_error"))
    if hi is not None and value > hi:
        issues.append(issue(f"{value!r} above max {hi!r}", path=path, code="range_error"))
    return issues


def _list_element_schema(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a list factor's `element_schema` into one standard form.

    YAML files write it in three ways:
    1. With a `type` key: use it as is.
    2. With a `fields` key: treat each item as a record with those fields.
    3. Neither: treat the whole dict as the list of fields of a record.
    """
    if raw.get("type"):
        return dict(raw)
    if raw.get("fields"):
        return {"type": "record", **dict(raw)}
    return {"type": "record", "fields": dict(raw)}


def _record_schema(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a record factor's `element_schema` into one standard form.

    The same as `_list_element_schema`, except a `type` key is only
    kept as is when it says "record".
    """
    if raw.get("type") == "record":
        return dict(raw)
    if raw.get("fields"):
        return {"type": "record", **dict(raw)}
    return {"type": "record", "fields": dict(raw)}


def _validate_nested_value(
    value: Any,
    raw_spec: Mapping[str, Any] | str,
    *,
    path: str,
) -> list[ValidationIssue]:
    """Check a value that sits inside a list or record factor. Returns a list of problems.

    `raw_spec` may be a dict of rules, or just a type name such as "integer".
    Lists and records are checked all the way down, item by item and field by field.

    Type "any" accepts anything.
    For a record, a field is required if it is marked `required: true`,
    or if it is named in the record's `required_fields` (or `required`) list.
    """
    spec = _coerce_nested_spec(raw_spec)
    type_name = str(spec.get("type") or "any").lower()
    if type_name in _TYPE_ALIASES:
        type_name = _TYPE_ALIASES[type_name]

    issues: list[ValidationIssue] = []
    if value is None and spec.get("nullable"):
        return issues
    if type_name == "any":
        return issues
    if type_name in {"continuous", "float"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [issue("expected number", path=path, code="type_error")]
        issues.extend(_nested_range_issues(value, spec, path))
    elif type_name == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [issue("expected integer", path=path, code="type_error")]
        issues.extend(_nested_range_issues(value, spec, path))
    elif type_name == "enum":
        values = tuple(spec.get("values") or ())
        if values and value not in values:
            issues.append(issue(f"expected one of {list(values)!r}", path=path, code="enum_error"))
    elif type_name == "bool":
        if not isinstance(value, bool):
            issues.append(issue("expected bool", path=path, code="type_error"))
    elif type_name in {"string", "text"}:
        if not isinstance(value, str):
            issues.append(issue("expected string", path=path, code="type_error"))
    elif type_name == "list":
        if not isinstance(value, list):
            return [issue("expected list", path=path, code="type_error")]
        item_spec = spec.get("items") or {"type": spec.get("element_type") or "any"}
        for idx, item in enumerate(value):
            issues.extend(_validate_nested_value(item, item_spec, path=f"{path}[{idx}]"))
    elif type_name in {"record", "map"}:
        if not isinstance(value, dict):
            return [issue("expected record/dict", path=path, code="type_error")]
        if type_name == "record":
            fields = spec.get("fields") or {}
            required = set(spec.get("required_fields") or spec.get("required") or ())
            for field_name, field_spec in fields.items():
                field_spec = _coerce_nested_spec(field_spec)
                if field_spec.get("required"):
                    required.add(field_name)
                if field_name not in value:
                    if field_name in required:
                        issues.append(issue(
                            "missing required field",
                            path=f"{path}.{field_name}",
                            code="missing_field",
                        ))
                    continue
                issues.extend(_validate_nested_value(
                    value[field_name],
                    field_spec,
                    path=f"{path}.{field_name}",
                ))
    else:
        issues.append(issue(f"unknown nested type {type_name!r}", path=path, code="unknown_type"))
    return issues


def _coerce_nested_spec(raw_spec: Mapping[str, Any] | str) -> dict[str, Any]:
    """Turn a short type name, such as "integer", into a rules dict: {"type": "integer"}."""
    if isinstance(raw_spec, Mapping):
        return dict(raw_spec)
    return {"type": str(raw_spec)}


def _nested_range_issues(
    value: int | float,
    spec: Mapping[str, Any],
    path: str,
) -> list[ValidationIssue]:
    """The same as `_range_issues`, but for a value inside a list or record."""
    rng = spec.get("range")
    if not isinstance(rng, list) or len(rng) < 2:
        return []
    lo, hi = rng[:2]
    issues: list[ValidationIssue] = []
    if lo is not None and value < lo:
        issues.append(issue(f"{value!r} below min {lo!r}", path=path, code="range_error"))
    if hi is not None and value > hi:
        issues.append(issue(f"{value!r} above max {hi!r}", path=path, code="range_error"))
    return issues


# Groups that are always hidden from agents, even if `state.yaml` says nothing.
DEFAULT_HIDDEN_GROUPS = frozenset({"outcomes"})
# Visibility values that mean "hide this group": False, "hidden", or "omit".
HIDDEN_SENTINELS = {False, "hidden", "omit"}


def get_hidden_groups(state_cfg: Dict[str, Any], audience: str = "llm_agents") -> set[str]:
    """Return the names of the factor groups this audience may not see.

    - For agents (`llm_agents`), the `outcomes` group is always hidden.
    - Any group whose `visibility` marks this audience as hidden is added.
    """
    hidden = set(DEFAULT_HIDDEN_GROUPS if audience == "llm_agents" else ())
    for group in state_cfg.get("groups", []):
        visibility = group.get("visibility", {})
        if not isinstance(visibility, dict):
            continue
        if visibility.get(audience) in HIDDEN_SENTINELS:
            name = group.get("name")
            if name:
                hidden.add(name)
    return hidden


def get_hidden_factor_names(state_cfg: Dict[str, Any], audience: str = "llm_agents") -> set[str]:
    """Return the names of factors this audience may not see.

    A factor is hidden when its group is hidden.
    """
    hidden_groups = get_hidden_groups(state_cfg, audience=audience)
    return {
        factor["name"]
        for factor in state_cfg.get("factors", [])
        if factor.get("name") and factor.get("group") in hidden_groups
    }


def filter_state_for_audience(
    state: Dict[str, Any],
    state_cfg: Dict[str, Any],
    audience: str = "llm_agents",
) -> Dict[str, Any]:
    """Return a copy of `state` with the hidden factors removed.

    For agents (`llm_agents`), it also removes keys that start with `_`.
    Those keys are the engine's own bookkeeping, such as `_leave_uses_count`.
    Engine code that needs them reads `env.state` directly.

    The copy is shallow: nested lists and dicts are shared with `state`, not copied.
    """
    hidden = get_hidden_factor_names(state_cfg, audience=audience)
    drop_private = audience == "llm_agents"
    if not hidden and not drop_private:
        return dict(state)
    return {
        name: value for name, value in state.items()
        if name not in hidden and not (drop_private and str(name).startswith("_"))
    }


__all__ = [
    "get_hidden_groups", "get_hidden_factor_names", "filter_state_for_audience",
]


# ── Rules applied after each step: clip, ratchet, fixed ─────────────────────
#
# These run once the new state has been worked out (from plugins'
# finalize_transition_state): numbers are clipped to their ranges, factors marked
# `ratchet` never go down, and factors marked `dynamics: fixed` never change.

def _finite_number(value: Any) -> bool:
    """True if `value` is a real, finite number.

    True and False do not count. Neither do NaN ("not a number") or infinity.
    """
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def clamp_number(value: Any, lo: float, hi: float, fallback: Any = None) -> Any:
    """Move a number inside the range `lo` to `hi`.

    - A number below `lo` becomes `lo`. A number above `hi` becomes `hi`.
    - Infinity and minus infinity become `hi` and `lo`.
    - Anything that is not a number is returned unchanged.

    NaN ("not a number") needs special care.
    The usual clamp, `max(lo, min(hi, nan))`, gives `hi`.
    That would quietly turn a broken value into the factor's best value.
    So NaN is replaced instead:
    - by `fallback`, if `fallback` is a finite number,
    - otherwise by `lo`.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if math.isnan(float(value)):
        value = fallback if _finite_number(fallback) else lo
    return max(lo, min(hi, value))


def clip_state(
    state: Dict[str, Any],
    state_cfg: Dict[str, Any],
    old_state: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Keep numeric factors inside their allowed ranges.

    Which factors are clipped:
    - "continuous" factors. If no `range` is given, the range is 0 to 1.
    - "integer" factors that have a `range`.
    - "dict" factors: each number in the dict is clipped to `value_range`
      (0 to 1 if not given). Values that are not numbers are dropped from the dict.

    If a value is NaN, it is replaced by its value in `old_state`, the state before this step.
    If there is no old value, the low end of the range is used.

    Returns a new dict. The input `state` is not changed.
    """
    meta = {
        factor["name"]: factor
        for factor in _all_factors(state_cfg)
        if factor.get("name")
    }
    old_state = old_state or {}
    result = dict(state)
    for name, info in meta.items():
        if name not in result:
            continue
        ftype = info.get("type")
        if (ftype == "continuous" or (ftype == "integer" and "range" in info)) \
                and isinstance(result[name], (int, float)) \
                and not isinstance(result[name], bool):
            lo, hi = info.get("range", [0.0, 1.0])
            result[name] = clamp_number(result[name], lo, hi, old_state.get(name))
        elif ftype == "dict" and isinstance(result[name], dict):
            lo, hi = info.get("value_range", [0.0, 1.0])
            old_map = old_state.get(name) if isinstance(old_state.get(name), dict) else {}
            result[name] = {
                key: clamp_number(value, lo, hi, old_map.get(key))
                for key, value in result[name].items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    return result


def enforce_ratchet(
    old: Dict[str, Any],
    new: Dict[str, Any],
    state_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Make sure factors marked `ratchet` never go down.

    A ratchet factor can be marked in `outcomes` or in `factors`.

    - For a number: the new value is the larger of the old and new values.
    - For a dict of numbers: the same rule is used for each key.
      A key that was not in the old dict is compared against 0.

    Returns a new dict. The inputs are not changed.
    """
    ratcheted = {
        outcome["name"]
        for outcome in state_cfg.get("outcomes", [])
        if outcome.get("ratchet")
    }
    ratcheted.update(
        factor["name"] for factor in _all_factors(state_cfg) if factor.get("ratchet")
    )

    result = dict(new)
    for name in ratcheted:
        if name not in old or name not in result:
            continue
        if isinstance(result[name], (int, float)):
            result[name] = max(old[name], result[name])
        elif isinstance(result[name], dict) and isinstance(old[name], dict):
            result[name] = {
                key: max(old[name].get(key, 0), value)
                for key, value in result[name].items()
            }
    return result


def enforce_fixed(
    old: Dict[str, Any],
    new: Dict[str, Any],
    state_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Undo any change to a factor marked `dynamics: fixed`.

    Each such factor is set back to its value in `old`.
    Returns a new dict. The inputs are not changed.
    """
    result = dict(new)
    for factor in _all_factors(state_cfg):
        if factor.get("dynamics") == "fixed" and factor["name"] in old:
            result[factor["name"]] = old[factor["name"]]
    return result


def apply_yaml_state_constraints(
    old_state: Dict[str, Any],
    new_state: Dict[str, Any],
    state_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all three rules from `state.yaml`, in order: clip, then ratchet, then fixed."""
    state = clip_state(new_state, state_cfg, old_state)
    state = enforce_ratchet(old_state, state, state_cfg)
    return enforce_fixed(old_state, state, state_cfg)


def _all_factors(state_cfg: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Every factor listed under `factors` in the state config. Entries that are not dicts are skipped."""
    return (
        factor
        for factor in state_cfg.get("factors", []) or []
        if isinstance(factor, dict)
    )
