"""Check an agent's action against the environment's `action.yaml`.

This file works for any environment.
It only uses what `action.yaml` declares:
- the type and range of each parameter,
- budgets, such as "at most 100 hours per week",
- when each action is available,
- which actions block each other, and
- the arguments of structural actions.

Words used below:
- "Parameter": one thing the agent can set, such as hours of sleep.
- "Structural action": a one-off choice, such as `drop_out`.
- "Slot": the place in the action where structural actions are listed,
  such as `structural_actions`.

Rules that apply to only one environment live next to that environment's `action.yaml`.

Optional hooks in `action.yaml`.
Each hook is written as "module:function". In action.yaml the module is relative
to the environment folder; the loader turns it into a full name before this code runs.
- `pre_validation_extensions`: run before the checks, as `fn(action, step, state)`.
  They may change the action in place. For example, to rename arguments.
- `validation_extensions`: run after the checks, as
  `fn(action, step, state, active_structural, errors, validation_context=...)`.
  They add messages to `errors`.

Budgets and structural actions:
A budget with `structural_contributes_to_budget: true` also counts the hours
of structural actions. Those hours cover the whole step, so they are divided
by `step_weeks` to get hours per week.

Soft rules in `global_constraints` only add warnings. They never cause an error.

The main entry point is `validate_action`, at the bottom of this file.
"""

from __future__ import annotations

import importlib
import logging
import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── Structural actions ─────────────────────────────────────────────
#
# These helpers read one-off choices out of an action.
# They work with no action schema. When a schema (`cfg`) is given,
# they use it to find every structural group.

LEGACY_STRUCTURAL_KEY = "structural"
CANONICAL_STRUCTURAL_KEY = "structural_actions"


def structural_hours(args: Any, hour_args: tuple[str, ...]) -> Any:
    """Return the hours given in a structural action's args, or None if there are none.

    `hour_args` is a list of argument names that all mean "hours".
    The main name comes first. The list comes from `structural_hour_args.names` in `action.yaml`.

    The first name that has a value wins.
    The validator allows only one of these names per action.
    Why: then the budget check, validation, and the step itself all see the same number.
    """
    if not isinstance(args, dict):
        return None
    for key in hour_args:
        if args.get(key) is not None:
            return args[key]
    return None


def parse_structural_item(
    item: Any,
    *,
    hour_args: tuple[str, ...] = (),
) -> tuple[str | None, dict]:
    """Split one structural action item into `(name, args)`.

    Accepted shapes:
    - `"drop_out"` gives `("drop_out", {})`.
    - `{"name": "drop_out", "args": {...}}`.
    - `{"name": "drop_out", "reason": "..."}`: the args sit beside the name.
    - If there is no `name` key: the name is read from `action`, then from `type`.

    When args sit beside the name, only the key that held the name is removed.
    So a real argument that happens to be called `type` or `action` is kept.

    If `hour_args` is given, and the main hours name (`hour_args[0]`) is missing,
    it is filled in from any of the other hours names.

    Returns `(None, {})` if no name is found.
    """
    if isinstance(item, str):
        return item, {}
    if not isinstance(item, dict):
        return None, {}

    name_key = None
    if "name" in item:
        name_key = "name"
    else:
        for key in ("action", "type"):
            if item.get(key):
                name_key = key
                break
    if name_key is None or not item.get(name_key):
        return None, {}
    name = item[name_key]

    raw_args = item.get("args") if "args" in item else {
        k: v for k, v in item.items() if k != name_key
    }
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    if hour_args and hour_args[0] not in args:
        hours = structural_hours(args, hour_args)
        if hours is not None:
            args[hour_args[0]] = hours
    return str(name), args


def structural_slots(cfg: Any | None = None) -> list[tuple[str, str, tuple[str, ...]]]:
    """List the keys where each structural group's actions may sit in an action.

    Returns one `(group, main key, accepted keys)` tuple per group.
    - The `structural` group: main key `structural_actions`. It also accepts `structural`.
    - Any other group `G`, such as `commands`: main key `G`. It also accepts `G_actions`.

    Which groups are listed:
    - With `cfg`: every group in `action.yaml` that has at least one structural action,
      in the order they are declared.
    - Without `cfg`: only the `structural` group.
    """
    groups: list[str] = []
    if cfg is not None and hasattr(cfg, "params_by_group"):
        for group_name, specs in cfg.params_by_group.items():
            if any(p.type == "structural" for p in specs):
                groups.append(group_name)
    else:
        groups = [LEGACY_STRUCTURAL_KEY]
    out: list[tuple[str, str, tuple[str, ...]]] = []
    for group in groups:
        if group == LEGACY_STRUCTURAL_KEY:
            out.append((group, CANONICAL_STRUCTURAL_KEY, (CANONICAL_STRUCTURAL_KEY, LEGACY_STRUCTURAL_KEY)))
        else:
            out.append((group, group, (group, group + "_actions")))
    return out


def _is_empty_slot(value: Any) -> bool:
    """Return True if a slot holds nothing: None, an empty list, or an empty dict."""
    return value is None or value == [] or value == {}


def _canonical_item(item: Any, *, flat_to_args: bool) -> Any:
    """Rewrite one item in the standard shape, `{"name": ..., "args": {...}}`, where possible.

    - A bare name (text) is always rewritten.
    - A dict is rewritten only when `flat_to_args` is True,
      and only if it is missing `name` or `args`.
    - Anything else is returned unchanged.
    """
    if isinstance(item, str):
        return {"name": item, "args": {}}
    if flat_to_args and isinstance(item, dict) and ("args" not in item or "name" not in item):
        # Environment rules and effects only read the {"name", "args"} shape.
        name, args = parse_structural_item(item)
        if name:
            return {"name": name, "args": args}
    return item


def canonicalize_structural_slots(action: Any, cfg: Any | None = None) -> list[str]:
    """Move each group's structural actions to its main key. Changes `action` in place.

    Why: then validation and the step itself both read the same key.

    For each group:
    1. If two of its accepted keys both hold actions, record an error and skip the group.
    2. Otherwise, remove every accepted key, and put the actions under the main key.
    3. Clean up the actions:
       - Bare names become `{"name": item, "args": {}}`.
       - In the `structural_actions` slot only: a dict slot becomes a list
         (see `structural_dict_to_list`), and items with args beside the name
         get their args moved under "args".
    4. An empty slot is kept only if it was already under the main key.

    Returns the list of errors. It is empty when nothing is wrong.
    """
    errors: list[str] = []
    if not isinstance(action, dict):
        return errors
    for _group, canonical, keys in structural_slots(cfg):
        present = [key for key in keys if key in action]
        if not present:
            continue
        non_empty = [key for key in present if not _is_empty_slot(action[key])]
        if len(non_empty) > 1:
            errors.append(
                f"Action contains structural actions under both {non_empty[0]!r} and "
                f"{non_empty[1]!r}; put every structural action in {canonical!r} only."
            )
            continue
        source = non_empty[0] if non_empty else present[0]
        value = action[source]
        for key in present:
            action.pop(key, None)
        if canonical == CANONICAL_STRUCTURAL_KEY and isinstance(value, dict):
            value = structural_dict_to_list(value)
        if isinstance(value, list):
            # The code that carries out actions only handles dict items.
            # In the `structural_actions` slot, args that sit beside the name
            # are also moved under "args", so environment code sees one shape.
            value = [
                _canonical_item(v, flat_to_args=canonical == CANONICAL_STRUCTURAL_KEY)
                for v in value
            ]
        if not _is_empty_slot(value) or source == canonical:
            action[canonical] = value
    return errors


def structural_dict_to_list(slot: dict[str, Any]) -> list[Any]:
    """Turn a dict slot into a list of `{"name", "args"}` items.

    Example: `{"drop_out": {}}` becomes `[{"name": "drop_out", "args": {}}]`.

    How each value is handled:
    - A list: one item per element. Each element becomes that item's args.
    - True: one item with empty args.
    - None, False, "" and []: "not chosen". Dropped.
    - Anything else: kept as the item's args, even if it is not a dict.
      Why: then validation can see it and report it as wrong.
    """
    items: list[Any] = []
    for name, val in slot.items():
        if val is None or val is False or val == "" or val == []:
            continue
        if val is True:
            items.append({"name": name, "args": {}})
        elif isinstance(val, list):
            items.extend({"name": name, "args": v} for v in val)
        else:
            items.append({"name": name, "args": val})
    return items


def iter_structural_slot_values(
    action: dict[str, Any],
    cfg: Any | None = None,
) -> list[tuple[str, str, Any]]:
    """Return `(group, key, value)` for each structural slot that holds something.

    For each group, the accepted keys are tried in order, main key first.
    The first one that is not empty is used. A group with only empty slots is left out.
    """
    out: list[tuple[str, str, Any]] = []
    if not isinstance(action, dict):
        return out
    for group, _canonical, keys in structural_slots(cfg):
        for key in keys:
            if not _is_empty_slot(action.get(key)):
                out.append((group, key, action[key]))
                break
    return out


def extract_structural_actions_list(
    action: dict[str, Any],
    cfg: Any | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return every structural action in the action, as a list of `(name, args)` pairs.

    The order is kept, and repeats are kept.
    - With `cfg` (a parsed `ActionConfig`): every structural group in `action.yaml`
      is read, in the order the groups are declared.
    - Without `cfg`: only `structural_actions` (or the older `structural`) is read.
    """
    result: list[tuple[str, dict[str, Any]]] = []
    for _group, _key, structural in iter_structural_slot_values(action, cfg):
        result.extend(_structural_slot_items(structural))
    return result


def _structural_slot_items(structural: Any) -> list[tuple[str, dict[str, Any]]]:
    """Return `(name, args)` pairs from one slot's value.

    - A dict slot `{name: value}`:
        - A dict value is used as the args.
        - None, "", [], {} and False mean "not chosen", and are skipped.
        - Any other value is kept as `{"_selection_value": value}`.
    - A list slot: each item is read with `parse_structural_item`.
      Items with no name are skipped.

    Watch out: the "not chosen" check uses `==`. In Python, 0 == False,
    so a plain value of 0 (or 0.0) is also skipped as "not chosen".
    """
    result: list[tuple[str, dict[str, Any]]] = []
    if isinstance(structural, dict):
        for name, val in structural.items():
            if isinstance(val, dict):
                result.append((name, val))
            elif val in (None, "", [], {}, False):
                continue  # not chosen
            else:
                # A plain value, such as `set_tank_stance: "soft_tank"`, in a
                # group that also holds structural actions. Keep it under a
                # marker key, so the code that prints actions as text can still show it.
                result.append((str(name), {"_selection_value": val}))
    elif isinstance(structural, list):
        for item in structural:
            name, args = parse_structural_item(item)
            if name:
                result.append((name, args))
    return result


def extract_structural_actions(
    action: dict[str, Any],
    cfg: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the structural actions as a `{name: args}` dict.

    If a name appears more than once, the last one wins.
    Use `extract_structural_actions_list` if you need every repeat.
    """
    return {name: args for name, args in extract_structural_actions_list(action, cfg)}


def normalize_action_config(raw: dict) -> dict:
    """Return a copy of `action.yaml` with every parameter in one flat `parameters` list.

    `action.yaml` may declare parameters in two places:
    the top-level `parameters` list, or inside `groups` (and their `categories`).
    The rest of this file only reads the flat list, so this function builds it.

    Steps:
    1. Copy each parameter from `groups` into `parameters`, tagged with its group name.
       A parameter that is already there (same name and group) is not copied twice.
    2. Make sure every parameter has both `parameter_group` and `group` set.
    3. Each "resource_allocation" group with a `budget` becomes an entry in `budgets`.

    The input is not changed.
    """
    cfg = deepcopy(raw)
    # Step 1: copy parameters out of groups.
    params = list(cfg.get("parameters") or [])
    seen = {
        (param.get("name"), param.get("parameter_group") or param.get("group"))
        for param in params if isinstance(param, dict)
    }
    for group in cfg.get("groups") or []:
        if not isinstance(group, dict) or not group.get("name"):
            continue
        group_name = str(group["name"])
        declared = list(group.get("parameters") or [])
        for category in group.get("categories") or []:
            if isinstance(category, dict):
                declared.extend(category.get("actions") or category.get("parameters") or [])
        for param in declared:
            if not isinstance(param, dict):
                continue
            key = (param.get("name"), param.get("parameter_group") or param.get("group") or group_name)
            if key not in seen:
                params.append({**param, "group": key[1]})
                seen.add(key)

    # Step 2: set both group keys on every parameter.
    for param in params:
        group_name = param.get("parameter_group") or param.get("group")
        if group_name:
            param["parameter_group"] = group_name
            param.setdefault("group", group_name)
    cfg["parameters"] = params

    # Step 3: turn group budgets into `budgets` entries.
    budgets = list(cfg.get("budgets") or [])
    budget_names = {budget.get("name") for budget in budgets}
    for group in cfg.get("groups") or []:
        if not isinstance(group, dict):
            continue
        budget = group.get("budget")
        if group.get("kind") != "resource_allocation" or not isinstance(budget, dict):
            continue
        name = str(group["name"])
        if name not in budget_names:
            budgets.append({
                "name": name,
                "applies_to": name,
                "hard": budget.get("hard", True),
                **budget,
            })
            budget_names.add(name)
    if budgets:
        cfg["budgets"] = budgets
    return cfg


# ── Conditions ─────────────────────────────────────────────────────

# The comparisons a condition may use.
_OPS = {
    ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
    "!=": lambda a, b: a != b, "==": lambda a, b: a == b,
    ">":  lambda a, b: a > b,  "<":  lambda a, b: a < b,
}

# Matches a condition like "gpa >= 3.5": a name, a comparison, then a value.
_COND_RE = re.compile(r"^(\w+)\s*(==|!=|>=|<=|>|<)\s*(.+)$")


def _eval_condition(condition: str, ctx: dict) -> bool:
    """Check a condition like `"gpa >= 3.5"`, using the values in `ctx`.

    - It compares as numbers when both sides are numbers.
    - Otherwise it compares as text. Quotes around the value are removed first.

    It returns True (the condition passes) in three cases:
    - the condition is not text (for example, a dict of conditions per type),
    - the condition cannot be read, or
    - the name is missing from `ctx`, or its value is None.

    Watch out: because a missing name passes, a typo in a condition's name
    makes the condition always pass, with no error.
    """
    if not isinstance(condition, str):
        return True
    m = _COND_RE.match(condition.strip())
    if not m:
        return True
    key, op, raw = m.group(1), m.group(2), m.group(3).strip().strip("'\"")
    val = ctx.get(key)
    if val is None:
        return True
    try:
        return _OPS[op](float(val), float(raw))
    except (ValueError, TypeError):
        logger.debug("_eval_condition: non-numeric comparison for '%s' %s '%s'; falling back to string", key, op, raw)
        return _OPS.get(op, lambda a, b: True)(str(val), raw)


# ── Data classes ───────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """The result of checking one action."""

    # True if there are no errors.
    valid: bool
    # Problems that make the action invalid.
    errors: list[str] = field(default_factory=list)
    # Problems that are reported but do not make the action invalid.
    warnings: list[str] = field(default_factory=list)
    # The cleaned-up action, with defaults filled in.
    # None if defaults were not requested, or the action was not a dict.
    coerced_action: dict | None = None

    def __bool__(self) -> bool:
        """Return True when there are no errors."""
        return self.valid


@dataclass
class ParameterSpec:
    """One parameter from `action.yaml`, in a form that is easy to check.

    The first group of fields is copied straight from the YAML.
    The second group is worked out from `availability` and `constraints`.
    """

    # --- Copied from the YAML ---
    name: str
    parameter_group: str
    # One of: continuous, integer, enum, bool, structural, parameterized, parameterized_list.
    type: str
    # When the parameter may be used. "always", or a dict of rules.
    availability: Any = "always"
    # (lowest, highest) allowed value.
    range: tuple | None = None
    # The allowed choices, for an enum.
    values: list | None = None
    default: Any = None
    unit: str = ""
    constraints: dict | None = None
    # The parameter's own arguments, if it takes any.
    arguments: list[dict] | None = None

    # --- Worked out from `availability` ---
    # The steps where it may be used. None means every step.
    available_steps: set[int] | None = None
    # Structural actions that block it when they are active.
    unless_structural: list[str] = field(default_factory=list)
    # A condition the state must meet, such as "gpa >= 3.5".
    when_condition: str | None = None
    # State values that must match exactly.
    requires_state: dict[str, Any] = field(default_factory=dict)

    # --- Worked out from `constraints` ---
    # Parameters this one turns off when it is active.
    disables: list[str] = field(default_factory=list)
    # If set: when active, turn off every parameter except these.
    disables_all_except: list[str] | None = None
    # Like `disables_all_except`, but only when a condition is met.
    disables_all_except_if: dict[str, Any] | None = None
    # Parameters that cannot be used in the same action as this one.
    exclusive_with: list[str] = field(default_factory=list)

    # Arguments whose values are copied into the state (from `sets_state_from_arg`).
    state_bound_args: frozenset[str] = frozenset()


@dataclass(frozen=True)
class BudgetSpec:
    """One budget: a cap on the total of a group's values.

    For example, "time_allocation must add up to at most 100 hours".
    """

    # The cap. If None, the cap is read from the state, using `limit_factor`.
    limit: float | None
    # The name of the parameter group whose values are added up.
    applies_to: str
    # True: going over is an error. False: going over is only a warning.
    hard: bool = True
    # If True, structural actions' hours also count toward this budget.
    structural_contributes_to_budget: bool = False
    # The name of a state factor that holds the cap, used when `limit` is None.
    limit_factor: str | None = None


# ── ActionConfig ───────────────────────────────────────────────────

class ActionConfig:
    """`action.yaml`, read into lookup tables that the validator uses."""

    def __init__(self, raw: dict) -> None:
        """Read parameters, budgets, soft rules, and hooks from a loaded `action.yaml` dict.

        The tables built here:
        - `budgets`: budget name -> `BudgetSpec`.
        - `params`: parameter name -> `ParameterSpec`.
        - `params_by_group`: group name -> its parameters.
        - `soft_constraints`: the `global_constraints` that are not "hard".
        - `validation_extensions` and `pre_validation_extensions`: hook names.
        - `structural_hour_args` and `structural_hours_note`: see below.
        """
        raw = normalize_action_config(raw)

        self.budgets: dict[str, BudgetSpec] = {
            b["name"]: BudgetSpec(
                limit=b.get("limit"),
                applies_to=b["applies_to"],
                hard=b.get("hard", True),
                structural_contributes_to_budget=bool(b.get("structural_contributes_to_budget", False)),
                limit_factor=b.get("limit_factor"),
            )
            for b in raw.get("budgets") or []
        }

        self.params: dict[str, ParameterSpec] = {}
        self.params_by_group: dict[str, list[ParameterSpec]] = {}
        for p in raw.get("parameters") or []:
            spec = self._parse_param(p)
            self.params[spec.name] = spec
            self.params_by_group.setdefault(spec.parameter_group, []).append(spec)

        # Reject actions with keys action.yaml does not declare (default), or drop those keys and
        # go on, as the engine Startup was evaluated with did (`reject_unknown_action_keys: false`).
        self.reject_unknown_keys = bool(raw.get("reject_unknown_action_keys", True))

        self.soft_constraints = [
            gc for gc in (raw.get("global_constraints") or [])
            if gc.get("enforcement") != "hard"
        ]

        # A hook list may be written as one string or as a list of strings.
        exts = raw.get("validation_extensions") or []
        if isinstance(exts, str):
            exts = [exts]
        self.validation_extensions: list[str] = [str(x).strip() for x in exts if str(x).strip()]

        pre = raw.get("pre_validation_extensions") or []
        if isinstance(pre, str):
            pre = [pre]
        self.pre_validation_extensions: list[str] = [str(x).strip() for x in pre if str(x).strip()]

        # Different names for a structural action's hours that all mean the same thing.
        # The main name comes first. One action may use only one of them.
        # `over_budget_note` is extra text added to the "over budget" error.
        hours_cfg = raw.get("structural_hour_args") or {}
        self.structural_hour_args: tuple[str, ...] = tuple(
            str(n) for n in hours_cfg.get("names") or []
        )
        self.structural_hours_note: str = str(hours_cfg.get("over_budget_note") or "")

    @staticmethod
    def _parse_param(p: dict) -> ParameterSpec:
        """Turn one parameter dict from `action.yaml` into a `ParameterSpec`.

        - The type "trigger" is treated as "structural".
        - The group comes from `parameter_group`, or from `group`.
        - If `availability` is a dict, its rules are read into the "worked out" fields.
        - The `constraints` dict is read into the "worked out" fields too.
        """
        ptype = p.get("type", "")
        if ptype == "trigger":
            ptype = "structural"
        spec = ParameterSpec(
            name=p["name"], parameter_group=p.get("parameter_group") or p["group"], type=ptype,
            availability=p.get("availability", "always"),
            range=tuple(p["range"]) if "range" in p else None,
            values=p.get("values"), default=p.get("default"), unit=p.get("unit", ""),
            constraints=p.get("constraints"),
            arguments=p.get("arguments"),
        )
        avail = spec.availability
        if isinstance(avail, dict):
            if "steps" in avail:
                steps_val = avail["steps"]
                if isinstance(steps_val, dict):
                    # Steps given per type. For example: {phd: [1, 5], md: [4, 8]}.
                    # Combine all of them, so the action is allowed at every step
                    # that is valid for any type.
                    all_steps: set[int] = set()
                    for type_steps in steps_val.values():
                        if isinstance(type_steps, list):
                            all_steps.update(int(s) for s in type_steps)
                    spec.available_steps = all_steps if all_steps else None
                else:
                    spec.available_steps = set(steps_val)
            else:
                spec.available_steps = None
            spec.unless_structural = avail.get("unless", [])
            # This may be a dict of conditions per type.
            # `_eval_condition` always lets a dict pass.
            spec.when_condition = avail.get("when")
            spec.requires_state = avail.get("requires_state") or {}
        c = spec.constraints or {}
        spec.disables = c.get("disables", [])
        spec.disables_all_except = c.get("disables_all_except")
        spec.disables_all_except_if = c.get("disables_all_except_if")
        spec.exclusive_with = c.get("exclusive_with", [])
        bound = p.get("sets_state_from_arg")
        if isinstance(bound, dict):
            spec.state_bound_args = frozenset(str(v) for v in bound.values())
        return spec

    @classmethod
    def from_dict(cls, raw: dict) -> "ActionConfig":
        """Build an `ActionConfig` from a loaded `action.yaml` dict."""
        return cls(raw)

    def get_param(self, name: str) -> ParameterSpec | None:
        """Return the parameter with this name, or None if there is none."""
        return self.params.get(name)


# ── Helpers ────────────────────────────────────────────────────────

def _invoke_pre_validation_extensions(
    specs: list[str],
    coerced: dict,
    step: int,
    state: dict,
    errors: list[str],
) -> None:
    """Run each `pre_validation_extensions` hook as `fn(coerced, step, state)`.

    - Hooks may change `coerced` in place.
    - A hook name without a ":" adds an error.
    - A hook that cannot be imported adds an error.
    Errors raised inside a hook are not caught.
    """
    for spec in specs:
        if ":" not in spec:
            errors.append(
                f"pre_validation_extensions: invalid entry {spec!r} (expected 'module.path:callable')"
            )
            continue
        mod_path, _, attr = spec.partition(":")
        mod_path, attr = mod_path.strip(), attr.strip()
        try:
            mod = importlib.import_module(mod_path)
            fn = getattr(mod, attr)
        except (ImportError, AttributeError) as e:
            errors.append(f"pre_validation_extensions: cannot load {spec!r}: {e}")
            continue
        fn(coerced, step, state)


def _invoke_validation_extensions(
    specs: list[str],
    coerced: dict,
    step: int,
    state: dict,
    active_structural: dict[str, dict],
    errors: list[str],
    validation_context: dict | None = None,
) -> None:
    """Run each `validation_extensions` hook. Hooks add their messages to `errors`.

    Each hook is first called with `validation_context=`.
    If that raises a TypeError, it is called again without it.
    Why: older hooks do not accept `validation_context`.

    Watch out: a TypeError raised for any other reason inside a hook
    also causes a second call. If the first call already added errors,
    they may be added twice.

    A hook name without a ":", or a hook that cannot be imported, adds an error.
    """
    ctx = validation_context if validation_context is not None else {}
    for spec in specs:
        if ":" not in spec:
            errors.append(
                f"validation_extensions: invalid entry {spec!r} (expected 'module.path:callable')"
            )
            continue
        mod_path, _, attr = spec.partition(":")
        mod_path, attr = mod_path.strip(), attr.strip()
        try:
            mod = importlib.import_module(mod_path)
            fn = getattr(mod, attr)
        except (ImportError, AttributeError) as e:
            errors.append(f"validation_extensions: cannot load {spec!r}: {e}")
            continue
        try:
            fn(
                coerced,
                step,
                state,
                active_structural,
                errors,
                validation_context=ctx,
            )
        except TypeError:
            fn(coerced, step, state, active_structural, errors)


def _arg_present(adef: dict, args: dict) -> bool:
    """True if the argument is given, under its own name or one of its aliases.

    A value of None counts as not given.
    """
    names = [adef.get("name")] + list(adef.get("aliases") or [])
    return any(args.get(str(n)) is not None for n in names if n)


def _arg_is_required(adef: dict, args: dict) -> bool:
    """True if this argument must be given, based on the other arguments.

    An argument is required when:
    - it is marked `required: true`, or
    - it has a `required_if` condition, such as "role == founder",
      and that condition passes on the other arguments.

    A `required_if` condition only counts when the argument it names is present.
    For example, "role == founder" does nothing when `role` is not given.
    Why: a missing `role` is reported on its own. Without this rule,
    `_eval_condition` would treat the missing name as passing, and report
    this argument as missing too.

    A `required_if` condition that cannot be read makes the argument required.
    """
    if adef.get("required"):
        return True
    condition = adef.get("required_if")
    if not condition:
        return False
    m = _COND_RE.match(str(condition).strip())
    if not m:
        return True
    if args.get(m.group(1)) is None:
        return False
    return _eval_condition(str(condition), args)


def _finite(value: Any) -> bool:
    """Return True if the number is finite: not infinity, and not NaN ("not a number").

    A whole number too big to turn into a float counts as not finite.
    """
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_range(name: str, value: Any, rng: tuple | None) -> list[str]:
    """Return one error if `value` is outside the range `(lo, hi)`. Otherwise return [].

    Either end may be None, meaning no limit on that side.
    Example error: "'sleep' = 2 below min 35".
    """
    if rng is None:
        return []
    lo, hi = rng
    if lo is not None and value < lo:
        return [f"'{name}' = {value} below min {lo}"]
    if hi is not None and value > hi:
        return [f"'{name}' = {value} above max {hi}"]
    return []


# The longest text argument allowed when `action.yaml` sets no `max_length`.
DEFAULT_STRING_MAX_LENGTH = 500

# The start of the warning given when a free-text argument is cut short.
TRUNCATION_WARNING_PREFIX = "[truncated]"

# Matches argument names that hold IDs, not free text.
# For example: `position_id`, `ids`, `key`, `slug`.
_IDENTIFIER_ARG_RE = re.compile(r"(^|_)(id|ids|uuid|key|slug)$")


def _truncatable_max_length(adef: Any, state_bound: frozenset[str]) -> int | None:
    """Return the length limit of a free-text argument that may be cut short.

    Cutting is only safe for notes and descriptions.
    Cutting an ID or a choice would change its meaning.

    So it returns the limit only when the argument:
    - is `type: string` with `max_length` set to a number above 0,
    - has no `values` or `enum` (it is not a fixed choice),
    - does not have an ID-style name, such as `position_id`,
    - is not copied into the state by `sets_state_from_arg`, and
    - does not set `truncate: false`.

    Otherwise it returns None. Then an over-long value stays an error.
    """
    if not isinstance(adef, dict) or adef.get("type") != "string":
        return None
    if adef.get("values") or adef.get("enum") or adef.get("truncate") is False:
        return None
    if adef.get("max_length") is None:
        return None
    name = str(adef.get("name") or "")
    if not name or _IDENTIFIER_ARG_RE.search(name) or name in state_bound:
        return None
    try:
        limit = int(adef["max_length"])
    except (TypeError, ValueError):
        return None
    return limit if limit > 0 else None


def _truncate_container(
    label: str, container: Any, spec: "ParameterSpec", skip: set[str] | None = None,
) -> list[str]:
    """Cut one action's over-long free-text arguments down to size, in place.

    - Both the argument's name and its aliases are checked.
    - Keys in `skip` are left alone.
    - Returns one warning per cut.

    Example warning:
    "[truncated] 'apply.note' was 812 characters; truncated to its max_length of 500".
    """
    if not isinstance(container, dict):
        return []
    warnings = []
    for adef in spec.arguments or []:
        limit = _truncatable_max_length(adef, spec.state_bound_args)
        if limit is None:
            continue
        keys = [str(adef["name"])] + [str(a) for a in adef.get("aliases") or []]
        for key in keys:
            if skip and key in skip:
                continue
            value = container.get(key)
            if isinstance(value, str) and len(value) > limit:
                container[key] = value[:limit]
                warnings.append(
                    f"{TRUNCATION_WARNING_PREFIX} '{label}.{key}' was {len(value)} "
                    f"characters; truncated to its max_length of {limit}"
                )
    return warnings


def truncate_overlong_descriptive_strings(action: Any, config: Any) -> list[str]:
    """Cut over-long free-text arguments in `action` down to their `max_length`.

    Why: one long note should not get the whole action rejected.

    - It changes `action` in place, and returns one warning per cut.
    - `config` may be an `ActionConfig`, or a loaded `action.yaml` dict.
    - It covers the arguments of structural actions,
      and of "parameterized" and "parameterized_list" activities.
    - It only touches arguments that `_truncatable_max_length` allows.
    """
    if not isinstance(action, dict):
        return []
    cfg = config if isinstance(config, ActionConfig) else ActionConfig.from_dict(config)
    warnings: list[str] = []
    # Part 1: structural actions.
    # Build a list of (action name, its arguments dict, keys to skip).
    # A slot may be a dict {name: args}, or a list of items.
    # A list item may hold its arguments inside "args",
    # or side by side with the name. In that case, the name key is skipped.
    for _group, _key, slot in iter_structural_slot_values(action, cfg):
        if isinstance(slot, dict):
            items = [(str(name), args, None) for name, args in slot.items()]
        elif isinstance(slot, list):
            items = []
            for item in slot:
                if not isinstance(item, dict):
                    continue
                name_key = "name" if "name" in item else next(
                    (k for k in ("action", "type") if item.get(k)), None)
                if name_key is None:
                    continue
                if isinstance(item.get("args"), dict):
                    items.append((str(item[name_key]), item["args"], None))
                else:
                    items.append((str(item[name_key]), item, {name_key}))
        else:
            continue
        for name, args, skip in items:
            spec = cfg.get_param(name)
            if spec is not None and spec.type == "structural":
                warnings.extend(_truncate_container(name, args, spec, skip))
    # Part 2: activities whose value is a dict (or a list of dicts) of arguments.
    for group_name, group_params in cfg.params_by_group.items():
        group_vals = action.get(group_name)
        if not isinstance(group_vals, dict):
            continue
        for spec in group_params:
            if spec.type not in ("parameterized", "parameterized_list"):
                continue
            val = group_vals.get(spec.name)
            if isinstance(val, dict):
                warnings.extend(_truncate_container(spec.name, val, spec))
            elif isinstance(val, list):
                for idx, item in enumerate(val):
                    warnings.extend(_truncate_container(f"{spec.name}[{idx}]", item, spec))
    return warnings


# ── ActionValidator ────────────────────────────────────────────────

class ActionValidator:
    """Checks actions against an `ActionConfig`."""

    def __init__(self, config: ActionConfig, *, step_weeks: float = 1.0) -> None:
        """Save the config that every `validate` call uses.

        Args:
            step_weeks: How many weeks one step lasts. If 0 or missing, 1 is used.
                A structural action's hours are a total for the whole step.
                For budgets, they are divided by `step_weeks` to get hours per week.
        """
        self.config = config
        self.step_weeks = float(step_weeks) if step_weeks else 1.0

    def validate(
        self, action: dict, step: int, state: dict | None = None,
        *, coerce_defaults: bool = True,
        validation_context: dict | None = None,
    ) -> ValidationResult:
        """Check one action at `step`, and return a `ValidationResult`.

        The action is copied first. The input is never changed.

        Stage 1: clean up the copy.
        1. Move structural actions to their main slot key.
        2. Drop parameters set to null, so defaults and range checks still apply.
        3. Check the shape of structural items, and rename argument aliases.
        4. Cut over-long free-text arguments (with a warning).
        5. Run the `pre_validation_extensions` hooks.
        6. Fix common list-shape mistakes from models.

        Stage 2: check the copy.
        7. Unknown keys.
        8. Unknown structural actions.
        9. Fill in defaults, if `coerce_defaults` is True.
        10. Each parameter value: turned off? available now? right type and range?
        11. Each structural action: available now? valid arguments?
        12. Budgets.
        13. Parameters that cannot be used together.
        14. Soft rules (warnings only).
        15. The `validation_extensions` hooks.

        Args:
            state: The current state. Used for availability rules and some budget limits.
            coerce_defaults: If True, fill in defaults and return the cleaned-up action.
            validation_context: Extra data passed to the `validation_extensions` hooks.
        """
        if not isinstance(action, dict):
            # The environment's hooks expect a dict, so reject now, before they run.
            return ValidationResult(
                valid=False,
                errors=[
                    "Action must be a JSON object with the declared action groups "
                    f"(got {type(action).__name__})"
                ],
                warnings=[],
                coerced_action=None,
            )
        errors, warnings = [], []
        state = state or {}
        coerced = deepcopy(action)

        # Step 1. Why: checking and running the action must read the same slot key.
        errors.extend(canonicalize_structural_slots(coerced, self.config))
        # Step 2. Why: a null must not skip defaults or range checks.
        self._drop_explicit_nulls(coerced)
        # Step 3. Check shapes as the agent sent them, before the hooks add fields.
        errors.extend(self._check_structural_shapes(coerced))
        # Step 4.
        warnings.extend(truncate_overlong_descriptive_strings(coerced, self.config))

        # Step 5.

        if self.config.pre_validation_extensions:
            _invoke_pre_validation_extensions(
                self.config.pre_validation_extensions,
                coerced,
                step,
                state,
                errors,
            )

        # Step 6. Models sometimes send a list where a dict is expected.
        self._coerce_parameterized_lists(coerced)
        self._coerce_command_group_args(coerced)

        # Step 7.
        if self.config.reject_unknown_keys:
            errors.extend(self._check_unknown_action_keys(coerced))
        else:
            for key in [k for k in coerced if k not in self._allowed_top_keys()]:
                coerced.pop(key)

        # Step 8.
        # `structural_items` keeps every item, in order, even repeats.
        # `active_structural` maps each known action name to its arguments.
        structural_items = extract_structural_actions_list(coerced, self.config)
        active_structural, unknowns = self._extract_structural(coerced)
        errors.extend(f"Unknown structural action '{u}'" for u in unknowns)

        # Parameters that the active structural actions turn off: {name: reason}.
        disabled = self._compute_disabled(active_structural, state)

        # Step 9.
        if coerce_defaults:
            self._apply_defaults(coerced, step, state, active_structural, disabled)

        # Step 10: parameter values.
        for group_name, group_params in self.config.params_by_group.items():
            group_vals = coerced.get(group_name)
            if not isinstance(group_vals, dict):
                continue
            for spec in group_params:
                if spec.type == "structural":
                    continue
                val = group_vals.get(spec.name)
                if val is None:
                    continue
                if spec.name in disabled:
                    errors.append(f"'{spec.name}' disabled (by {disabled[spec.name]})")
                elif err := self._check_avail(spec, step, state, active_structural):
                    errors.append(err)
                else:
                    errors.extend(self._check_value(spec, val))

        # Step 11: structural actions. Check availability, then arguments.
        for name, args in structural_items:
            spec = self.config.get_param(name)
            if not spec:
                continue
            if err := self._check_avail(spec, step, state, active_structural):
                errors.append(err)
            elif spec.arguments:
                errors.extend(self._check_structural_args(spec, args))

        # Step 12: budgets.
        # For each budget:
        # - Find the cap. It is `limit`, or else the state value named by `limit_factor`.
        # - Add up the group's values. A number counts as is.
        #   A dict counts its "hours". A list counts the "hours" of each item.
        # - If the budget says so, add structural actions' hours too.
        #   Those are per step, so divide by `step_weeks` to get hours per week.
        # - Over the cap: an error for a hard budget, a warning for a soft one.
        step_weeks = self.step_weeks
        for bname, budget in self.config.budgets.items():
            group = budget.applies_to
            limit = budget.limit if budget.limit is not None else state.get(budget.limit_factor or "")
            if limit is None:
                errors.append(f"Budget '{bname}' has no usable limit")
                continue
            hard = budget.hard
            structural_contributes = budget.structural_contributes_to_budget
            group_vals = coerced.get(group, {})
            if not isinstance(group_vals, dict):
                continue
            total = 0.0
            for v in group_vals.values():
                if isinstance(v, list):
                    # Several items for one parameter: add up their hours.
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
                    # Watch out: True and False also pass this check, and count as 1 and 0.
                    total += float(v)
            # Keep the group-only total, for the error message.
            ta_total = total
            # Structural hours. Only when the budget sets `structural_contributes_to_budget`.
            # Each entry is (action name, hours for the step, hours per week).
            structural_contributions: list[tuple[str, float, float]] = []
            if structural_contributes:
                for sa_name, args in structural_items:
                    if isinstance(args, dict):
                        try:
                            th = float(structural_hours(
                                args, self.config.structural_hour_args,
                            ) or 0)
                            if th > 0:
                                structural_contributions.append(
                                    (sa_name, th, th / step_weeks)
                                )
                                total += th / step_weeks
                        except (TypeError, ValueError):
                            pass
            # Allow a tiny rounding error, so a plan exactly at the cap still passes.
            if total > limit + 1e-6:
                msg = f"Budget '{bname}': {round(total, 6)} > {limit}"
                if structural_contributions:
                    # Explain how much each structural action added.
                    hours_arg = self.config.structural_hour_args[0]
                    note = self.config.structural_hours_note
                    parts = ", ".join(
                        f"{sa}.{hours_arg}={ph:g} (+{wk:.2f}/wk)"
                        for sa, ph, wk in structural_contributions
                    )
                    msg += (
                        f" ({group}={ta_total:g}, structural {hours_arg} add: {parts}). "
                        f"Reduce {group} totals or lower structural {hours_arg}"
                        + (f" ({note})" if note else "") + "."
                    )
                (errors if hard else warnings).append(msg)

        # Step 13: parameters that cannot be used together.
        # Each pair is reported only once. A value that is 0, False, or empty counts as unused.
        checked = set()
        for name, spec in self.config.params.items():
            if not spec.exclusive_with:
                continue
            group_vals = coerced.get(spec.parameter_group, {})
            if not isinstance(group_vals, dict) or not group_vals.get(name):
                continue
            for other in spec.exclusive_with:
                pair = tuple(sorted([name, other]))
                if pair not in checked and group_vals.get(other):
                    errors.append(f"'{name}' and '{other}' are mutually exclusive")
                    checked.add(pair)

        # Step 14: soft rules.
        # These are not checked. Each one is simply listed as a warning,
        # with its rule cut to 120 characters.
        for gc in self.config.soft_constraints:
            warnings.append(f"[soft] {gc['name']}: {gc.get('rule', '')[:120]}")

        # Step 15.
        if self.config.validation_extensions:
            _invoke_validation_extensions(
                self.config.validation_extensions,
                coerced,
                step,
                state,
                active_structural,
                errors,
                validation_context=validation_context,
            )

        return ValidationResult(
            valid=not errors, errors=errors, warnings=warnings,
            coerced_action=coerced if coerce_defaults else None,
        )

    def _allowed_top_keys(self) -> set[str]:
        """Top-level action keys action.yaml declares: group names and structural slot keys."""
        return set(self.config.params_by_group) | {
            key for _group, _canonical, keys in structural_slots(self.config) for key in keys
        }

    def _check_unknown_action_keys(self, action: dict) -> list[str]:
        """Return an error for each key that `action.yaml` does not declare.

        Two levels are checked:
        1. Top-level keys. Allowed: group names, and structural slot keys.
           A structural action name used as a top-level key gets a hint
           saying which slot to list it in.
        2. Keys inside each group. Allowed: that group's non-structural parameters.
           A group that has non-structural parameters must be a dict.
        """
        errors: list[str] = []
        structural_names = {
            spec.name
            for spec in self.config.params.values()
            if spec.type == "structural"
        }
        slots = structural_slots(self.config)
        allowed_top = self._allowed_top_keys()
        slot_for_group = {group: canonical for group, canonical, _keys in slots}

        for key in action:
            if key in allowed_top:
                continue
            if key in structural_names:
                group = self.config.params[key].parameter_group
                slot = slot_for_group.get(group, group)
                errors.append(
                    f"Structural action '{key}' cannot be a top-level action key; "
                    f"list it inside '{slot}' as "
                    f'{{"name": "{key}", "args": {{...}}}}.'
                )
                continue
            errors.append(f"Unknown action group or field '{key}'")

        for group_name, group_params in self.config.params_by_group.items():
            group_vals = action.get(group_name)
            if (
                group_vals is not None
                and any(spec.type != "structural" for spec in group_params)
                and not isinstance(group_vals, dict)
            ):
                errors.append(f"Action group '{group_name}' must be a dict")
                continue
            if not isinstance(group_vals, dict):
                continue
            allowed = {
                spec.name
                for spec in group_params
                if spec.type != "structural"
            }
            if not allowed:
                continue
            for key in group_vals:
                if key not in allowed:
                    errors.append(
                        f"Unknown action parameter '{key}' in group '{group_name}'"
                    )

        return errors

    # ── Null values ───────────────────────────────────────────────

    def _drop_explicit_nulls(self, action: dict) -> None:
        """Remove parameters that are set to null, in place.

        A null then counts as missing, so defaults and range checks still apply.
        For example, `"sleep": null` still gets the default amount of sleep.
        Only declared, non-structural parameters are removed.
        """
        for group_name, specs in self.config.params_by_group.items():
            group_vals = action.get(group_name)
            if not isinstance(group_vals, dict):
                continue
            declared = {spec.name for spec in specs if spec.type != "structural"}
            for key in [k for k, v in group_vals.items() if v is None and k in declared]:
                del group_vals[key]

    # ── Structural item shapes and argument keys ──────────────────

    def _arg_alias_map(self, spec: ParameterSpec) -> dict[str, str]:
        """Map each other name (alias) of an argument to its main name.

        Returns {alias: main name} for one action.
        It includes:
        - aliases listed on each argument, and
        - the shared hours names from `structural_hour_args`,
          if the action has an hours argument.
        A name that is itself a declared argument is never treated as an alias.
        """
        declared = [str(a.get("name")) for a in spec.arguments or [] if a.get("name")]
        alias_to_name: dict[str, str] = {}
        for adef in spec.arguments or []:
            name = adef.get("name")
            if not name:
                continue
            for alias in adef.get("aliases") or []:
                if alias not in declared:
                    alias_to_name.setdefault(str(alias), str(name))
        hour_args = self.config.structural_hour_args
        hour_names = [n for n in declared if n in hour_args]
        if hour_names:
            for alias in hour_args:
                if alias not in declared:
                    alias_to_name.setdefault(alias, hour_names[0])
        return alias_to_name

    def _check_arg_keys(self, label: str, spec: ParameterSpec, args: dict) -> list[str]:
        """Check the argument names of one structural action. Returns a list of errors.

        These are errors:
        - an unknown argument name (`_selection_value` is always allowed),
        - two hours names at once, and
        - an alias and its main name given with different values.

        If there are no errors, each alias is renamed to its main name, in place.
        """
        errors: list[str] = []
        declared = [str(a.get("name")) for a in spec.arguments or [] if a.get("name")]
        alias_to_name = self._arg_alias_map(spec)
        unknown = [
            str(k) for k in args
            if k not in declared and k not in alias_to_name and k != "_selection_value"
        ]
        if unknown:
            errors.append(
                f"{label}: unknown argument(s) {sorted(unknown)}; allowed: "
                f"{declared or '(no arguments)'}"
            )
        hour_keys = [k for k in self.config.structural_hour_args if args.get(k) is not None]
        if len(hour_keys) > 1:
            errors.append(
                f"{label}: give only one of {hour_keys} (they are aliases of the same "
                "hours argument)"
            )
        if errors:
            return errors
        for alias, name in alias_to_name.items():
            if alias not in args:
                continue
            if args.get(name) is not None and args[name] != args[alias]:
                errors.append(
                    f"{label}: '{alias}' is an alias of '{name}'; give only '{name}'"
                )
                continue
            value = args.pop(alias)
            if args.get(name) is None:
                args[name] = value
        return errors

    def _check_structural_shapes(self, action: dict) -> list[str]:
        """Check the shape of each structural slot and the items inside it.

        - An empty or null slot is fine.
        - A slot must be a list of items, or a dict of {action name: arguments}.
        - Each item's argument names are checked, and aliases renamed,
          by `_check_arg_keys`.
        """
        errors: list[str] = []
        for _group, _canonical, keys in structural_slots(self.config):
            for key in keys:
                if key not in action:
                    continue
                value = action[key]
                if value is None or value == [] or value == {}:
                    continue
                if isinstance(value, list):
                    for idx, item in enumerate(value):
                        errors.extend(self._check_structural_item(key, idx, item))
                elif isinstance(value, dict):
                    for name, args in value.items():
                        spec = self.config.get_param(str(name))
                        if spec is None or spec.type != "structural" or not isinstance(args, dict):
                            continue
                        errors.extend(self._check_arg_keys(f"{key}.{name}", spec, args))
                else:
                    errors.append(
                        f"'{key}' must be a list of {{\"name\": ..., \"args\": {{...}}}} "
                        f"objects (got {type(value).__name__})"
                    )
        return errors

    def _check_structural_item(self, key: str, idx: int, item: Any) -> list[str]:
        """Check one item in a structural list, and return its errors.

        An item can take three forms:
        1. A plain string: the action name, with no arguments. Always fine here.
        2. `{"name": ..., "args": {...}}`. No other keys are allowed beside these two.
        3. The name and arguments side by side: `{"name": ..., "hours": 10}`.
           The name may also be under "type" or "action".
           Here, alias keys are renamed in place.

        An unknown action name is not reported here. A later check reports it.
        """
        label = f"{key}[{idx}]"
        if isinstance(item, str):
            return []
        if not isinstance(item, dict):
            return [f"{label} must be an object with 'name' and 'args' (got {type(item).__name__})"]
        name, _ = parse_structural_item(item)
        if not name:
            return [f"{label} is missing 'name'"]
        spec = self.config.get_param(name)
        if spec is None or spec.type != "structural":
            return []  # A later check reports this as an unknown structural action.
        label = f"{label} ({name})"
        # Form 2: arguments inside "args".
        if "args" in item:
            extra = sorted(str(k) for k in item if k not in {"name", "args"})
            if extra:
                return [
                    f"{label}: keys {extra} must go inside 'args' (an item is "
                    "{\"name\": ..., \"args\": {...}})"
                ]
            if item["args"] is None:
                item["args"] = {}
            if not isinstance(item["args"], dict):
                return [f"{label}: 'args' must be an object"]
            return self._check_arg_keys(label, spec, item["args"])
        # Form 3: arguments side by side with the name.
        # Check them on a copy. Only write the renamed keys back if there were no errors.
        name_key = "name" if "name" in item else next(
            k for k in ("type", "action") if item.get(k)
        )
        flat = {k: v for k, v in item.items() if k != name_key}
        errors = self._check_arg_keys(label, spec, flat)
        if not errors:
            for k in [k for k in item if k != name_key]:
                del item[k]
            item.update(flat)
        return errors

    # ── Reading structural actions ────────────────────────────────

    def _extract_structural(self, action: dict) -> tuple[dict[str, dict], list[str]]:
        """Find the structural actions in an action.

        Returns `(active, unknown)`:
        - `active` maps each known action name to its arguments.
          If a name appears twice, the last one wins.
        - `unknown` lists names that `action.yaml` does not declare.
        """
        active, unknowns = {}, []
        if not isinstance(action, dict):
            return active, unknowns
        # A structural action name used as a top-level key is never counted here.
        # `_check_unknown_action_keys` rejects it instead.
        for _group, _key, data in iter_structural_slot_values(action, self.config):
            if isinstance(data, list):
                for item in data:
                    name, args = self._parse_structural_item(item)
                    if name and name in self.config.params:
                        active[name] = args
                    elif name:
                        unknowns.append(name)
            elif isinstance(data, dict):
                for name, val in data.items():
                    if name in self.config.params:
                        active[name] = val if isinstance(val, dict) else {}
                    else:
                        unknowns.append(name)
        return active, unknowns

    def _coerce_command_group_args(self, action: dict) -> None:
        """In a `commands` list, move each item's `args` up beside its `name`, in place.

        Environments with a command schema read items like this:
            {"name": "task_accept", "task_id": "Task-1"}
        But models may send this instead:
            {"name": "task_accept", "args": {"task_id": "Task-1"}}

        A key that is already beside `name` is kept, not overwritten.
        This runs before the environment's hooks read the list.
        """
        for group_name, specs in self.config.params_by_group.items():
            if group_name != "commands":
                continue
            if not any(spec.type == "structural" for spec in specs):
                continue
            commands = action.get(group_name)
            if not isinstance(commands, list):
                continue
            for command in commands:
                if not isinstance(command, dict):
                    continue
                args = command.get("args")
                if not isinstance(args, dict):
                    continue
                for key, value in args.items():
                    command.setdefault(key, value)
                command.pop("args", None)

    def _parse_structural_item(self, item: Any) -> tuple[str | None, dict]:
        """Split one structural item into `(name, args)`.

        The same as `parse_structural_item`, but it also knows this config's hours names.
        """
        return parse_structural_item(item, hour_args=self.config.structural_hour_args)

    # ── Params turned off by actions ──────────────────────────────

    def _compute_disabled(
        self, active_structural: dict, state: dict | None = None,
    ) -> dict[str, str]:
        """Find the parameters that the active structural actions turn off.

        Returns {parameter name: reason}. The reason names the action that turned it off.

        For each active structural action:
        1. Every parameter in its `disables` list is turned off.
        2. If it has `disables_all_except`, every non-structural parameter
           not in that list is turned off.
        3. If it has `disables_all_except_if`, and its `condition` passes on the state,
           that rule's `value` list is used instead of `disables_all_except`.
        """
        disabled: dict[str, str] = {}
        for tname in active_structural:
            spec = self.config.get_param(tname)
            if not spec:
                continue
            for p in spec.disables:
                disabled[p] = tname
            allowed_values = spec.disables_all_except
            conditional = spec.disables_all_except_if
            if isinstance(conditional, dict):
                condition = conditional.get("condition")
                if condition and _eval_condition(str(condition), state or {}):
                    allowed_values = conditional.get("value", allowed_values)
            if allowed_values is not None:
                allowed = set(allowed_values)
                for pname, ps in self.config.params.items():
                    if ps.type != "structural" and pname not in allowed:
                        disabled[pname] = f"{tname} (not in allowed list)"
        return disabled

    # ── Availability ──────────────────────────────────────────────

    @staticmethod
    def _check_avail(
        spec: ParameterSpec, step: int, state: dict, active_structural: dict
    ) -> str | None:
        """Say why a parameter cannot be used right now. Returns None if it can.

        The checks, in order. The first one that fails gives the reason:
        1. Is this step one of its allowed steps?
        2. Is any structural action that blocks it (its `unless` list) active?
        3. Does its `when` condition pass? (See `_eval_condition`.)
        4. Does every `requires_state` value match the state exactly?
        """
        if spec.available_steps is not None and step not in spec.available_steps:
            return f"'{spec.name}' not available at step {step}"
        for t in spec.unless_structural:
            if t in active_structural:
                return f"'{spec.name}' blocked by active '{t}'"
        if spec.when_condition and not _eval_condition(spec.when_condition, state):
            return f"'{spec.name}' requires: {spec.when_condition}"
        for key, expected in spec.requires_state.items():
            if state.get(key) != expected:
                return (
                    f"'{spec.name}' requires state.{key} == {expected!r} "
                    f"(got {state.get(key)!r})"
                )
        return None

    # ── Value checks ──────────────────────────────────────────────

    def _check_value(self, spec: ParameterSpec, value: Any) -> list[str]:
        """Check one parameter value against its type, range, and arguments.

        Returns a list of errors. It stops at the first error it finds.

        By type:
        - "integer" / "continuous": must be a finite number, in range.
          An "integer" must be whole.
        - "parameterized": must be a dict with "hours", plus allowed argument keys.
          "hours" must be whole and in range. Each argument is checked.
          A missing argument is an error when it is required (see `_arg_is_required`).
        - "parameterized_list": the same, for each dict in a list.
          A single dict is treated as a list of one.
        - "enum": must be one of its values.
        - "bool": must be True or False.

        Exception: for a "time_allocation" parameter measured in "hrs/wk",
        hours may have decimals, even when the type says whole numbers.

        It may change `value` in place:
        - A missing argument gets its `default_if_missing` value.
        - For "parameterized" only: if a single-choice argument is given as a list,
          the first allowed item is kept. If none is allowed, the first item is kept.
        """
        name = spec.name
        allow_fractional_weekly_hours = (
            spec.parameter_group == "time_allocation"
            and "hrs/wk" in str(spec.unit).lower()
        )
        if spec.type in ("integer", "continuous"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [f"'{name}' must be a number (got {type(value).__name__})"]
            if not _finite(value):
                return [f"'{name}' must be finite (got {value!r})"]
            if (
                spec.type == "integer"
                and not allow_fractional_weekly_hours
                and isinstance(value, float)
                and value != int(value)
            ):
                return [f"'{name}' must be integer (got {value})"]
            if errs := _check_range(name, value, spec.range):
                return errs

        elif spec.type == "parameterized":
            if not isinstance(value, dict):
                return [f"'{name}' must be a dict with 'hours' key "
                        f"(got {type(value).__name__})"]
            hours = value.get("hours")
            if hours is None:
                return [f"'{name}' missing required 'hours' key"]
            if errs := self._check_activity_keys(name, spec, value, hours):
                return errs
            if allow_fractional_weekly_hours:
                if not isinstance(hours, (int, float)):
                    return [f"'{name}.hours' must be a number (got {type(hours).__name__})"]
            else:
                # A float that is a whole number, such as 10.0, is fine.
                if not isinstance(hours, int) and not (
                    isinstance(hours, float) and hours == int(hours)
                ):
                    return [f"'{name}.hours' must be an integer (got {hours!r})"]
            if errs := _check_range(f"{name}.hours", hours, spec.range):
                return errs
            for arg in (spec.arguments or []):
                arg_name = arg.get("name", "")
                arg_val = value.get(arg_name)
                if arg_val is None and "default_if_missing" in arg:
                    arg_val = arg["default_if_missing"]
                    value[arg_name] = arg_val
                if arg_val is None:
                    # "hours" is checked above. An argument given under an alias counts as given.
                    if (
                        arg_name != "hours"
                        and not _arg_present(arg, value)
                        and _arg_is_required(arg, value)
                    ):
                        return [f"'{name}' missing required argument '{arg_name}'"]
                    continue
                # A list given for a single-choice argument: keep one item.
                # Use the first allowed item, or else the first item.
                allowed = arg.get("values")
                if isinstance(arg_val, list) and arg.get("type") != "list" and allowed:
                    candidates = [v for v in arg_val if v in allowed]
                    arg_val = candidates[0] if candidates else (arg_val[0] if arg_val else None)
                    if arg_val is None:
                        continue
                    value[arg_name] = arg_val
                if errs := self._check_declared_arg(name, arg, arg_val):
                    return errs

        elif spec.type == "parameterized_list":
            items = value if isinstance(value, list) else [value]
            if not all(isinstance(item, dict) for item in items):
                return [f"'{name}' must be a list of dict entries"]
            for idx, item in enumerate(items):
                hours = item.get("hours")
                if hours is None:
                    return [f"'{name}[{idx}]' missing required 'hours' key"]
                if errs := self._check_activity_keys(f"{name}[{idx}]", spec, item, hours):
                    return errs
                if allow_fractional_weekly_hours:
                    if not isinstance(hours, (int, float)):
                        return [
                            f"'{name}[{idx}].hours' must be a number "
                            f"(got {type(hours).__name__})"
                        ]
                else:
                    if not isinstance(hours, int) and not (
                        isinstance(hours, float) and hours == int(hours)
                    ):
                        return [f"'{name}[{idx}].hours' must be an integer (got {hours!r})"]
                if errs := _check_range(f"{name}[{idx}].hours", hours, spec.range):
                    return errs
                for arg in (spec.arguments or []):
                    arg_name = arg.get("name", "")
                    arg_val = item.get(arg_name)
                    if arg_val is None and "default_if_missing" in arg:
                        arg_val = arg["default_if_missing"]
                        item[arg_name] = arg_val
                    if arg_val is None:
                        # "hours" is checked above. An argument given under an alias counts as given.
                        if (
                            arg_name != "hours"
                            and not _arg_present(arg, item)
                            and _arg_is_required(arg, item)
                        ):
                            return [f"'{name}[{idx}]' missing required argument '{arg_name}'"]
                        continue
                    if errs := self._check_declared_arg(
                        f"{name}[{idx}]", arg, arg_val,
                    ):
                        return errs

        elif spec.type == "enum":
            if spec.values and value not in spec.values:
                return [f"'{name}' must be one of {spec.values} (got '{value}')"]

        elif spec.type == "bool" and not isinstance(value, bool):
            return [f"'{name}' must be bool (got {type(value).__name__})"]

        return []

    @staticmethod
    def _check_activity_keys(
        label: str, spec: ParameterSpec, value: dict, hours: Any,
    ) -> list[str]:
        """Check an activity dict's keys and its `hours` value.

        - `hours` must be a finite number. True and False do not count.
        - Every key must be "hours", a declared argument, or an argument's alias.

        Returns at most one error.
        """
        if isinstance(hours, bool) or not isinstance(hours, (int, float)):
            return [f"'{label}.hours' must be a number (got {type(hours).__name__})"]
        if not math.isfinite(float(hours)):
            return [f"'{label}.hours' must be finite (got {hours!r})"]
        allowed = {"hours"} | {
            str(a.get("name")) for a in spec.arguments or [] if a.get("name")
        }
        for adef in spec.arguments or []:
            allowed.update(str(x) for x in adef.get("aliases") or [])
        unknown = sorted(str(k) for k in value if k not in allowed)
        if unknown:
            return [
                f"'{label}': unknown field(s) {unknown}; allowed: {sorted(allowed)}"
            ]
        return []

    # ── Fixing list-shaped activities ─────────────────────────────

    def _coerce_parameterized_lists(self, action: dict) -> None:
        """Turn list values of "parameterized" activities into dicts, in place.

        This fixes two common mistakes from models:
        1. `[{"type": "X", "hours": 10}]` becomes the one dict inside it.
        2. `["X", 10]` becomes `{"type": "X", "hours": 10}`.
           - The first number becomes "hours".
           - The first allowed text becomes the first required argument.
           - Text that is not allowed is skipped.
        """
        for group_name, group_params in self.config.params_by_group.items():
            group_vals = action.get(group_name)
            if not isinstance(group_vals, dict):
                continue
            for spec in group_params:
                if spec.type != "parameterized":
                    continue
                val = group_vals.get(spec.name)
                if not isinstance(val, list) or not val:
                    continue
                # Mistake 1: a one-item list holding a dict.
                if len(val) == 1 and isinstance(val[0], dict):
                    group_vals[spec.name] = val[0]
                    continue
                # Mistake 2: a list of plain values.
                # A number is the hours. Text is the first required argument.
                coerced: dict = {}
                required_args = [a for a in (spec.arguments or []) if a.get("required")]
                str_used = False
                for elem in val:
                    if isinstance(elem, str) and not str_used and required_args:
                        first_arg = required_args[0]
                        allowed = first_arg.get("values", [])
                        if not allowed or elem in allowed:
                            coerced[first_arg["name"]] = elem
                            str_used = True
                        # Text that is not an allowed value is skipped.
                    elif isinstance(elem, (int, float)) and "hours" not in coerced:
                        coerced["hours"] = elem
                if coerced:
                    group_vals[spec.name] = coerced

    # ── Enum arguments ────────────────────────────────────────────

    @staticmethod
    def _check_enum_arg(parent: str, arg_name: str, arg_val: Any, allowed: list) -> list[str]:
        """Return one error for each value in `arg_val` that is not in `allowed`.

        `arg_val` may be one value or a list of values.
        """
        vals = arg_val if isinstance(arg_val, list) else [arg_val]
        return [
            f"'{parent}.{arg_name}' must be one of {allowed} (got '{v}')"
            for v in vals if v not in allowed
        ]

    # ── Structural action arguments ───────────────────────────────

    def _check_structural_args(self, spec: ParameterSpec, args: dict) -> list[str]:
        """Check every declared argument of one structural action. Returns a list of errors.

        For each declared argument:
        1. For the hours argument, any of the hours names counts.
        2. If it is missing and has `default_if_missing`, that value is filled in, in place.
        3. If it is still missing, it is an error when it is required.
           See `_arg_is_required`.
        4. Otherwise its value is checked by `_check_declared_arg`.
        """
        errors = []
        for adef in spec.arguments or []:
            aname = adef["name"]
            aval = args.get(aname)
            # Any of the hours names counts. Only one of them can be present.
            hour_args = self.config.structural_hour_args
            if aname in hour_args and aval is None:
                aval = structural_hours(args, hour_args)
            if aval is None and "default_if_missing" in adef:
                aval = adef["default_if_missing"]
                args[aname] = aval
            if aval is None:
                if _arg_is_required(adef, args):
                    errors.append(
                        f"Structural action '{spec.name}' requires arg '{aname}'"
                    )
                continue
            errors.extend(self._check_declared_arg(spec.name, adef, aval))
        return errors

    def _check_declared_arg(
        self, parent: str, adef: dict, value: Any,
    ) -> list[str]:
        """Check one argument's value against its declared type and limits.

        Returns a list of errors. It stops at the first error.

        By type:
        - "integer": a finite, whole number, in range.
          Exception: an hours argument may have decimals.
        - "continuous": a finite number, in range.
        - "string": text, no longer than `max_length` (500 if not set).
        - "bool": True or False.
        - "list": a list, with between `min_length` and `max_length` items.
          If `element_type` is "enum", each item must be one of `values`.
        - "enum": one of `values`. A list of values is also accepted, if each is allowed.

        Any other type is not checked.
        """
        name = str(adef.get("name") or "arg")
        label = f"{parent}.{name}"
        arg_type = adef.get("type")
        if arg_type == "integer":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [f"'{label}' must be an integer (got {type(value).__name__})"]
            if not _finite(value):
                return [f"'{label}' must be finite (got {value!r})"]
            fractional_hour_compat = name in self.config.structural_hour_args
            if not fractional_hour_compat and isinstance(value, float) and value != int(value):
                return [f"'{label}' must be an integer (got {value!r})"]
        elif arg_type == "continuous":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return [f"'{label}' must be a number (got {type(value).__name__})"]
            if not _finite(value):
                return [f"'{label}' must be finite (got {value!r})"]
        elif arg_type == "string":
            if not isinstance(value, str):
                return [f"'{label}' must be a string (got {type(value).__name__})"]
            max_length = int(adef.get("max_length", DEFAULT_STRING_MAX_LENGTH))
            if len(value) > max_length:
                return [
                    f"'{label}' is {len(value)} characters; at most {max_length} allowed"
                ]
        elif arg_type == "bool" and not isinstance(value, bool):
            return [f"'{label}' must be bool (got {type(value).__name__})"]
        elif arg_type == "list":
            if not isinstance(value, list):
                return [f"'{label}' must be a list (got {type(value).__name__})"]
            min_length = adef.get("min_length")
            max_length = adef.get("max_length")
            if min_length is not None and len(value) < int(min_length):
                return [f"'{label}' requires at least {min_length} entries"]
            if max_length is not None and len(value) > int(max_length):
                return [f"'{label}' allows at most {max_length} entries"]
            if adef.get("element_type") == "enum" and adef.get("values"):
                return self._check_enum_arg(parent, name, value, adef["values"])
        if arg_type in {"integer", "continuous"}:
            if errs := _check_range(label, value, tuple(adef.get("range", [])) or None):
                return errs
        allowed = adef.get("values")
        if allowed and arg_type == "enum":
            return self._check_enum_arg(parent, name, value, allowed)
        return []

    # ── Defaults ──────────────────────────────────────────────────

    def _apply_defaults(
        self, action: dict, step: int, state: dict,
        active_structural: dict, disabled: dict,
    ) -> None:
        """Fill in the `default` value for each missing parameter, in place.

        A parameter is skipped if:
        - it is structural or "parameterized",
        - it has no default,
        - its group is not a dict in the action,
        - it is turned off by an active structural action, or
        - it is not available right now.
        """
        for spec in self.config.params.values():
            if spec.type in ("structural", "parameterized") or spec.default is None:
                continue
            gv = action.get(spec.parameter_group)
            if (isinstance(gv, dict) and spec.name not in gv
                    and spec.name not in disabled
                    and not self._check_avail(spec, step, state, active_structural)):
                gv[spec.name] = spec.default


def _active_structural_action_names(
    action: dict, action_schema: dict | None,
) -> set[str]:
    """Return the names of the structural actions in `action`.

    - With a schema: every structural slot the schema declares is read.
    - Without a schema: only the `structural_actions` list is read.
      Its items may be plain names or dicts with a "name".
    """
    if action_schema is None:
        sa = action.get("structural_actions", [])
        names: set[str] = set()
        if isinstance(sa, list):
            for i in sa:
                if isinstance(i, str):
                    names.add(i)
                elif isinstance(i, dict):
                    n = i.get("name", "") or ""
                    if n:
                        names.add(n)
        return names
    cfg = ActionConfig.from_dict(action_schema)
    active, _ = ActionValidator(cfg)._extract_structural(action)
    return set(active.keys())


def is_param_active(
    param: dict,
    state: dict,
    action: dict,
    step: int,
    *,
    action_schema: dict | None = None,
) -> bool:
    """Return True if this `action.yaml` parameter can be used right now.

    It uses the same rules as validation (see `ActionValidator._check_avail`).

    Two extra details:
    - The keys of `action` are added on top of the state before the check.
      So an action key with the same name as a state key wins.
    - The structural actions in `action` can block the parameter.
    """
    active = dict.fromkeys(_active_structural_action_names(action, action_schema))
    return ActionValidator._check_avail(
        ActionConfig._parse_param(param), step, {**state, **action}, active,
    ) is None


def validate_action(
    action: dict,
    action_cfg: dict,
    state: dict,
    step: int,
    config: dict,
    *,
    validation_context: dict | None = None,
) -> ValidationResult:
    """Check an action, and return a `ValidationResult`.

    This is the main entry point. The environment and the agents both call it.

    Args:
        action: The action to check.
        action_cfg: The loaded `action.yaml`.
        state: The current state.
        step: The current step number.
        config: The domain config. Only its `step_weeks` is used (1 if not set).
        validation_context: Extra data passed to the `validation_extensions` hooks.
    """
    step_weeks = float((config or {}).get("step_weeks") or 1.0)
    return ActionValidator(
        ActionConfig.from_dict(action_cfg), step_weeks=step_weeks,
    ).validate(
        action, step, state, validation_context=validation_context,
    )
