"""LLM dynamics: ask a language model how the state changes after one action.

The "dynamics model" is the LLM that plays the world.
The agent picks an action. The dynamics model says what happens next.

Each step does three things:
1. Build a prompt from the current state and the agent's action.
2. Call the dynamics LLM. Retry on API errors and on bad replies.
3. Read the reply and turn it into the next state.

Words used below:
- A "factor" is one named field of the state, such as `gpa`.
- A "delta" is a change to a number, such as +0.05. It is not the new value.
- A "level" is the new value itself, such as 0.65.
- A "structural action" is an action that adds or removes things,
  such as applying to a job. It is shown to the model as plain text, not JSON.
- An "env plugin" is the environment's own Python code. It can plug extra
  steps (called "hooks") into this file.

The system prompt never changes during a run.
Why: providers cache a prompt that stays the same, which saves time and money.

`state.yaml` and `action.yaml` decide the parts that differ per environment.
The env plugin can add extra prompt text.
"""

from __future__ import annotations

import json
import math
import logging
import re
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Set, Tuple

from fuzzy_bench.runtime.action import ActionConfig, extract_structural_actions_list
from fuzzy_bench.runtime.state import get_hidden_groups
from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.issues import has_errors

logger = logging.getLogger(__name__)

# How to wait out an outage at the API provider:
# up to 4 tries in total, waiting 30 s, then 60 s, then 120 s between them.
# No single wait is longer than 300 s.
_MAX_API_ATTEMPTS = 4
_API_RETRY_BASE_DELAY_S = 30.0
_API_RETRY_MAX_DELAY_S = 300.0

# If a value had to be moved back inside its range by less than this,
# it was only a tiny rounding error, not a real out-of-range value.
_RANGE_CLAMP_TOLERANCE = 1e-12


class DynamicsResponseValidationError(ValueError):
    """The model used up all its tries without sending one valid reply."""


class DynamicsAPIError(RuntimeError):
    """The API provider kept failing, even after every wait and retry."""


class DynamicsEnvHookError(RuntimeError):
    """A hook from the env plugin crashed.

    This is a bug in the environment's code, not a bad model reply.
    So it is not retried.
    """


def sanitize_json(s: str) -> str:
    """Remove a `+` sign in front of a number, as in `"gpa": +0.1`.

    Models often write deltas this way. But JSON does not allow it.
    """
    return re.sub(r":\s*\+(\d)", r": \1", s)


def _strip_fence(text: str) -> str:
    """Return the text inside a ``` code block. If there is no code block, return the text unchanged."""
    fenced = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    return fenced.group(1) if fenced else text


def _loads_object(candidate: str) -> Dict[str, Any] | None:
    """Read `candidate` as a JSON object. Return None if that fails, or if it is not an object."""
    try:
        parsed = json.loads(sanitize_json(candidate))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _complete_json_objects(text: str) -> Iterable[Tuple[int, int, str]]:
    """Find each complete, outermost `{ ... }` block in `text`.

    For each one, it gives back (start position, end position, the block's text).

    It counts brackets: +1 for `{`, -1 for `}`.
    A block is complete when the count gets back to 0.
    Brackets inside quoted JSON text are not counted.
    """
    in_string = False
    escape = False
    start: int | None = None
    depth = 0
    for idx, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = idx
            depth += 1
            continue
        if char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                yield start, idx + 1, text[start:idx + 1]
                start = None


def _contains_state_deltas_marker(text: str) -> bool:
    """True if `text` has a `"state_deltas":` key anywhere, in single or double quotes."""
    return bool(re.search(r'["\']state_deltas["\']\s*:', text))


def extract_json(text: str) -> Dict[str, Any]:
    """Pull one JSON object out of a model reply. Return {} if none is found.

    It tries these, in order:
    1. The whole text, or the text inside a ``` code block.
    2. Each complete `{ ... }` block.
       A block with a `state_deltas` key wins.
       Otherwise the first valid block is kept for step 4.
    3. If the text mentions `state_deltas` but no block with it could be read: return {}.
    4. The first valid block from step 2, if there was one.
    5. A reply that was cut off: add the missing `}` brackets, and try again.

    Why step 3 returns {}:
    The reply was meant to be a `state_deltas` wrapper, but it is broken.
    A smaller valid object inside it, such as one `last_events` row, is not the answer.
    Returning that row would hide the real error,
    and the retry message would ask for the wrong shape.
    """
    if not text or not text.strip():
        return {}

    body = _strip_fence(text)
    has_wrapper_marker = _contains_state_deltas_marker(body)

    # Step 1: the whole text.
    parsed = _loads_object(body)
    if parsed is not None:
        return parsed
    if body != text:
        logger.debug("extract_json: fenced block parse failed, trying brace scan")

    # Step 2: each complete { ... } block.
    first_valid: Dict[str, Any] | None = None
    for _start, _end, candidate in _complete_json_objects(body):
        parsed = _loads_object(candidate)
        if parsed is None:
            continue
        if "state_deltas" in parsed:
            return parsed
        if first_valid is None:
            first_valid = parsed

    # Step 3: a broken state_deltas wrapper.
    if has_wrapper_marker:
        logger.debug(
            "extract_json: state_deltas marker found, but no complete wrapper parsed"
        )
        return {}

    # Step 4: the first valid block.
    if first_valid is not None:
        return first_valid

    # Step 5: a cut-off reply. Drop a trailing comma, then close every open `{`.
    # (This simple count also counts brackets inside quoted text.)
    logger.debug("extract_json: brace scan failed, attempting truncation repair")
    match = re.search(r"```(?:json)?\s*\n(.*)", body, re.DOTALL)
    inner = (match.group(1) if match else body).rstrip().rstrip(",")
    opens = inner.count("{") - inner.count("}")
    if opens > 0:
        inner += "}" * opens
    parsed = _loads_object(inner)
    if parsed is not None:
        return parsed
    else:
        logger.warning(
            "extract_json: all strategies failed, returning {}. Text (200 chars): %s",
            text[:200],
        )
        return {}


def structural_slot_keys(cfg: Any | None) -> Set[str]:
    """Return the top-level action keys that hold structural actions.

    These keys are left out of the action JSON in the prompt.
    Why: the same actions are already shown as plain text.

    The keys are:
    - each action group that has a structural parameter, plus that name with "_actions" added,
    - the name of each structural parameter.

    With no action config, the keys are "structural_actions" and "structural".
    """
    if cfg is None:
        return {"structural_actions", "structural"}
    keys: Set[str] = set()
    for group_name, params in cfg.params_by_group.items():
        if any(p.type == "structural" for p in params):
            keys.add(group_name)
            keys.add(group_name + "_actions")
    for p in cfg.params.values():
        if p.type == "structural":
            keys.add(p.name)
    return keys


def format_structural_actions_nl(action: Dict[str, Any], cfg: Any | None = None) -> str:
    """Write this step's structural actions as a bullet list for the prompt.

    Example output:

        Structural actions this step:
        - apply_to_job
            company: "Acme"
            role: "intern"

    Returns an empty string when the action has no structural actions.
    """
    structural_list = extract_structural_actions_list(action, cfg)
    if not structural_list:
        return ""
    lines = ["Structural actions this step:"]
    for name, args in structural_list:
        # The agent wrote these values, so they are written out as JSON.
        # Why: JSON puts text in quotes and escapes line breaks.
        # So the agent's text cannot break out of the list and pretend to be
        # instructions from the engine.
        # If the only argument is a single chosen value (`_selection_value`),
        # it goes on the same line as the action name.
        sel = args.get("_selection_value") if isinstance(args, dict) else None
        if sel is not None and len(args) == 1:
            lines.append(f"- {_render_name(name)}: {_render_value(sel)}")
            continue
        lines.append(f"- {_render_name(name)}")
        for key, value in args.items():
            if key == "_selection_value":
                continue
            lines.append(f"    {_render_name(key)}: {_render_value(value)}")
    return "\n".join(lines)


def _render_value(value: Any) -> str:
    """Write one agent-written value as JSON, for the prompt. Anything JSON cannot hold is turned into text."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _render_name(name: Any) -> str:
    """Write an action or argument name for the prompt.

    A plain name, such as `apply_to_job`, is written as is.
    Anything else is put in quotes, for the same safety reason as `_render_value`.
    """
    text = str(name)
    return text if text.isidentifier() else json.dumps(text, ensure_ascii=False)


def _matches(row: Any, match: Dict[str, Any]) -> bool:
    """True if `row` is a dict that has every key in `match`, with the same value."""
    if not isinstance(row, dict) or not isinstance(match, dict):
        return False
    return all(row.get(k) == v for k, v in match.items())


def _apply_list_patch_ops(
    current: list, ops: list, factor: str, warnings: list,
) -> None:
    """Edit the list `current` in place, one change ("op") at a time.

    A "list patch" changes a list factor without sending the whole list again.

    The kinds of op:
    - {"op": "append", "value": <row>}
        Add the row to the end.
    - {"op": "remove", "match": <some keys>}
        Remove every row that matches.
    - {"op": "update", "match": <some keys>, "set": <changed keys>}
        In every matching row, change those keys.
    - {"op": "replace", "match": <some keys>, "value": <row>}
        Swap every matching row for the new row.
    - {"op": "replace", "value": [<row>, ...]}
        Swap the whole list for the new list.

    A row "matches" when it has every key in `match`, with the same value.

    A bad op is skipped, and a note is added to `warnings`. Nothing is raised.
    """
    for op in ops:
        if not isinstance(op, dict):
            warnings.append(f"list_patches_invalid_op_shape:{factor}")
            continue
        kind = op.get("op")
        # An op with no "op" key, but with "match" and "patch" (or "set"),
        # is treated as an "update".
        # Why: the model clearly meant to change a row. Do not throw that away.
        if kind is None and isinstance(op.get("match"), dict):
            if isinstance(op.get("patch"), dict):
                op = dict(op)
                op["op"] = "update"
                op["set"] = op.pop("patch")
                kind = "update"
            elif isinstance(op.get("set"), dict):
                op = dict(op)
                op["op"] = "update"
                kind = "update"
        if kind == "append":
            value = op.get("value")
            if value is None:
                warnings.append(f"list_patches_append_missing_value:{factor}")
                continue
            current.append(value)
        elif kind == "remove":
            match = op.get("match")
            if not isinstance(match, dict):
                warnings.append(f"list_patches_remove_missing_match:{factor}")
                continue
            current[:] = [row for row in current if not _matches(row, match)]
        elif kind == "update":
            match = op.get("match")
            update_set = op.get("set")
            if not isinstance(match, dict) or not isinstance(update_set, dict):
                warnings.append(f"list_patches_update_invalid:{factor}")
                continue
            for i, row in enumerate(current):
                if _matches(row, match):
                    new_row = dict(row) if isinstance(row, dict) else {}
                    new_row.update(update_set)
                    current[i] = new_row
        elif kind == "replace":
            match = op.get("match")
            value = op.get("value")
            if isinstance(value, list) and match is None:
                current[:] = value
                continue
            if not isinstance(match, dict) or value is None:
                warnings.append(f"list_patches_replace_invalid:{factor}")
                continue
            for i, row in enumerate(current):
                if _matches(row, match):
                    current[i] = value
        else:
            warnings.append(f"list_patches_unknown_op:{factor}:{kind!r}")


def apply_state_delta_key_aliases(deltas: Dict[str, Any], aliases: Dict[str, str] | None) -> None:
    """Swap other names for the real factor names in `deltas`. Changes `deltas` in place.

    `aliases` maps another name to the real name.
    It comes from the environment's `dynamics.state_delta_key_aliases` setting.

    If both names are in `deltas`, the real name's value is kept,
    and the other name is dropped.
    """
    if not aliases:
        return
    for old_k, new_k in aliases.items():
        if old_k not in deltas:
            continue
        if new_k not in deltas:
            deltas[new_k] = deltas.pop(old_k)
        else:
            del deltas[old_k]


def _retry_user_msg(error: ValueError) -> str:
    """Write the follow-up message that asks the model to send a whole new reply.

    It says what was wrong, and reminds the model of the required shape.
    """
    return (
        f"Your previous response was invalid: {error}. "
        "Re-emit exactly one COMPLETE, compact JSON wrapper object, beginning "
        "with `{` and ending with `}`. The response must include every required "
        "top-level field from your system prompt's output contract, including "
        "`state_deltas`; do not omit any field just because it was not mentioned "
        "in the error. Do not return only a single event row, last_events row, "
        "list patch row, or other nested object. Put public events inside the "
        "proper wrapper fields (for example `state_deltas.last_events` or the "
        "appropriate list patch), never as the top-level response. Use sparse "
        "updates and avoid re-emitting unchanged rows, but make sure every array "
        "and object you open is closed. Preserve "
        "correctly emitted external rows such as "
        "application_decisions, competition_results, evaluations, "
        "return_offers, and terminal_scores; change only what the error calls out."
    )


def _retry_assistant_context(content: str) -> str:
    """Return what to show as the model's earlier reply, before asking it to retry.

    - A short reply is shown as is.
    - A reply that mentions `state_deltas`, or is longer than 4,000 characters,
      is swapped for a short note.

    Why: if the model sees its own broken reply, it tends to copy the same broken shape.
    """
    marker = '"state_deltas"' in content or "'state_deltas'" in content
    if marker or len(content) > 4000:
        return (
            "[Previous response omitted here because it was invalid JSON or the "
            "wrong top-level shape. Do not copy its formatting. Reconstruct the "
            "answer from the original state/action and the correction request.]"
        )
    return content


def _scoped_retry_user_msg(error: ValueError, request_ids: set[str]) -> str:
    """Write a retry message that asks the model to redo only some fields.

    `request_ids` names the fields to redo.
    The engine keeps the rest of the earlier reply, and adds the new fields to it.
    """
    return (
        f"A previous judgment failed semantic validation: {error}. "
        f"Regenerate only these literal repair fields: {sorted(request_ids)}. "
        "The engine retained every other judgment and will merge this repair. "
        "Return only the JSON object required by the repair schema."
    )


# ── Reading factor rules from state.yaml ───────────────────────────

@dataclass
class _FactorSets:
    """The rules for how each state factor may change, read from `state.yaml`."""

    # Outcome factors. Code decides these, not the model.
    outcome: set = field(default_factory=set)
    # Factors the engine's own code sets. The model's values for them are ignored.
    engine_managed: set = field(default_factory=set)
    # Factors that may only go up (marked `ratchet`).
    nondecreasing: set = field(default_factory=set)
    # Factor -> [lowest, highest] allowed value.
    ranges: Dict[str, list] = field(default_factory=dict)
    # Factor -> the group it belongs to.
    groups: Dict[str, str] = field(default_factory=dict)
    # Factor -> how it is updated, such as "delta", "absolute", "engine", or "resolver".
    update_modes: Dict[str, str] = field(default_factory=dict)
    # Factor -> the most it may change in one step.
    max_step_delta: Dict[str, float] = field(default_factory=dict)
    # Factor -> the most it may change in step 1. Used instead of `max_step_delta` at step 1.
    first_step_max_step_delta: Dict[str, float] = field(default_factory=dict)
    # Factors checked for a level written in place of a delta (see `delta_guard`).
    level_guarded: set = field(default_factory=set)
    # A factor whose current value is below this is not checked as strictly. See `_level_emissions`.
    level_guard_min_level: float = 0.15
    # How many clear levels a reply needs before every look-alike is read as a level.
    level_guard_response_min: int = 2
    # Outside conditions the model may update, such as the job market (`dynamics: exogenous`).
    exogenous: set = field(default_factory=set)


def _derive_factor_sets(state_cfg: Dict[str, Any]) -> _FactorSets:
    """Read the update rules for every factor in `state_cfg`.

    For each factor it records:
    - its group and range,
    - its update mode,
    - the most it may change per step, and
    - whether it is an outcome, set by the engine, or never allowed to go down.

    How the update mode is picked, when `update_mode` is not written out
    (the first matching rule wins):
    1. `absolute: true`, or `update.mode` is set / absolute / fixed / derived -> "absolute".
    2. The engine owns the factor -> "engine".
    3. An outcome factor, or `dynamics: outcome_resolver` -> "resolver".
    4. Anything else -> "delta".
    """
    sets = _FactorSets()
    for f in state_cfg.get("factors", []):
        name = f.get("name")
        if not name:
            continue
        sets.groups[name] = f.get("group", "")
        if f.get("group", "") in ("outcomes", "outcome"):
            sets.outcome.add(name)
        # The engine owns a factor when either is true:
        # - `dynamics` is engine, engine_controlled, or postprocess, or
        # - `update.owner` is engine, derived, or fixed.
        # The model's values for these factors are ignored.
        _upd = f.get("update")
        _engine_owned = (
            f.get("dynamics") in {"engine", "engine_controlled", "postprocess"}
            or (isinstance(_upd, dict) and _upd.get("owner") in {"engine", "derived", "fixed"})
        )
        if _engine_owned:
            sets.engine_managed.add(name)
        if f.get("ratchet"):
            sets.nondecreasing.add(name)
        update_mode = f.get("update_mode")
        if not update_mode:
            # A nested `update.mode` of set, absolute, fixed, or derived means
            # the model writes the new value, not a change.
            _nested_mode = _upd.get("mode") if isinstance(_upd, dict) else None
            if f.get("absolute") or _nested_mode in ("set", "absolute", "fixed", "derived"):
                update_mode = "absolute"
            elif _engine_owned:
                update_mode = "engine"
            elif f.get("group", "") in ("outcomes", "outcome") or f.get("dynamics") == "outcome_resolver":
                update_mode = "resolver"
            else:
                update_mode = "delta"
        sets.update_modes[name] = str(update_mode)
        if "max_step_delta" in f:
            try:
                sets.max_step_delta[name] = float(f["max_step_delta"])
            except (TypeError, ValueError):
                pass
        # Step 1 may allow a bigger change, for a factor whose starting value
        # is only a guess. For example, GPA before any college term.
        if "first_step_max_step_delta" in f:
            try:
                sets.first_step_max_step_delta[name] = float(f["first_step_max_step_delta"])
            except (TypeError, ValueError):
                pass
        rng = f.get("range")
        if rng and len(rng) >= 2:
            try:
                sets.ranges[name] = [float(rng[0]), float(rng[1])]
            except (TypeError, ValueError):
                pass  # The range lists choices, not numbers. Skip it.
    _apply_delta_guard(sets, state_cfg)
    _apply_exogenous_cap(sets, state_cfg)
    return sets


# The default limit on how much an exogenous factor may change in one step.
# "Exogenous" means an outside condition, such as market strength or the funding climate.
# These change slowly.
EXOGENOUS_MAX_STEP_DELTA = 0.05


def _apply_exogenous_cap(sets: _FactorSets, state_cfg: Dict[str, Any]) -> None:
    """Limit how much each exogenous factor may change in one step.

    Applies to factors that are continuous, marked `dynamics: exogenous`,
    and updated by delta (and are not outcomes or engine-owned).

    - The limit is `delta_guard.exogenous_max_step_delta`. The default is 0.05.
    - A factor's own `max_step_delta` wins over that limit.
    - These factors are also checked for levels. See `_level_emissions`.
    """
    guard = state_cfg.get("delta_guard")
    guard = guard if isinstance(guard, dict) else {}
    cap = float(guard.get("exogenous_max_step_delta", EXOGENOUS_MAX_STEP_DELTA))
    for f in state_cfg.get("factors", []):
        name = f.get("name")
        if (
            not name
            or f.get("type") != "continuous"
            or f.get("dynamics") != "exogenous"
            or sets.update_modes.get(name) != "delta"
            or name in sets.outcome
            or name in sets.engine_managed
        ):
            continue
        sets.exogenous.add(name)
        sets.level_guarded.add(name)
        sets.max_step_delta.setdefault(name, cap)


def _apply_delta_guard(sets: _FactorSets, state_cfg: Dict[str, Any]) -> None:
    """Set default per-step limits for continuous factors the model updates.

    Reads the `delta_guard` section of `state.yaml`. Does nothing if there is none.

    Applies to factors that are continuous, marked `dynamics: dynamic`,
    and updated by delta (and are not outcomes or engine-owned).

    - `default_max_step_delta` is the limit for all of them.
    - `group_max_step_delta` sets a different limit for one group.
    - A factor's own `max_step_delta` wins over both.
    - These factors are also checked for levels. See `_level_emissions`.

    It also reads two settings for that check: `min_level` and `response_min_levels`.
    """
    guard = state_cfg.get("delta_guard")
    if not isinstance(guard, dict):
        return
    default = guard.get("default_max_step_delta")
    by_group = guard.get("group_max_step_delta") or {}
    sets.level_guard_min_level = float(guard.get("min_level", sets.level_guard_min_level))
    sets.level_guard_response_min = int(
        guard.get("response_min_levels", sets.level_guard_response_min))
    for f in state_cfg.get("factors", []):
        name = f.get("name")
        if (
            not name
            or f.get("type") != "continuous"
            or f.get("dynamics") != "dynamic"
            or sets.update_modes.get(name) != "delta"
            or name in sets.outcome
            or name in sets.engine_managed
        ):
            continue
        sets.level_guarded.add(name)
        if name in sets.max_step_delta:
            continue
        cap = by_group.get(f.get("group", ""), default)
        if cap is not None:
            sets.max_step_delta[name] = float(cap)


# ── Dynamics model ─────────────────────────────────────────────────

# Factor type names that mean "a number".
_NUMERIC_FACTOR_TYPES = frozenset({"continuous", "integer", "int", "float", "number"})
# Factor type names that mean "one choice from a list".
_CATEGORICAL_FACTOR_TYPES = frozenset({"enum", "categorical"})


class LLMDynamicsModel:
    """Uses an LLM to work out the next state after each action.

    The env plugin can plug in hooks when this class is created:
    - `transition_validator`: rejects a bad next state, by raising ValueError.
    - `response_format`: the JSON shape the model must reply in.
    - `response_adapter`: reshapes the reply before its extra fields are checked.
    - `retry_scope_builder`, `retry_output_merger`, `retry_message_adapter`:
      on a retry, ask the model to redo only the fields that failed.
    - `prompt_state_transform`, `prompt_action_transform`, `prompt_context_builder`:
      change what the prompt shows.

    Other settings:
    - `result_only`: the model does not change the state. It only sends extra fields.
    - `fail_on_invalid_response`: raise an error instead of keeping the old state.
    - `compact_prompt_json`: write JSON in the prompt without spaces and line breaks.
    - `max_attempts`: how many replies to ask for before giving up.

    It also counts tokens, calls, retries, and errors (the `total_*` fields).
    It records each step in `call_log`.
    """

    def __init__(
        self,
        dynamics_prompt: str,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.0,
        llm_client: Any = None,
        state_cfg: Dict[str, Any] | None = None,
        action_cfg: Dict[str, Any] | None = None,
        transition_validator: Any | None = None,
        *,
        output_contract: OutputContract | None = None,
        state_delta_key_aliases: Dict[str, str] | None = None,
        non_structural_action_heading: str = "Action parameters",
        response_format: Dict[str, Any] | Callable[[set[str] | None], Dict[str, Any] | None] | None = None,
        response_adapter: Callable[[Dict[str, Any]], Dict[str, Any]] | None = None,
        retry_scope_builder: Callable[[ValueError, Dict[str, Any]], set[str]] | None = None,
        retry_output_merger: Callable[[Dict[str, Any], Dict[str, Any], set[str]], Dict[str, Any]] | None = None,
        retry_message_adapter: Callable[[str], str] | None = None,
        result_only: bool = False,
        fail_on_invalid_response: bool = False,
        compact_prompt_json: bool = False,
        prompt_state_transform: Callable[[Dict[str, Any]], Dict[str, Any]] | None = None,
        prompt_action_transform: Callable[[Dict[str, Any]], Dict[str, Any]] | None = None,
        prompt_context_builder: Callable[[Dict[str, Any], Dict[str, Any], int, Any], str] | None = None,
        max_attempts: int = 3,
    ):
        self.model = model
        self.temperature = temperature
        self._client = llm_client
        self._transition_validator = transition_validator
        self._response_format = response_format
        self._response_adapter = response_adapter
        self._retry_scope_builder = retry_scope_builder
        self._retry_output_merger = retry_output_merger
        self._retry_message_adapter = retry_message_adapter or (lambda text: text)
        self._result_only = bool(result_only)
        self._fail_on_invalid_response = bool(fail_on_invalid_response)
        self._compact_prompt_json = bool(compact_prompt_json)
        self._prompt_state_transform = prompt_state_transform
        self._prompt_action_transform = prompt_action_transform
        self._output_contract = output_contract
        self._prompt_context_builder = prompt_context_builder
        self.max_attempts = max(1, int(max_attempts))
        # One record per step: the prompt, the reply, and the result.
        self.call_log: List[Dict[str, Any]] = []
        # Running totals, for cost and reliability reports.
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cache_read_tokens: int = 0
        self.total_cache_creation_tokens: int = 0
        self.total_latency_s: float = 0.0
        self.total_api_calls: int = 0
        self.total_retries: int = 0
        # True while the reply from the last allowed try is being checked.
        # A hook can read this, for example to be less strict on the last try.
        self.is_final_attempt: bool = False
        self.total_api_errors: int = 0
        self.total_failed_transitions: int = 0

        self._parsed_action_cfg: ActionConfig | None = (
            ActionConfig.from_dict(action_cfg) if action_cfg else None
        )
        self._structural_slot_keys = structural_slot_keys(self._parsed_action_cfg)
        self._state_delta_key_aliases: Dict[str, str] = dict(state_delta_key_aliases or {})
        self._non_structural_action_heading = non_structural_action_heading

        # Read the update rules for every factor. See `_FactorSets` for what each one means.
        sets = _derive_factor_sets(state_cfg or {})
        self._outcome_factors = sets.outcome
        self._engine_managed_factors = sets.engine_managed
        self._nondecreasing_factors = sets.nondecreasing
        self._factor_ranges = sets.ranges
        self._factor_groups = sets.groups
        self._factor_types = {
            f["name"]: f.get("type")
            for f in (state_cfg or {}).get("factors", [])
            if f.get("name")
        }
        self._factor_specs = {
            f["name"]: f
            for f in (state_cfg or {}).get("factors", [])
            if f.get("name")
        }
        self._factor_update_modes = sets.update_modes
        self._max_step_delta = sets.max_step_delta
        self._first_step_max_step_delta = sets.first_step_max_step_delta
        self._level_guarded = sets.level_guarded
        self._level_guard_min_level = sets.level_guard_min_level
        self._level_guard_response_min = sets.level_guard_response_min
        self._exogenous_factors = sets.exogenous
        # The step being worked on. Used to pick the step-1 change limits.
        self._current_step: int | None = None
        # Factors marked `dynamics: fixed`. They never change, so they are left out of the prompt.
        self._fixed_factors: set = {
            f["name"] for f in (state_cfg or {}).get("factors", [])
            if f.get("dynamics") == "fixed"
        }
        # Factor groups hidden from the dynamics prompt. With no state config, just "outcomes".
        self._prompt_hidden_groups = (
            get_hidden_groups(state_cfg, audience="dynamics_prompt") if state_cfg
            else {"outcomes"}
        )
        self.system_prompt = dynamics_prompt or ""

    # ── Public API ────────────────────────────────────────────────

    def compute_transition(
        self, state: Dict[str, Any], action: Dict[str, Any], step: int,
        time_step_labels: Dict[int, str] | None = None,
    ) -> Dict[str, Any]:
        """Run one step of dynamics, and return the result.

        Returns a dict with:
        - `next_state`: the new state.
        - `rarity_label`: the model's label for how unusual this step's outcome was.
        - `dynamics_meta`: the reply's other fields, plus a `warnings` list.

        What happens when things go wrong:
        - No valid reply, or some other error: the old state is kept unchanged.
          A `dynamics_failure` note is added to `dynamics_meta`.
          But if `fail_on_invalid_response` is set, it raises an error instead.
        - A crashed env hook, or a reply that failed every retry
          with `fail_on_invalid_response` set: always raises.

        Each call adds one record to `call_log`.
        """
        if self._client is None:
            raise RuntimeError("No LLM client configured. Set llm_client in constructor.")

        parsed = None
        response = None
        failure_meta: Dict[str, Any] | None = None
        try:
            parsed, response = self._call_with_retry(state, action, step, time_step_labels)
            if parsed is None:
                if self._fail_on_invalid_response:
                    raise DynamicsResponseValidationError(
                        "dynamics returned no valid transition after retry attempts"
                    )
                failure_meta = {
                    "type": "api_failure" if response is None else "parse_failure",
                    "step": step,
                    "message": "dynamics returned no valid transition after retry attempts",
                }
                parsed = {
                    "next_state": dict(state),
                    "rarity_label": None,
                    "dynamics_meta": {},
                }

            self._validate_transition(state, parsed.get("next_state", {}))
        except (DynamicsResponseValidationError, DynamicsEnvHookError):
            raise
        except Exception as e:
            if self._fail_on_invalid_response:
                raise
            logger.error(f"Dynamics failed at step {step}: {e}. Carrying state forward.")
            failure_meta = {
                "type": "exception",
                "step": step,
                "message": str(e),
            }
            parsed = {
                "next_state": dict(state),
                "rarity_label": None,
                "dynamics_meta": {},
            }

        # Build the record for `call_log`, and the final `dynamics_meta`.
        raw = extract_json(response.content) if response is not None else {}
        try:
            user_msg = self._format_user_message(state, action, step, time_step_labels)
        except Exception:
            user_msg = ""
        # The reply's extra fields: the checked ones if we have them,
        # otherwise every field of the raw reply except `state_deltas`.
        if parsed is not None and "dynamics_meta" in parsed:
            passthrough_meta = dict(parsed.get("dynamics_meta") or {})
        else:
            passthrough_meta = {k: v for k, v in raw.items() if k != "state_deltas"}
        # Join the warnings from the reply and from reading it into one list.
        meta_warnings = passthrough_meta.pop("warnings", [])
        if not isinstance(meta_warnings, list):
            meta_warnings = []
        parsed_warnings = (parsed or {}).get("warnings", [])
        if not isinstance(parsed_warnings, list):
            parsed_warnings = []
        if failure_meta is not None:
            passthrough_meta["dynamics_failure"] = failure_meta
            parsed_warnings = parsed_warnings + [f"dynamics_failure:{failure_meta['type']}"]
        dynamics_meta = {
            **passthrough_meta,
            "warnings": meta_warnings + parsed_warnings,
        }
        self.call_log.append({
            "step": step, "input_state": state, "action": action,
            "output": parsed,
            "reasoning": raw.get("reasoning") or raw.get("tier_reasoning") or "",
            "raw_response": response.content if response is not None else "",
            "system_prompt": self.system_prompt,
            "user_message": user_msg,
            "dynamics_meta": dynamics_meta,
        })
        return {**parsed, "dynamics_meta": dynamics_meta}

    # ── LLM call orchestration ────────────────────────────────────

    def _chat_with_backoff(
        self,
        messages: List[Dict[str, Any]],
        response_format: Dict[str, Any] | None,
        step: int,
    ) -> Any:
        """Send one request. If the API fails, wait and try again, waiting longer each time.

        - The LLM client already retries short errors by itself.
          This loop waits much longer (30 s, then 60 s, then 120 s) to wait out an outage.
        - API errors have their own limit, `_MAX_API_ATTEMPTS`.
          Why: an outage should not use up the tries meant for bad replies.
        - When the limit is reached: raise `DynamicsAPIError` if
          `fail_on_invalid_response` is set. Otherwise return None.

        Returns the provider's response.
        """
        for api_attempt in range(_MAX_API_ATTEMPTS):
            self.total_api_calls += 1
            started = time.monotonic()
            try:
                if response_format is not None:
                    response = self._client.chat(messages, response_format=response_format)
                else:
                    response = self._client.chat(messages)
            except Exception as e:
                self.total_latency_s += time.monotonic() - started
                self.total_api_errors += 1
                last = api_attempt == _MAX_API_ATTEMPTS - 1
                if last:
                    self.total_failed_transitions += 1
                    if self._fail_on_invalid_response:
                        raise DynamicsAPIError(
                            f"dynamics API failed at step {step} after "
                            f"{_MAX_API_ATTEMPTS} attempts: {e}"
                        ) from e
                    logger.warning(
                        f"Dynamics API error at step {step} attempt {api_attempt+1}: {e}. "
                        "Carrying state forward."
                    )
                    return None
                delay = min(
                    _API_RETRY_MAX_DELAY_S,
                    _API_RETRY_BASE_DELAY_S * (2 ** api_attempt),
                )
                logger.warning(
                    f"Dynamics API error at step {step} attempt {api_attempt+1}: {e}. "
                    f"Retrying in {delay:.0f}s..."
                )
                time.sleep(delay)
                continue
            self.total_latency_s += time.monotonic() - started
            return response
        return None

    def _call_with_retry(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        labels: Any,
    ) -> Tuple[Dict[str, Any] | None, Any]:
        """Ask the model for a valid reply, up to `max_attempts` times.

        Each try:
        1. Send the messages. (API errors are retried inside `_chat_with_backoff`.)
        2. Read the reply into a next state.
        3. Check the reply's extra fields against the output contract.
        4. Run the env's `transition_validator`, if there is one.
        If every step passes, return the result.

        If a step fails with a bad reply, ask again. The retry message asks for either:
        - only the fields that failed, when `retry_scope_builder` names some.
          The new fields are then merged into the earlier reply with `retry_output_merger`.
        - or a whole new reply.

        If an env hook crashes with anything other than ValueError, that is a bug
        in the env's code. It raises `DynamicsEnvHookError` and is not retried.

        Returns (the result, or None if every try failed; the last response).
        If the API failed for good, returns (None, None).
        """
        self._current_step = step
        user_msg = self._format_user_message(state, action, step, labels)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        # The first two messages. Each retry starts again from these.
        base_messages = list(messages)
        response = None
        # For a partial retry: the earlier reply, and the fields being redone.
        # Both are None for a full retry.
        repair_base_raw: Dict[str, Any] | None = None
        repair_ids: set[str] | None = None
        for attempt in range(self.max_attempts):
            if attempt:
                self.total_retries += 1
            self.is_final_attempt = attempt == self.max_attempts - 1
            # The response format may depend on which fields are being redone.
            response_format = (
                self._response_format(repair_ids)
                if callable(self._response_format)
                else self._response_format
            )
            response = self._chat_with_backoff(messages, response_format, step)
            if response is None:
                return None, None
            self.total_input_tokens += response.input_tokens
            self.total_output_tokens += response.output_tokens
            self.total_cache_read_tokens += getattr(response, "cache_read_tokens", 0) or 0
            self.total_cache_creation_tokens += (
                getattr(response, "cache_creation_tokens", 0) or 0
            )
            raw: Dict[str, Any] = {}
            # True while an env hook is running.
            # During a hook, only a ValueError means "the reply is bad".
            # Any other error from a hook is a bug in the env's code.
            in_hook = False
            try:
                raw = extract_json(response.content)
                # For a partial retry, merge the redone fields into the earlier reply.
                if repair_base_raw is not None and repair_ids is not None:
                    if self._retry_output_merger is None:
                        raise ValueError("scoped repair has no output merger")
                    in_hook = True
                    raw = self._retry_output_merger(repair_base_raw, raw, repair_ids)
                    in_hook = False
                effective_content = (
                    json.dumps(raw, separators=(",", ":"))
                    if repair_base_raw is not None
                    else response.content
                )
                parsed = self._parse_response(
                    effective_content, state, response_format=response_format
                )
                in_hook = True
                adapted_raw = self._response_adapter(raw) if self._response_adapter else raw
                in_hook = False
                parsed["dynamics_meta"] = self._build_dynamics_meta(adapted_raw)
                if self._transition_validator is not None:
                    in_hook = True
                    self._transition_validator(
                        state, parsed.get("next_state", {}), action, step,
                        dynamics_meta=parsed.get("dynamics_meta") or {},
                    )
                    in_hook = False
                return parsed, response
            except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
                if in_hook and not isinstance(exc, ValueError):
                    logger.error(
                        f"Env dynamics hook raised at step {step}: {exc!r}", exc_info=True,
                    )
                    raise DynamicsEnvHookError(
                        f"env dynamics hook raised at step {step}: {exc!r}"
                    ) from exc
                # A badly shaped reply can raise TypeError or KeyError while it is read.
                # For example, a row that is not a dict.
                # Retry it like any other bad reply, instead of crashing.
                e = exc if isinstance(exc, ValueError) else ValueError(
                    f"malformed dynamics response ({type(exc).__name__}: {exc})"
                )
                last = attempt == self.max_attempts - 1
                logger.warning(
                    f"Dynamics parse error at step {step} attempt {attempt+1}: {e}. "
                    + ("Carrying state forward." if last else "Retrying...")
                )
                if not last:
                    # Build the next try's messages.
                    # A partial retry if the env names fields to redo, a full retry otherwise.
                    scope = self._retry_scope_builder(e, raw) if self._retry_scope_builder else set()
                    if scope:
                        repair_base_raw = deepcopy(raw)
                        repair_ids = set(scope)
                        messages = base_messages + [{
                            "role": "user",
                            "content": self._retry_message_adapter(
                                _scoped_retry_user_msg(e, repair_ids)
                            ),
                        }]
                    else:
                        repair_base_raw = None
                        repair_ids = None
                        messages = base_messages + [
                            {
                                "role": "assistant",
                                "content": _retry_assistant_context(response.content),
                            },
                            {"role": "user", "content": self._retry_message_adapter(
                                _retry_user_msg(e)
                            )},
                        ]
                elif self._fail_on_invalid_response:
                    self.total_failed_transitions += 1
                    raise DynamicsResponseValidationError(str(e)) from exc
        return None, response

    def _build_dynamics_meta(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Check and clean up the reply's fields other than `state_deltas`.

        Uses the env's output contract, if there is one (see `runtime/output_contract.py`).
        Any `warnings` field the model wrote is dropped.
        Raises ValueError if the contract finds an error, so the reply is retried.
        """
        meta = {k: v for k, v in (raw or {}).items() if k != "state_deltas"}
        meta.pop("warnings", None)
        if self._output_contract is None:
            return meta
        result = self._output_contract.normalize_payload(meta)
        if has_errors(result.issues):
            detail = "; ".join(str(item) for item in result.issues if item.is_error)
            raise ValueError(f"output contract violations: {detail}")
        meta.update(result.payload)
        return meta

    # ── Building the prompt ───────────────────────────────────────

    def _should_include_in_prompt(self, name: str) -> bool:
        """True if the factor `name` should appear in the prompt's state.

        Left out: factors in hidden groups, and factors marked `dynamics: fixed`.
        """
        group = self._factor_groups.get(name, "")
        if group in self._prompt_hidden_groups:
            return False
        if name in self._fixed_factors:
            return False
        return True

    def _format_user_message(
        self, state: Dict[str, Any], action: Dict[str, Any], step: int,
        labels: Any = None,
    ) -> str:
        """Write the user message for one step.

        It holds, in this order:
        1. The step number and its label.
        2. Extra env text that goes before the state (if any).
        3. The visible state, as JSON.
        4. Extra env text that goes after the state (if any).
        5. The structural actions, as plain text.
        6. The other action fields, as JSON.

        The env's `prompt_context_builder` hook can return either:
        - text, which goes after the state, or
        - a dict with "prepend" and "append" text,
          and "state_overrides" to change values in the visible state.
        """
        prompt_state = dict(state)
        if self._prompt_state_transform is not None:
            prompt_state = self._prompt_state_transform(prompt_state)
        visible_state = {
            k: v for k, v in prompt_state.items()
            if self._should_include_in_prompt(k)
        }
        visible_action = (
            self._prompt_action_transform(action)
            if self._prompt_action_transform is not None
            else action
        )
        prepend_extra = ""
        append_extra = ""
        if self._prompt_context_builder is not None:
            extra = self._prompt_context_builder(state, action, step, labels)
            if isinstance(extra, dict):
                state_overrides = extra.get("state_overrides")
                if isinstance(state_overrides, dict):
                    visible_state.update(state_overrides)
                prepend_extra = str(extra.get("prepend", "") or "")
                append_extra = str(extra.get("append", "") or "")
            elif extra:
                append_extra = str(extra)
        # The step number shown counts from 1.
        # Why: it keeps prompt math simple, such as "expires_at_step = current_step + 1".
        # The labels list counts from 0, so step 1 uses labels[0].
        labels_idx = step - 1
        step_label = (f" ({labels[labels_idx]})"
                      if isinstance(labels, list) and 0 <= labels_idx < len(labels) else "")
        # Structural actions are shown as text below, so leave them out here.
        skip = self._structural_slot_keys
        action_for_json = {
            k: v for k, v in visible_action.items()
            if k not in skip
        }
        structural_nl = format_structural_actions_nl(visible_action, self._parsed_action_cfg)

        json_options = {"separators": (",", ":")} if self._compact_prompt_json else {"indent": 2}

        parts = [f"Step {step}{step_label}\n"]
        if prepend_extra:
            parts.append("\n" + prepend_extra.rstrip() + "\n")
        parts.append(
            "\nCurrent state:\n"
            f"```json\n{json.dumps(visible_state, **json_options)}\n```\n"
        )
        if append_extra:
            parts.append(append_extra.rstrip() + "\n")
        if structural_nl:
            parts.append(structural_nl + "\n")
        parts.append(
            f"{self._non_structural_action_heading}:\n```json\n"
            f"{json.dumps(action_for_json, **json_options)}\n```"
        )
        return "\n".join(parts)

    # ── Reading the reply ─────────────────────────────────────────

    def _level_emissions(
        self, deltas: Dict[str, Any], prev_state: Dict[str, Any]
    ) -> set:
        """Find factors where the model wrote the new level instead of the change.

        The problem: the model should write a change, such as +0.05.
        Sometimes it writes the new value instead, such as 0.65.
        Adding 0.65 to the old value would be far too much.

        Returns the factors whose value should be read as a level.
        Only factors in `level_guarded` are checked, and only positive numbers.

        Words used here:
        - "Look-alike": the value is close to the current level
          (they differ by no more than half of the value).
          So it looks more like a level than a change.
        - "Clear level": a look-alike that is also bigger than the factor's
          per-step limit, while the current level is at least `min_level`.
          For an exogenous factor, any look-alike bigger than the limit is clear.

        The rules:
        1. A clear level at or above the current level is always read as a level.
        2. Other look-alikes (including clear levels below the current level)
           are read as levels only if the reply has at least
           `response_min_levels` clear levels in total.
           Why: reading one lone value below the current level as a level
           would turn a gain into a loss.

        Look-alikes that are kept as changes are saved in
        `_unresolved_level_lookalikes`, so a warning can be added.

        Example: current level 0.60, value 0.65, limit 0.05.
        0.65 is close to 0.60 and bigger than 0.05, so it is a clear level.
        It is read as a change of +0.05.
        """
        clear: set = set()
        clear_below: set = set()
        ambiguous: set = set()
        for k, v in deltas.items():
            if k not in self._level_guarded:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                continue
            old = prev_state.get(k)
            if isinstance(old, bool) or not isinstance(old, (int, float)) or old <= 0:
                continue
            if abs(v - old) > 0.5 * v:
                continue
            cap = self._max_step_delta.get(k)
            if cap is not None and v > cap and (
                old >= self._level_guard_min_level or k in self._exogenous_factors
            ):
                exogenous = k in self._exogenous_factors
                (clear if v >= old or exogenous else clear_below).add(k)
            else:
                ambiguous.add(k)
        if len(clear) + len(clear_below) >= self._level_guard_response_min:
            self._unresolved_level_lookalikes = set()
            return clear | clear_below | ambiguous
        # Keep these as changes, but warn about them.
        # Why: otherwise a level on a factor still under `min_level` would go unnoticed.
        self._unresolved_level_lookalikes = ambiguous | clear_below
        return clear

    def _parse_response(
        self,
        content: str,
        prev_state: Dict[str, Any],
        *,
        response_format: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Turn the reply's `state_deltas` into the next state.

        Steps:
        1. Find `state_deltas` in the reply. It may be missing:
           - If the reply's keys are all factor names, they are used as the deltas.
           - If the response format makes `state_deltas` optional, there are no changes.
           - Otherwise it is an error.
        2. Flatten {group: {factor: delta}} into {factor: delta}.
        3. Swap other factor names for the real ones.
        4. Find values that are levels written in place of changes.
        5. Apply each delta. See the rules below.
        6. Apply `list_patches`, which edit list factors.

        Rules for each delta:
        - Only factors that changed need to appear. Others keep their value.
        - Outcome factors, engine-owned factors, and names starting with `_` are skipped.
        - A value of the wrong type is skipped, with a warning.
        - Text, True/False, and lists replace the old value.
        - A dict replaces the old value, but only for a "dict" or "object" factor.
        - A number is added to the old value ("absolute" mode: it replaces it).
          Then the change is kept within the per-step limit,
          and the result is kept within the factor's range.

        Watch out: a numeric factor with no `range` in `state.yaml` is kept
        between 0 and 1. A factor like a dollar amount needs a `range`.

        Raises ValueError when the reply has the wrong shape, so it is retried.
        Returns `next_state`, `rarity_label`, and `warnings`.
        """
        raw = extract_json(content)
        # In result-only mode, the state never changes here.
        if self._result_only:
            if "state_deltas" in raw:
                raise ValueError("result-only dynamics must not emit state_deltas")
            return {
                "next_state": dict(prev_state),
                "rarity_label": raw.get("rarity_label"),
                "warnings": [],
            }
        if "state_deltas" not in raw:
            response_schema = (
                response_format.get("schema")
                if isinstance(response_format, dict)
                else None
            )
            if '"state_deltas"' in content or "'state_deltas'" in content:
                raise ValueError(
                    "Response appears to contain a `state_deltas` wrapper, but "
                    "the top-level JSON object was malformed, truncated, or "
                    "not closed. Return one compact complete wrapper object; "
                    "do not return a nested event/list-patch row."
                )
            # The model may skip the wrapper and send {factor: delta} directly.
            # Accept that if every key is a factor name or a known extra field.
            _meta = {"reasoning", "rarity_label", "changed_factors", "narrative", "summary"}
            _known = set(prev_state.keys()) | _meta
            if raw and all(k in _known for k in raw):
                raw = {
                    "state_deltas": {k: v for k, v in raw.items() if k not in _meta},
                    "rarity_label": raw.get("rarity_label"),
                    "reasoning": raw.get("reasoning", ""),
                }
            elif isinstance(response_schema, dict) and "state_deltas" not in (
                response_schema.get("required") or []
            ):
                # The response format makes `state_deltas` optional. So: no changes.
                raw["state_deltas"] = {}
            else:
                raise ValueError(
                    f"Response missing required 'state_deltas' key. "
                    f"Got keys: {list(raw.keys())[:10]}. "
                    f"Raw (truncated): {content[:300]}"
                )

        raw_deltas = raw["state_deltas"]
        null_deltas_warning = False
        if raw_deltas is None:
            # `"state_deltas": null` means "no changes". Do not crash on it.
            raw_deltas = {}
            null_deltas_warning = True
        if not isinstance(raw_deltas, dict):
            raise ValueError(
                "`state_deltas` must be a JSON object mapping factor names to "
                f"values; got {type(raw_deltas).__name__}. Return "
                '{"state_deltas": {...}} (use {} for no changes).'
            )
        deltas = dict(raw_deltas)
        # Flatten {group: {factor: delta}} into {factor: delta}.
        # Plain values next to the groups are kept.
        # A dict for a "dict" or "object" factor is a real value, so it is not flattened.
        # Watch out: factors of type "record" or "map" are not in that list.
        # Their dict value is flattened as if it were a group, and later rejected.
        if any(
            isinstance(v, dict)
            and self._factor_types.get(k) not in {"dict", "object"}
            for k, v in deltas.items()
        ):
            flat: dict = {}
            for k, v in deltas.items():
                if (
                    isinstance(v, dict)
                    and self._factor_types.get(k) not in {"dict", "object"}
                ):
                    flat.update(v)
                else:
                    flat[k] = v
            deltas = flat

        apply_state_delta_key_aliases(deltas, self._state_delta_key_aliases)

        absolute = dict(prev_state)
        warnings: list[str] = []
        if null_deltas_warning:
            warnings.append("state_deltas_null_treated_as_empty")
        # Find levels written in place of changes, and warn about unclear ones.
        level_keys = self._level_emissions(deltas, prev_state)
        warnings.extend(
            f"state_delta_possible_level:{k}:{deltas[k]:g}"
            for k in sorted(getattr(self, "_unresolved_level_lookalikes", ()))
        )
        for k, v in deltas.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if k in self._outcome_factors:
                continue  # Outcomes are decided by code in env.py.
            if k in self._engine_managed_factors:
                continue  # The engine sets these. Ignore the model's value.
            # Drop a value of the wrong type, and keep the old value, with a warning.
            # For example, NaN, "high", or [0.1] for a continuous factor.
            type_error = self._delta_type_error(k, v)
            if type_error:
                warnings.append(f"state_delta_type_rejected:{k}:{type_error}")
                continue
            if isinstance(v, (str, bool, list)):
                absolute[k] = v  # Text, True/False, or a list: use the new value as is.
                continue
            if isinstance(v, dict):
                if self._factor_types.get(k) in {"dict", "object"}:
                    absolute[k] = v
                else:
                    warnings.append(f"state_delta_dict_rejected:{k}")
                continue
            if not isinstance(v, (int, float)):
                continue
            # A number. With no range in state.yaml, the range is 0 to 1.
            lo, hi = self._factor_ranges.get(k, [0.0, 1.0])
            update_mode = self._factor_update_modes.get(k, "delta")
            old = prev_state.get(k)
            base = old if isinstance(old, (int, float)) and not isinstance(old, bool) else 0.0
            # The per-step limit. Step 1 may use a bigger one.
            max_delta = self._max_step_delta.get(k)
            if self._current_step == 1 and k in self._first_step_max_step_delta:
                max_delta = self._first_step_max_step_delta[k]
            # "Absolute" mode: the value is the new level.
            if update_mode == "absolute":
                new_val = float(v)
                if max_delta is not None and isinstance(old, (int, float)) and not isinstance(old, bool):
                    jump = abs(new_val - base)
                    if jump > max_delta:
                        # The new level jumps further than the limit allows.
                        # For a factor like GPA, models often write 0.0 or +0.02
                        # to mean "no change" or "a small change".
                        # So: a small value is read as a change.
                        # A big jump is rejected, and the old value is kept.
                        if abs(float(v)) <= max_delta:
                            new_val = base + float(v)
                            warnings.append(f"absolute_update_interpreted_as_delta:{k}")
                        else:
                            new_val = base
                            warnings.append(f"absolute_update_rejected:{k}")
                if self._factor_types.get(k) == "integer":
                    new_val = round(new_val)
                absolute[k] = max(lo, min(hi, new_val))
                continue
            # "Delta" mode: the value is a change.
            delta = v
            # A level written in place of a change: turn it into the change.
            if k in level_keys:
                delta = float(v) - base
                warnings.append(f"state_delta_level_interpreted:{k}:{v:g}->{delta:g}")
            # A factor that may only go up cannot go down.
            if k in self._nondecreasing_factors and delta < 0.0:
                logger.debug(f"Clamped nondecreasing delta {k}: {v:.4f} → 0.0")
                delta = 0.0
            # Keep the change within the per-step limit, in either direction.
            if max_delta is not None and abs(delta) > max_delta:
                clamped = math.copysign(max_delta, delta)
                kind = "exogenous_delta_clamped" if k in self._exogenous_factors else "state_delta_clamped"
                warnings.append(f"{kind}:{k}:{delta:g}->{clamped:g}")
                delta = clamped
            new_val = base + delta
            if not math.isfinite(new_val):
                warnings.append(f"state_delta_type_rejected:{k}:non-finite result")
                continue
            if self._factor_types.get(k) == "integer":
                new_val = round(new_val)
            absolute[k] = max(lo, min(hi, new_val))
            # Warn if the value had to be moved back inside its range.
            # A tiny rounding error at the edge, such as -8.7e-19 -> 0, does not count.
            if abs(absolute[k] - new_val) > _RANGE_CLAMP_TOLERANCE:
                warnings.append(f"state_delta_range_clamped:{k}:{new_val:g}->{absolute[k]:g}")

        # Apply `list_patches`, if the reply has them. See `_apply_list_patch_ops`.
        # Outcome and engine-owned factors are skipped.
        list_patches = raw.get("list_patches")
        if isinstance(list_patches, dict):
            for factor, ops in list_patches.items():
                if factor in self._outcome_factors or factor in self._engine_managed_factors:
                    continue
                if not isinstance(ops, list):
                    warnings.append(f"list_patches_invalid_ops:{factor}")
                    continue
                current = absolute.get(factor)
                if not isinstance(current, list):
                    current = []
                current = list(current)  # Work on a copy, so the old state is not changed.
                _apply_list_patch_ops(current, ops, factor, warnings)
                absolute[factor] = current

        return {
            "next_state": absolute,
            "rarity_label": raw.get("rarity_label"),
            "warnings": warnings,
        }

    def _delta_type_error(self, name: str, value: Any) -> str | None:
        """Say why `value` has the wrong type for the factor `name`.

        Returns None when the value is fine. Otherwise returns the reason, as text.

        The checks, by factor type:
        - A number type: must be a finite number. True and False are not numbers.
        - "enum" / "categorical": must be one of the allowed choices.
          The choices come from `values`, or from `range` if it lists text.
          With no list of choices, any text is fine.
        - "list" / "set": must be a list.
        - "bool" / "boolean": must be True or False.
        - "string" / "text" / "str": must be text.
        - "dict" / "object" / "record": must be a dict.
        - A factor not in `state.yaml`: anything is fine, but a number must be finite.
        """
        ftype = self._factor_types.get(name)
        spec = self._factor_specs.get(name) or {}
        if ftype in _NUMERIC_FACTOR_TYPES or (ftype is None and isinstance(value, (int, float))):
            if isinstance(value, bool) and ftype is not None:
                return "expected a number, got bool"
            if isinstance(value, bool):
                return None
            if not isinstance(value, (int, float)):
                return f"expected a number, got {type(value).__name__}"
            if not math.isfinite(float(value)):
                return f"expected a finite number, got {value!r}"
            return None
        if ftype in _CATEGORICAL_FACTOR_TYPES:
            allowed = spec.get("values")
            if allowed is None and isinstance(spec.get("range"), list) and not all(
                isinstance(x, (int, float)) for x in spec["range"]
            ):
                allowed = spec["range"]  # Some choice factors list their choices in `range`.
            if allowed:
                if isinstance(value, (str, int, float)) and not isinstance(value, bool) \
                        and value in allowed:
                    return None
                return f"{value!r} not in declared values {list(allowed)}"
            return None if isinstance(value, str) else f"expected a string, got {type(value).__name__}"
        if ftype in {"list", "set"}:
            return None if isinstance(value, list) else f"expected a list, got {type(value).__name__}"
        if ftype in {"bool", "boolean"}:
            return None if isinstance(value, bool) else f"expected bool, got {type(value).__name__}"
        if ftype in {"string", "text", "str"}:
            return None if isinstance(value, str) else f"expected a string, got {type(value).__name__}"
        if ftype in {"dict", "object", "record"}:
            return None if isinstance(value, dict) else f"expected an object, got {type(value).__name__}"
        return None

    def _validate_transition(self, old: Dict[str, Any], new: Dict[str, Any]) -> None:
        """Log a warning when a number moves more than 30% of its range in one step.

        It only writes to the log. It never changes the state.
        A factor with no range is measured against a range of 0 to 1.
        """
        for k, new_val in new.items():
            if isinstance(new_val, bool) or not isinstance(new_val, (int, float)):
                continue
            old_val = old.get(k, new_val)
            if isinstance(old_val, bool) or not isinstance(old_val, (int, float)):
                continue
            # Skip factors that may only go up. `_parse_response` already handles them.
            if k in self._nondecreasing_factors:
                continue
            lo, hi = self._factor_ranges.get(k, [0.0, 1.0])
            span = (hi - lo) or 1.0
            if abs(new_val - old_val) > 0.30 * span:
                logger.warning(f"{k} changed by {new_val - old_val:+.3f} (old={old_val:.3f})")
