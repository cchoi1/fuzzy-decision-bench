"""Turn an environment's `action.yaml` into a list of actions the model can read.

This list goes into the LLM agent's system prompt.
The code works for any environment.

`action.yaml` can describe actions in one of three ways.
This file has a writer for each:

- Flat schema: a single `parameters` list.
    See `render_structural_actions_section`.
- Grouped schema: a `groups` list.
    See `render_grouped_action_catalog`.
- Command schema: parameters whose `parameter_group` is "commands".
    See `render_command_batch_action_catalog`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Dict, Iterator, List, Tuple


def agent_visible_arguments(args: Any) -> List[Dict[str, Any]]:
    """Return only the arguments the agent should see.

    Two kinds of arguments are removed:
    - arguments marked `agent_visible: false`, and
    - arguments whose description starts with "Ignored", such as "Ignored; omit."

    Why remove the "Ignored" ones?
    The validator still accepts them, so old action files keep working.
    But we do not want to invite the agent to send them.
    """
    shown = []
    for a in args or []:
        if not isinstance(a, dict) or not a.get("agent_visible", True):
            continue
        if " ".join(str(a.get("description") or "").split()).lower().startswith("ignored"):
            continue
        shown.append(a)
    return shown


def argument_constraint(a: Dict[str, Any]) -> str:
    """Describe, in a few words, which values an argument accepts.

    Examples of the output:
    - "one of `a`, `b`"           (a fixed set of choices)
    - "integer 0–4"               (a number in a range)
    - "text, at most 200 characters"
    - "list of 1–3 values, each one of `a`, `b`"
    """
    from fuzzy_bench.runtime.action import DEFAULT_STRING_MAX_LENGTH

    atype = str(a.get("type") or "string").lower()
    choices = ", ".join(f"`{v}`" for v in a.get("values") or [])
    if atype == "list":
        # Say how many items the list may hold, if there is a limit.
        lo, hi = a.get("min_length"), a.get("max_length")
        count =f"{lo}–{hi} " if lo is not None and hi is not None else (
            f"at least {lo} " if lo is not None else (f"at most {hi} " if hi is not None else "")
        )
        return f"list of {count}values" + (f", each one of {choices}" if choices else "")
    if choices:
        return "one of " + choices
    if atype in ("integer", "int", "number", "float", "continuous"):
        # Read the low and high ends of the range. A missing end becomes None.
        lo, hi = (list(a.get("range") or []) + [None, None])[:2]
        kind = "integer" if atype in ("integer", "int") else "number"
        if lo is not None and hi is not None:
            return f"{kind} {lo}–{hi}"
        if lo is not None:
            return f"{kind} ≥ {lo}"
        return f"{kind} ≤ {hi}" if hi is not None else kind
    if atype == "string":
        return f"text, at most {a.get('max_length', DEFAULT_STRING_MAX_LENGTH)} characters"
    return atype.replace("_", " ")


def format_argument_line(a: Dict[str, Any], *, inline_values: bool) -> str:
    """Describe one argument in a single plain sentence.

    The sentence says, in order:
    the name, whether it is required, its type, its allowed values, and its description.

    Example:
        `count` required. integer 0–4. How many to buy.

    Args:
        inline_values: If True, list the allowed values of a choice argument in the sentence.

    Note: the wording avoids `*` and `**` on purpose.
    In Markdown, those would turn parts of the text into italic or bold by mistake.
    """
    name = a.get("name", "?")
    required = bool(a.get("required"))
    req_phrase = "Required" if required else "Optional"
    atype = str(a.get("type") or "string").lower()
    vals = a.get("values") or []
    # The name of a scoped-value table, if this argument uses one.
    # (See `render_scoped_values_section` for what that is.)
    sv = a.get("scoped_values")

    # A plain-words name for the argument's type.
    if atype == "enum":
        kind_phrase = "enumeration"
    elif atype in ("integer", "int"):
        kind_phrase = "integer"
    elif atype in ("number", "float", "continuous"):
        kind_phrase = "number"
    elif atype == "string":
        kind_phrase = "text"
    else:
        kind_phrase = atype.replace("_", " ")

    pieces = [
        f"`{name}`",
        f"{req_phrase.lower()}",
        (kind_phrase if atype == "enum" else argument_constraint(a)) + ".",
    ]

    if inline_values and atype == "enum" and vals and not sv:
        val_list = ", ".join(f"`{v}`" for v in vals)
        pieces.append(f"Must be one of: {val_list}.")

    if sv:
        pieces.append(
            f"Use the `{sv}` scoped-value table below; choose the group matching the related selector field."
        )

    desc = " ".join((a.get("description") or "").split())
    if desc:
        pieces.append(desc)

    return " ".join(pieces)


def _iter_scoped_value_refs(action_cfg: Dict[str, Any]) -> Iterator[str]:
    """List the names of every scoped-value table that some argument uses.

    Each name is given once, in the order it is first found.
    """
    seen: set[str] = set()
    for p in action_cfg.get("parameters", []) or []:
        for a in p.get("arguments", []) or []:
            ref = a.get("scoped_values")
            if isinstance(ref, str) and ref and ref not in seen:
                seen.add(ref)
                yield ref


def render_scoped_values_section(action_cfg: Dict[str, Any], guidance: str = "") -> str:
    """Write out the scoped-value tables.

    What is a scoped-value table?
    Some arguments have allowed values that depend on another field.
    For example, the allowed `role` values may depend on the chosen `domain`.
    A scoped-value table lists the allowed values for each choice of that other field.

    Printing these tables once, in their own section,
    keeps each action's own description short.

    Args:
        guidance: Optional. One line of environment-specific advice,
            shown under each table's heading.

    Returns an empty string if no argument uses a table.
    """
    refs = list(_iter_scoped_value_refs(action_cfg))
    if not refs:
        return ""

    blocks: List[str] = []
    for ref in refs:
        table = action_cfg.get(ref)
        if not isinstance(table, dict) or not table:
            continue

        blocks.append(f"### `{ref}`")
        blocks.append(
            "Use the group matching the relevant selector field such as `type`, "
            "`subtype`, or `domain`; do not choose values from another group."
        )
        if guidance:
            blocks.append(guidance)
        has_generalist = False
        for group, values in table.items():
            if not isinstance(values, list):
                continue
            has_generalist = has_generalist or "generalist" in values
            value_list = ", ".join(f"`{v}`" for v in values)
            blocks.append(f"- `{group}`: {value_list}")
        if has_generalist:
            blocks.append(
                "Use `generalist` only when the role is genuinely broad or the lane is unspecified."
            )
        blocks.append("")

    if not blocks:
        return ""

    header = (
        "## Scoped Enum Values\n\n"
        "Some optional enum arguments are valid only within a selected domain. "
        "When you provide one of these fields, pick from the matching group below.\n"
    )
    return header + "\n".join(blocks).rstrip()


def format_availability_note(avail: Any) -> str:
    """Turn an action's `availability` field from `action.yaml` into a short note.

    Example output: "steps 1-4; requires: has_degree; blocked by: on_leave".
    Returns an empty string if the action is always available.
    """
    if isinstance(avail, dict):
        pieces: List[str] = []
        if "steps" in avail:
            pieces.append(f"steps {avail['steps']}")
        if "when" in avail:
            pieces.append(f"requires: {avail['when']}")
        if "unless" in avail:
            pieces.append(f"blocked by: {avail['unless']}")
        return "; ".join(pieces)
    if isinstance(avail, str) and avail != "always":
        return avail
    return ""


def _example_arg_value(arg: Dict[str, Any]) -> Any:
    """Pick an example value that is allowed for this argument.

    - If the argument has a list of choices: use the first choice.
    - If it is a number: use 10, or 0 for an index. Then move it inside the allowed range.
    - Otherwise: use the text "value".
    """
    vals = list(arg.get("values") or [])
    if vals:
        return vals[0]
    atype = str(arg.get("type") or "string").lower()
    if atype in ("integer", "int", "number", "float", "continuous"):
        # Keep the example inside the argument's allowed range, such as 0–4.
        # The range may be given as "min" and "max", or as "range". "range" wins.
        lo, hi = arg.get("min"), arg.get("max")
        rng = arg.get("range")
        if isinstance(rng, (list, tuple)) and len(rng) >= 2:
            lo, hi = rng[0], rng[1]
        name = str(arg.get("name") or "")
        # An index (a position in a list, such as a row number) starts at 0.
        value = 0 if name.endswith(("_idx", "_index")) else 10
        if isinstance(hi, (int, float)) and value > hi:
            value = hi
        if isinstance(lo, (int, float)) and value < lo:
            value = lo
        return int(value) if atype in ("integer", "int") else value
    return "value"


def render_structural_actions_section(
    action_cfg: Dict[str, Any], number_args: frozenset[str] = frozenset(),
) -> str:
    """Write the "structural actions" section, for a flat schema.

    For each structural action, it shows:
    - its name and description,
    - when it is available,
    - each argument, required ones first, and
    - an example JSON that fills in the required arguments.

    Args:
        number_args: Names of arguments to show as numbers, whatever their real type.
            Write the names in lowercase.
    """
    params = action_cfg.get("parameters", []) or []
    struct_params = [p for p in params if p.get("parameter_group") == "structural"]

    lines = ["## Structural actions\n"]
    lines.append(
        'Put in `structural_actions` list. Always use '
        '`{"name": "<structural_action_name>", "args": {...}}` format.\n'
    )

    for p in struct_params:
        name = p["name"]
        desc = " ".join((p.get("description") or "").split())
        args = agent_visible_arguments(p.get("arguments"))
        avail = p.get("availability", {})

        # A short note on when the action is available.
        # This shows only one rule: "steps" if present, otherwise "when".
        avail_note = ""
        if isinstance(avail, dict):
            if "steps" in avail:
                avail_note = f"steps {avail['steps']}"
            elif "when" in avail:
                avail_note = f"requires: {avail['when']}"
        elif isinstance(avail, str) and avail != "always":
            avail_note = avail

        if args:
            arg_lines = []
            example_parts = []
            for a in sorted(args, key=lambda x: (0 if x.get("required") else 1)):
                shown_arg = dict(a)
                if str(shown_arg.get("name", "")).lower() in number_args:
                    shown_arg["type"] = "number"
                arg_lines.append("  - " + format_argument_line(shown_arg, inline_values=True))
                # The example fills in required arguments only.
                # Why: the example uses the first choice for each argument.
                # For optional arguments, those first choices may not make sense together.
                if a.get("required"):
                    example_parts.append(
                        f"{json.dumps(str(a.get('name') or 'arg'))}: "
                        f"{json.dumps(_example_arg_value(a))}"
                    )
            ex_json = (
                "{"
                + f'"name": "{name}", "args": {{{", ".join(example_parts)}}}'
                + "}"
            )
            avail_str = f" *(available: {avail_note})*" if avail_note else ""
            lines.append(f"- **`{name}`**{avail_str} — {desc}")
            lines.append("  Args:")
            lines.extend(arg_lines)
            lines.append(f"  Example: `{ex_json}`")
        else:
            avail_str = f" *(available: {avail_note})*" if avail_note else ""
            lines.append(f'- **`{name}`**{avail_str} — {desc}  →  `"{name}"`')

    return "\n".join(lines)


def is_command_batch_schema(action_cfg: Dict[str, Any]) -> bool:
    """Return True if `action.yaml` uses a command schema.

    In a command schema, the agent sends a list of commands, like a command line.
    You can tell because some parameter has `parameter_group: commands`.
    """
    params = action_cfg.get("parameters", []) or []
    return any(
        isinstance(p, dict) and p.get("parameter_group") == "commands"
        for p in params
    )


def _group_parameters(
    action_cfg: Mapping[str, Any], group: Mapping[str, Any],
) -> List[Mapping[str, Any]]:
    """Return every parameter that belongs to this group.

    A parameter can belong to a group in two ways:
    1. It is written inside the group's own `parameters` list.
    2. It is in the top-level `parameters` list, with its `group`
       (or `parameter_group`) set to this group's name.

    Each parameter is returned once, even if it appears both ways.
    """
    name = group.get("name")
    params = [
        p for p in (group.get("parameters") or [])
        if isinstance(p, Mapping) and p.get("name")
    ]
    seen = {p["name"] for p in params}
    for param in action_cfg.get("parameters") or []:
        if not isinstance(param, Mapping) or not param.get("name"):
            continue
        if param["name"] in seen:
            continue
        if str(param.get("group") or param.get("parameter_group") or "") == name:
            params.append(param)
            seen.add(param["name"])
    return params


def _render_argument_spec(arg: Mapping[str, Any]) -> str:
    """Describe one argument on one line, for the grouped schema.

    Example: "count (integer, required; range [0, 5]; one of: 1, 2 — How many to buy)".
    """
    name = str(arg.get("name"))
    arg_type = str(arg.get("type") or "any")
    if arg_type == "list" and arg.get("element_type"):
        arg_type = f"list[{arg['element_type']}]"
    detail = f"{arg_type}, {'required' if arg.get('required') else 'optional'}"
    if arg.get("range"):
        detail += f"; range {list(arg['range'])}"
    choices = arg.get("values") or arg.get("element_values")
    if choices:
        detail += "; one of: " + ", ".join(str(v) for v in choices)
    description = str(arg.get("description") or "").strip()
    if description:
        detail += f" — {description}"
    return f"{name} ({detail})"


def render_grouped_action_catalog(action_cfg: Mapping[str, Any]) -> str:
    """Write the action list for a grouped schema.

    Each group becomes one top-level key in the agent's JSON action.
    The main kinds of group are:

    - "parameter_set" or "resource_allocation":
        The value is a dict of {field name: value}.
        The fields may share one budget, such as a total number of hours.
    - "event_list":
        The value is a list of decisions.
        Each decision looks like {"name": ..., "args": {...}}.

    Rules from `constraints` (or `global_constraints`) are listed at the end.
    Hidden actions, arguments, and rules are left out.
    """
    lines = [
        "## Grouped Action Schema",
        "Return one JSON object using only the exact top-level group names below.",
    ]
    for group in action_cfg.get("groups") or []:
        if not isinstance(group, Mapping) or not group.get("name"):
            continue
        name = str(group["name"])
        kind = str(group.get("kind") or "")
        lines.append(f"\n### `{name}` ({kind})")
        description = str(group.get("description") or "").strip()
        if description:
            lines.append(description)

        if kind in {"parameter_set", "resource_allocation"}:
            budget = group.get("budget")
            if isinstance(budget, Mapping) and budget.get("limit") is not None:
                unit = str(budget.get("unit") or "").strip()
                lines.append(
                    f"Fields share one budget: total at most {budget['limit']}"
                    f"{(' ' + unit) if unit else ''}."
                )
            params = _group_parameters(action_cfg, group)
            if params:
                lines.append("Allowed fields:")
            for param in params:
                detail = str(param.get("type") or "any")
                if param.get("range"):
                    detail += f", range {list(param['range'])}"
                if param.get("values"):
                    detail += ", one of " + " | ".join(map(str, param["values"]))
                pdesc = str(param.get("description") or "").strip()
                lines.append(
                    f"- `{param['name']}` ({detail})" + (f": {pdesc}" if pdesc else "")
                )

                arguments = agent_visible_arguments(param.get("arguments"))
                if arguments:
                    lines.append("  Value is an object with these fields:")
                    lines.extend("  - " + _render_argument_spec(arg) for arg in arguments)

        if kind == "event_list":
            lines.append(
                'Each item is {"name": "<decision>", "args": {<decision arguments>}}.'
            )
            # Gather the group's decisions from three places:
            # the group's own `actions`, its categories, and matching top-level parameters.
            actions = list(group.get("actions") or [])
            for category in group.get("categories") or []:
                if isinstance(category, Mapping):
                    actions.extend(category.get("actions") or [])
            seen = {a.get("name") for a in actions if isinstance(a, Mapping)}
            actions.extend(p for p in _group_parameters(action_cfg, group)
                           if p.get("name") not in seen)
            if actions:
                lines.append("Declared decisions:")
            for action in actions:
                if (
                    not isinstance(action, Mapping)
                    or not action.get("name")
                    or not action.get("agent_visible", True)
                ):
                    continue
                args = [
                    _render_argument_spec(arg)
                    for arg in action.get("arguments") or []
                    if isinstance(arg, Mapping)
                    and arg.get("name")
                    and arg.get("agent_visible", True)
                ]
                suffix = f"; args: {', '.join(args)}" if args else "; args: none"
                desc = str(action.get("description") or "").strip()
                lines.append(
                    f"- `{action['name']}`{suffix}" + (f" — {desc}" if desc else "")
                )

    # List the rules the agent may see, at the end.
    constraints = action_cfg.get("constraints") or action_cfg.get("global_constraints") or []
    rules = [
        str(item.get("rule") or "").strip()
        for item in constraints
        if isinstance(item, Mapping)
        and item.get("agent_visible", True)
        and str(item.get("rule") or "").strip()
    ]
    if rules:
        lines.append("\n### Constraints")
        lines.extend(f"- {rule}" for rule in rules)
    return "\n".join(lines)


def render_command_batch_action_catalog(
    action_cfg: Dict[str, Any], example_commands: List[str] | None = None,
) -> str:
    """Write the action list for a command schema.

    In a command schema, the agent's action looks like this:

        {"commands": [ {"name": "some_command", "arg1": ..., "arg2": ...}, ... ]}

    Each command is flat. Its arguments sit right next to "name".
    This is different from structural actions, which nest arguments
    inside an "args" key. So the text here must not show an "args" key.

    Args:
        example_commands: Optional. Each item is one command, written as a JSON string.
            If given, they are shown together as an example action.

    Returns an empty string if there are no commands.
    """
    params = [
        p for p in (action_cfg.get("parameters", []) or [])
        if isinstance(p, dict) and p.get("parameter_group") == "commands"
    ]
    if not params:
        return ""

    lines = [
        "## CLI Command Batch Actions",
        "",
        "Return one JSON object with a top-level `commands` list. Each item is a flat command object.",
        "Use `{\"name\": \"command_name\", ...}`; put command arguments next to `name`, not inside nested `args`.",
        "Observation commands are allowed in the same batch as mutating commands when the environment supports batching.",
    ]
    if example_commands:
        # Put a comma after every command except the last one.
        lines.extend(["", "Example:", "```json", "{", '  "commands": ['])
        lines.extend(
            f"    {command}" + ("," if i < len(example_commands) - 1 else "")
            for i, command in enumerate(example_commands)
        )
        lines.extend(["  ]", "}", "```"])
    lines.extend(["", "### Available Commands"])

    for p in params:
        name = p.get("name", "?")
        desc = " ".join((p.get("description") or "").split())
        args = p.get("arguments", []) or []
        lines.append(f"- `{name}`" + (f": {desc}" if desc else ""))
        for a in args:
            arg = dict(a)
            vals = arg.get("values") or []
            values = ""
            if vals:
                values = " Values: " + ", ".join(f"`{v}`" for v in vals) + "."
            req = "required" if arg.get("required") else "optional"
            atype = str(arg.get("type") or "string")
            lines.append(
                f"  - `{arg.get('name', '?')}` ({req}, {atype}).{values}"
            )

    constraints = action_cfg.get("global_constraints") or []
    if constraints:
        lines.extend(["", "### Command Constraints"])
        for c in constraints:
            rule = (c.get("rule") or "").strip()
            if rule:
                lines.append(f"- {rule}")

    return "\n".join(lines)


def walk_tier_contexts(action_cfg: Dict[str, Any]) -> Iterator[Tuple[Any, Any, List[Any], Any]]:
    """Find every structural-action argument that has a `tier_context`.

    A `tier_context` explains what each tier value means in practice.
    For example, it might say what a "top" tier placement typically looks like.

    For each such argument, this gives back 4 things:
    (action name, argument name, the list of tier values, the tier_context dict).
    """
    for p in action_cfg.get("parameters", []) or []:
        if p.get("parameter_group") != "structural":
            continue
        action_name = p.get("name")
        for a in p.get("arguments", []) or []:
            tc = a.get("tier_context")
            if not tc:
                continue
            yield action_name, a.get("name"), a.get("values", []) or [], tc


def render_tier_context_section(action_cfg: Dict[str, Any], header: str) -> str:
    """Write a table for each tier context: one row per tier, saying what it typically means.

    The section starts with `header`.
    Returns an empty string if no argument has a tier context.
    """
    blocks: List[str] = []
    for action_name, arg_name, scale, tc in walk_tier_contexts(action_cfg):
        if not isinstance(tc, dict) or not tc:
            continue
        for ctx_key, ctx in tc.items():
            if not isinstance(ctx, dict):
                continue
            label = ctx.get("label", ctx_key)
            blocks.append(f"### `{action_name}.{arg_name}` — {label}\n")
            blocks.append("| tier | typical placement |")
            blocks.append("|------|-------------------|")
            for tier_value in scale:
                row_desc = ctx.get(tier_value, "—")
                blocks.append(f"| `{tier_value}` | {row_desc} |")
            blocks.append("")
    if not blocks:
        return ""
    return header + "\n" + "\n".join(blocks)
