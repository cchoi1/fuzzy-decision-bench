"""Fill placeholders in the dynamics prompt with reference lists built from the env's config.

Why:
The dynamics prompt needs long lists of every factor and action.
Writing them by hand would copy what is already in `state.yaml` and `action.yaml`,
and the two copies could drift apart. Building the lists from those files means
each factor and action is only defined in one place.

How an environment uses this:
It puts any of these placeholders in its dynamics prompt.
Each one is replaced with a generated list:
- `{{STATE_FACTOR_REFERENCE}}`: every state factor, with example values ("anchors").
- `{{OUTCOME_REFERENCE}}`: every outcome, with its tiers.
- `{{ACTION_REFERENCE}}`: every action, with its arguments.

Note: the lists are written in English for the dynamics model. That text is
part of the prompt, so it is code, not a comment.
"""

from __future__ import annotations

from typing import Any, Dict

# The placeholder text an environment writes in its dynamics prompt.
STATE_FACTOR_REFERENCE_PLACEHOLDER = "{{STATE_FACTOR_REFERENCE}}"
OUTCOME_REFERENCE_PLACEHOLDER = "{{OUTCOME_REFERENCE}}"
ACTION_REFERENCE_PLACEHOLDER = "{{ACTION_REFERENCE}}"

# Factor groups left out of the state factor list.
# Outcomes have their own list. The others are not needed by the dynamics model here.
_DEFAULT_STATE_EXCLUDED_GROUPS = {
    "opportunity_buffers",
    "accomplishments",
    "test_scores",
    "outcomes",
}


def expand_schema_reference_placeholders(
    prompt_text: str,
    *,
    state_cfg: Dict[str, Any],
    action_cfg: Dict[str, Any],
) -> str:
    """Replace each placeholder in `prompt_text` with its generated list.

    Returns `prompt_text` unchanged if it has no placeholders.
    (In that case, no lists are built at all.)
    """
    if not any(
        placeholder in prompt_text
        for placeholder in (
            STATE_FACTOR_REFERENCE_PLACEHOLDER,
            OUTCOME_REFERENCE_PLACEHOLDER,
            ACTION_REFERENCE_PLACEHOLDER,
        )
    ):
        return prompt_text

    replacements = {
        STATE_FACTOR_REFERENCE_PLACEHOLDER: render_state_factor_reference(state_cfg),
        OUTCOME_REFERENCE_PLACEHOLDER: render_outcome_reference(state_cfg),
        ACTION_REFERENCE_PLACEHOLDER: render_action_reference(action_cfg),
    }
    for placeholder, rendered in replacements.items():
        prompt_text = prompt_text.replace(placeholder, rendered)
    return prompt_text


def render_state_factor_reference(state_cfg: Dict[str, Any]) -> str:
    """List each state factor with its group, owner, description, and anchors.

    An "anchor" is an example value, with what that value means.
    The "owner" shown is the factor's `dynamics` setting, or "dynamic" if it has none.

    Factors in these groups are left out:
    `outcomes`, `test_scores`, `accomplishments`, and `opportunity_buffers`.

    Example of one entry:

        - `gpa` (group: `academics`; owner: `dynamic`)
          Description: Grade point average.
          Calibration / values:
          - `range: 0 to 4`
    """
    excluded = set(_DEFAULT_STATE_EXCLUDED_GROUPS)
    rows: list[str] = [
        "Generated from `state.yaml`.",
        "`Owner` indicates the factor's update path; only dynamic mutable factors are ordinary `state_deltas`.",
    ]

    count = 0
    for factor in state_cfg.get("factors", []) or []:
        if not isinstance(factor, dict):
            continue
        name = factor.get("name")
        if not name:
            continue
        group = str(factor.get("group") or "")
        if group in excluded:
            continue
        count += 1
        rows.append("")
        rows.append(
            f"- {_code(name)} (group: {_code(group or '-')}; owner: "
            f"{_code(factor.get('dynamics') or 'dynamic')})"
        )
        rows.append(
            "  Description: "
            + (_one_line(factor.get("description"), max_chars=1200) or "-")
        )
        anchor_lines = _factor_anchor_lines(factor)
        if anchor_lines:
            rows.append("  Calibration / values:")
            rows.extend(f"  - {line}" for line in anchor_lines)

    if count == 0:
        return "Generated from `state.yaml`. No state factors declared."
    return "\n".join(rows)


def render_outcome_reference(state_cfg: Dict[str, Any]) -> str:
    """List each outcome from the top-level `outcomes:` section of `state.yaml`.

    Each entry shows the outcome's name, description, and tiers.
    A tier is one possible result, with its value and a label.
    """
    outcomes = [o for o in state_cfg.get("outcomes", []) or [] if isinstance(o, dict)]
    if not outcomes:
        return "Generated from `state.yaml`. No top-level outcomes declared."

    rows = [
        "Generated from top-level `outcomes:` in `state.yaml`.",
    ]
    for outcome in outcomes:
        rows.append("")
        rows.append(f"- {_code(outcome.get('name') or '?')}")
        rows.append(
            "  Description: "
            + (_one_line(outcome.get("description"), max_chars=1200) or "-")
        )
        anchor_lines = _outcome_anchor_lines(outcome)
        if anchor_lines:
            rows.append("  Tier anchors:")
            rows.extend(f"  - {line}" for line in anchor_lines)
    return "\n".join(rows)


def render_action_reference(action_cfg: Dict[str, Any]) -> str:
    """List each action from `action.yaml`.

    Each entry shows the action's name, group, type, and description.
    It also shows when the action is allowed, its required and optional arguments,
    and its range and unit, when it has them.
    """
    params = [p for p in action_cfg.get("parameters", []) or [] if isinstance(p, dict)]
    if not params:
        return "Generated from `action.yaml`. No actions declared."

    rows = [
        "Generated from `action.yaml`. Argument enum values remain authoritative in the auto-generated enum appendix.",
    ]
    for param in params:
        rows.append("")
        rows.append(
            f"- {_code(param.get('name') or '?')} "
            f"(group: {_code(param.get('parameter_group') or param.get('group') or '-')}; "
            f"type: {_code(param.get('type') or '-')})"
        )
        rows.append(
            "  Description: "
            + (_one_line(param.get("description"), max_chars=1200) or "-")
        )
        rows.extend(f"  {line}" for line in _action_metadata_lines(param))
    return "\n".join(rows)


def _factor_anchor_lines(factor: Dict[str, Any]) -> list[str]:
    """Return a factor's anchor lines.

    The first that exists is used:
    1. Its calibration points.
    2. Its list of allowed values.
    3. Its range.
    Returns an empty list if it has none of these.
    """
    anchors = _calibration_anchor_lines(factor.get("calibration"))
    if anchors:
        return anchors
    values = factor.get("values")
    if isinstance(values, list) and values:
        return ["values: " + ", ".join(_code(v) for v in values)]
    rng = factor.get("range")
    if isinstance(rng, list) and len(rng) >= 2:
        return [f"range: `{rng[0]}` to `{rng[1]}`"]
    return []


def _outcome_anchor_lines(outcome: Dict[str, Any]) -> list[str]:
    """Return one "`value`: label" line per outcome tier.

    Tiers with no value or no label are skipped. Labels are cut to 260 characters.
    """
    tiers = outcome.get("tiers")
    if not isinstance(tiers, list):
        return []
    pieces: list[str] = []
    for tier in tiers:
        if not isinstance(tier, dict):
            continue
        value = tier.get("value")
        label = _one_line(tier.get("label"), max_chars=260)
        if value is None or not label:
            continue
        pieces.append(f"`{value}`: {label}")
    return pieces


def _calibration_anchor_lines(calibration: Any) -> list[str]:
    """Return one "`value`: label" line per calibration point.

    A point can be written in two ways:
    - A pair: `[value, label]`.
    - A dict. The value is read from `value`, `at`, or `level`.
      The label is read from `label`, or `description`.

    Points with no value or no label are skipped. Labels are cut to 300 characters.
    """
    if not isinstance(calibration, list):
        return []
    pieces: list[str] = []
    for item in calibration:
        value: Any | None = None
        label: str | None = None
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            value, label = item[0], _one_line(item[1], max_chars=300)
        elif isinstance(item, dict):
            value = item.get("value", item.get("at", item.get("level")))
            label = _one_line(item.get("label") or item.get("description"), max_chars=300)
        if value is None or not label:
            continue
        pieces.append(f"`{value}`: {label}")
    return pieces


def _action_metadata_lines(param: Dict[str, Any]) -> list[str]:
    """Return the extra lines for one action.

    In order, each only if the action has it:
    when it is allowed, its required args, its optional args, and its range and unit.
    """
    pieces: list[str] = []
    availability = _format_availability(param.get("availability"))
    if availability:
        pieces.append(f"Availability: {availability}")

    args = [a for a in param.get("arguments", []) or [] if isinstance(a, dict)]
    required = [_code(a.get("name")) for a in args if a.get("required") and a.get("name")]
    optional = [_code(a.get("name")) for a in args if not a.get("required") and a.get("name")]
    if required:
        pieces.append("Required args: " + ", ".join(required))
    if optional:
        pieces.append("Optional args: " + ", ".join(optional))

    unit = param.get("unit")
    rng = param.get("range")
    if unit or rng:
        range_text = ""
        if isinstance(rng, list) and len(rng) >= 2:
            range_text = f"range `{rng[0]}` to `{rng[1]}`"
        if unit and range_text:
            pieces.append(f"Range/unit: {range_text} {unit}")
        elif unit:
            pieces.append(f"Unit: {unit}")
        elif range_text:
            pieces.append(f"Range: {range_text}")
    return pieces


def _format_availability(availability: Any) -> str:
    """Describe when an action is allowed.

    Example output: "steps 1-4; requires has_degree; blocked by on_leave".
    Returns "" if the action is always allowed.
    """
    if isinstance(availability, dict):
        pieces: list[str] = []
        if "steps" in availability:
            pieces.append(f"steps {availability['steps']}")
        if "when" in availability:
            pieces.append(f"requires {availability['when']}")
        if "unless" in availability:
            pieces.append(f"blocked by {availability['unless']}")
        return "; ".join(pieces)
    if isinstance(availability, str) and availability != "always":
        return availability
    return ""


def _code(value: Any) -> str:
    """Wrap a value in backticks, so it shows as code.

    The value is put on one line first. Any backtick inside it is escaped with a backslash.
    """
    text = _one_line(value) or ""
    return "`" + text.replace("`", "\\`") + "`"


def _one_line(value: Any, *, max_chars: int | None = None) -> str:
    """Turn `value` into text on one line.

    Line breaks and repeated spaces become single spaces.
    If the text is longer than `max_chars`, it is cut short and ends with "...".
    None gives "".
    """
    if value is None:
        return ""
    text = " ".join(str(value).split())
    if max_chars is not None and len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text
