"""The base `Agent` class, plus code that builds the system prompt.

This file has two parts:

1. `Agent`: the class every agent inherits from.
   At each step, an agent gets the state and returns an action.
   The state it gets has hidden facts removed.

2. `build_system_prompt` and its helpers.
   They turn the environment's config files into the system prompt
   that an LLM agent reads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import re
from typing import Any, Dict, List

from fuzzy_bench.agents.prompts.action_catalog_prompt import (
    is_command_batch_schema,
    render_command_batch_action_catalog,
    render_grouped_action_catalog,
)
from fuzzy_bench.agents.prompts.prompt_extras import call_optional, load_agent_prompt_extras
from fuzzy_bench.runtime.state import filter_state_for_audience, get_hidden_groups


def filter_state_for_agent(state: Dict, state_cfg: Dict) -> Dict:
    """Return a copy of the state with hidden factors removed.

    Two kinds of keys are removed:
    - factors in hidden groups, such as outcome factors, and
    - engine bookkeeping keys, whose names start with `_`.

    LLM agents only ever see this filtered copy.
    The engine and the dynamics model still use the full state.
    """
    return filter_state_for_audience(state, state_cfg, audience="llm_agents")

# ------------------------------------------------------------------
# System-prompt rendering helpers
# ------------------------------------------------------------------

def _render_utility_context(env: Any, vague: bool = False) -> str:
    """Write the "goal" section of the system prompt, from `utility.yaml`.

    Args:
        vague: How much to show.
            - False: show the goal, the exact utility formula, and its weights.
            - True: show only the goal, in plain words.
              The formula, weights, and risk terms stay hidden.

    Returns an empty string if the persona has no formula.
    """
    persona = getattr(env, "persona_cfg", None) or {}
    shared = getattr(env, "shared_utility", None) or {}
    if not persona.get("formula"):
        return ""

    if vague:
        goal = persona.get("vague_goal", "").strip()
        if not goal:
            goal = persona.get("description", "").strip()
        if not goal:
            return ""
        hint = persona.get("strategy_hint", "").strip()
        if hint:
            goal = f"{goal}\n\n**Strategy hint:** {hint}"
        return f"## Your Goal\n{goal}"

    lines = ["## Your Objective"]
    goal = persona.get("vague_goal") or persona.get("description")
    if goal:
        lines.append(goal.strip())
    if persona.get("scoring_description"):
        lines.append(persona["scoring_description"].strip())
    lines.append("\n## Your Utility Function")

    # The persona formula may use shared terms, which have their own formulas.
    # Those shared formulas may use other shared terms, and so on.
    # Print every shared term the formula needs, before the formula itself.
    # `visited` makes sure each shared term is printed only once.
    visited: set[str] = set()

    def append_dependencies(expression: str) -> None:
        names = set(re.findall(r"\b[A-Za-z_]\w*\b", expression))
        for key, defn in shared.items():
            formula = defn.get("formula", "")
            if key in names and formula and key not in visited:
                visited.add(key)
                append_dependencies(formula)
                lines.append(f"{key} = {formula}")

    append_dependencies(persona["formula"])

    lines.append(f"U(s) = {persona['formula'].strip()}")

    hint = persona.get("strategy_hint", "").strip()
    if hint:
        lines += ["", f"**Strategy hint:** {hint}"]

    return "\n".join(lines)


def _render_action_context(env: Any) -> str:
    """Write the "actions" section of the system prompt, from `action.yaml`.

    It lists what each action is. It does not say how actions change the state.

    The first matching option below is used:
    1. The action schema has groups: write the grouped list.
    2. The environment has its own `render_action_catalog` hook: use it.
    3. The action schema is a list of commands: write the command list.
    4. Otherwise: write the older, compact list.
    """
    action_cfg = getattr(env, "action_cfg", {})
    extras = load_agent_prompt_extras(env)

    # Option 1: grouped schema.
    if action_cfg.get("groups"):
        return render_grouped_action_catalog(action_cfg)

    # Option 2: the environment's own hook.
    env_catalog = call_optional(extras, "render_action_catalog", env)
    if env_catalog:
        return env_catalog
    # Option 3: command schema.
    if is_command_batch_schema(action_cfg):
        return render_command_batch_action_catalog(
            action_cfg, call_optional(extras, "command_batch_example", env) or None,
        )

    # Option 4: the older, compact format.
    params: List[Dict] = action_cfg.get("parameters", [])
    budgets: List[Dict] = action_cfg.get("budgets", [])
    constraints: List[Dict] = action_cfg.get("global_constraints", [])
    if not params:
        return ""

    lines = ["## Actions"]

    for b in budgets:
        desc = b.get("description", "").strip()
        lines.append(f"Budget: {b['limit']} {b.get('applies_to', '')} ({desc})")

    time_params = [p for p in params if p.get("parameter_group") == "time_allocation"]
    struct_params = [p for p in params if p.get("parameter_group") == "structural"]

    if time_params:
        lines.append("\n### Time Allocation (hrs/wk)")
        for p in time_params:
            r = p.get("range", [0, None])
            lo = r[0] if r else 0
            hi = r[1] if len(r) >= 2 and r[1] is not None else "∞"
            desc = p.get("description", "").strip()
            lines.append(f"- {p['name']} ({lo}–{hi}): {desc}")

    if struct_params:
        lines.append("\n### Structural Actions")
        for p in struct_params:
            desc = p.get("description", "").strip()
            args = p.get("arguments", [])
            entry = f"- {p['name']}: {desc}"
            if args:
                arg_parts = []
                for a in args:
                    vals = a.get("values", [])
                    multi = " (multi-select)" if a.get("multi") else ""
                    arg_parts.append(f"{a['name']}={vals}{multi}")
                entry += f"  Args: {', '.join(arg_parts)}"
            lines.append(entry)

    hard = [c for c in constraints if c.get("enforcement") == "hard"]
    if hard:
        lines.append("\n### Hard Constraints")
        for c in hard:
            rule = c.get("rule", "").strip()
            lines.append(f"- {rule}")

    return "\n".join(lines)


def _render_state_context(env: Any, names_only: bool = False) -> str:
    """Write the "state" section of the system prompt.

    Factors are listed under their groups.
    Factors in hidden groups are left out.

    Args:
        names_only: How much to show.
            - False: show each factor's name, range, and description.
            - True: show only factor names.
              This is for an agent that must ask for state values.
              It learns which names it can ask about,
              but does not see any starting values.
    """
    state_cfg = getattr(env, "state_cfg", {})
    factors: List[Dict] = state_cfg.get("factors", [])
    groups_cfg: List[Dict] = state_cfg.get("groups", [])
    hidden_groups = get_hidden_groups(state_cfg, audience="llm_agents")
    if not factors:
        return ""

    group_order = [g["name"] for g in groups_cfg]
    group_desc = {g["name"]: g.get("description", "") for g in groups_cfg}

    grouped: Dict[str, List[Dict]] = {}
    for f in factors:
        g = f.get("group", "other")
        if g in hidden_groups:
            continue
        grouped.setdefault(g, []).append(f)

    visible_count = sum(len(v) for v in grouped.values())

    if names_only:
        lines = [f"## Queryable State Factors ({visible_count} total)",
                 "These are the exact factor names you may query. No other names exist."]
        for g in group_order:
            if g not in grouped:
                continue
            lines.append(f"\n### {g}")
            names = [f["name"] for f in grouped[g]]
            lines.append(", ".join(names))
        # Groups that the config does not list go last.
        for g, flist in grouped.items():
            if g not in group_order:
                lines.append(f"\n### {g}")
                lines.append(", ".join(f["name"] for f in flist))
        return "\n".join(lines)

    # Full mode: list each factor with its range and description.
    lines = [f"## State Factors ({visible_count} total)"]
    for g in group_order:
        if g not in grouped:
            continue
        desc = f" — {group_desc[g]}" if group_desc.get(g) else ""
        lines.append(f"\n### {g}{desc}")
        for f in grouped[g]:
            _render_factor(f, lines)

    # Groups that the config does not list go last.
    for g, flist in grouped.items():
        if g not in group_order:
            lines.append(f"\n### {g}")
            for f in flist:
                _render_factor(f, lines)

    return "\n".join(lines)


def _numeric_bounds(raw: Any) -> tuple[Any, Any] | None:
    """Read a numeric range like `[0, 10]`.

    Returns `(low, high)` when both of the first two items are numbers.
    Returns None otherwise. True and False do not count as numbers here.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    lo, hi = raw[0], raw[1]
    if isinstance(lo, bool) or isinstance(hi, bool):
        return None
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return lo, hi
    return None


def _render_factor(f: Dict, lines: List[str]) -> None:
    """Add one line about one state factor to `lines`.

    The line shows the factor's name, its type or range, and its description.

    Which description is used:
    - If the factor has an `agent_description`, the agent sees that.
    - Otherwise, the agent sees the normal `description`.

    Why: the dynamics model also reads `description`.
    It may hold notes meant only for the dynamics model.
    `agent_description` keeps those notes away from the agent.
    """
    name = f["name"]
    desc = f.get("agent_description") or f.get("description", "")
    ftype = str(f.get("type") or "continuous").lower()
    entry = f"- **{name}**"
    if ftype in ("enum", "categorical"):
        choices = list(f.get("values") or [])
        if not choices:
            choices = [v for v in (f.get("range") or []) if isinstance(v, str)]
        if choices:
            entry += f" ({ftype}: {', '.join(str(v) for v in choices)})"
        else:
            entry += f" ({ftype})"
    elif ftype in ("list", "string", "boolean", "bool", "dict", "object"):
        entry += f" ({ftype})"
    else:
        # Numeric factor. A continuous factor with no range is shown as 0 to 1.
        bounds = _numeric_bounds(f.get("range"))
        if bounds is None and ftype == "continuous":
            bounds = (0, 1)
        if bounds is not None:
            entry += f" [{bounds[0]}–{bounds[1]}]"
        else:
            entry += f" ({ftype})"
    if desc:
        entry += f": {desc}"
    if f.get("lower_is_better"):
        entry += " *(lower is better)*"
    lines.append(entry)


def _render_domain_agent_intro(env: Any) -> str:
    """Write the opening lines of the system prompt.

    - If the domain config has `agent_prompt_intro_md`, that text is used as is.
    - Otherwise, a short intro is built: the title, who the agent advises,
      how many steps there are, and the first few step labels.
    """
    domain = getattr(env, "domain", {}) or {}
    custom = (domain.get("agent_prompt_intro_md") or "").strip()
    if custom:
        return custom
    title = domain.get("display_name", "Scenario")
    noun = domain.get("agent_noun", "the agent")
    n = domain.get("episode_length", "?")
    unit = domain.get("step_unit", "step")
    labels = domain.get("step_labels") or []
    preview = " → ".join(str(lbl) for lbl in labels[:4])
    if len(labels) > 4:
        preview += " …"
    lines = [
        f"# {title}",
        "",
        f"You are advising {noun} over **{n} {unit}s**.",
        f"Each step = 1 {unit}: {preview}" if preview else f"Each step = 1 {unit}.",
    ]
    return "\n".join(lines)


def build_system_prompt(
    base: str,
    env: Any,
    *,
    show_state: str = "full",
    show_utility: str = "full",
    include_action_catalog: bool = True,
    suffixes: Sequence[str] = (),
) -> str:
    """Build the full system prompt for an LLM agent.

    The prompt is made of these parts, in this order.
    Empty parts are skipped.

    1. The base template (`base`).
    2. The intro: what the scenario is and how long it lasts.
    3. The goal: the utility the agent is scored on.
    4. Extra notes from the domain key `agent_graduation_notes_md`.
    5. The list of actions, from `action_cfg`.
    6. The list of state factors, from `state_cfg`.
    7. Extra notes from the domain key `agent_structural_playbook_md`.
    8. Any extra blocks passed in `suffixes`.

    Args:
        base: The base prompt template for this agent.
        env: The `MDPEnv`. It supplies `persona_cfg`, `action_cfg`,
            `state_cfg`, `domain`, and so on.
        show_state: How much of the state to describe.
            - "full" (the default): factor names, ranges, and descriptions.
            - "names_only": factor names only. This is for an agent that
              must ask for state values. It learns which names exist,
              but does not see any starting values.
            - "none": leave the state section out.
        show_utility: How much of the goal to describe.
            - "full" (the default): the exact formula and its weights.
            - "vague": only the goal, in plain words.
            - "none": leave the goal section out.
        include_action_catalog: If False, leave the list of actions out.
            For example, a free-form agent does not use that list.
        suffixes: Extra text blocks to add at the very end.
            For example, a guide on how to format evidence.
    """
    if show_utility == "none":
        utility_ctx = ""
    else:
        utility_ctx = _render_utility_context(env, vague=(show_utility == "vague"))

    domain = getattr(env, "domain", {}) or {}
    graduation_md = (domain.get("agent_graduation_notes_md") or "").strip()
    playbook_md = (domain.get("agent_structural_playbook_md") or "").strip()

    action_ctx = _render_action_context(env) if include_action_catalog else ""

    intro_ctx = _render_domain_agent_intro(env)
    parts = [base.rstrip()]
    state_ctx = (
        _render_state_context(env, names_only=(show_state == "names_only"))
        if show_state != "none" else ""
    )

    parts.append(intro_ctx)
    if utility_ctx:
        parts.append(utility_ctx)

    if graduation_md:
        parts.append(graduation_md)
    if action_ctx:
        parts.append(action_ctx)
    if state_ctx:
        parts.append(state_ctx)

    if playbook_md:
        parts.append(playbook_md)

    for block in suffixes:
        t = (block or "").strip()
        if t:
            parts.append(f"\n\n{t}")

    return "\n\n".join(p.strip() for p in parts if p and p.strip())


class Agent(ABC):
    """The base class for every agent.

    What the agent sees:
    The runner gives the agent a filtered copy of the state.
    Hidden factors and engine bookkeeping keys (names that start with `_`)
    are removed. The one exception: if the agent sets `fully_visible`,
    it gets the full state.

    To make a new agent, write `name` and `select_action`.
    The other methods are optional.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def select_action(self, state: Dict[str, Any], env: Any, step: int) -> Dict[str, Any]:
        """Choose the action for this step.

        Args:
            state: The current state. Keys are factor names. Values are factor values.
            env: The `MDPEnv`. It supplies `state_cfg`, `action_cfg`, `domain`, and so on.
            step: The current step number. Steps start at 1.

        Returns:
            An action dict. Its shape must match the environment's `action.yaml`.
            For example, it might have "time_allocation" and "structural_actions"
            keys, or one key per action group.
        """
        ...

    def on_episode_start(self, initial_state: Dict[str, Any], env: Any):
        """Called once, when an episode begins.

        Override this if the agent needs to set itself up or keep memory.
        """
        pass

    def on_step_result(self, state: Dict[str, Any], action: Dict[str, Any],
                       next_state: Dict[str, Any], info: Dict[str, Any]):
        """Called after every step, with what happened.

        Override this if the agent learns during an episode.
        """
        pass
