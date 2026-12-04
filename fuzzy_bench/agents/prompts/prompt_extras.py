"""Optional, environment-specific hooks for the LLM agent's prompt.

What this is for
----------------
The LLM agent is shared by every environment.
Sometimes an environment needs to change what the agent's prompt says.
It does this with a file called `environments/<env>/agent_prompt_extras.py`.

How it works
------------
- The file is optional.
- The file may define any of the hooks listed below. It does not need all of them.
- If a hook is missing, the agent uses its normal, generic behavior.
- In every hook, `env` is the `MDPEnv`. It may also be a wrapper that holds the env in `.mdp`.

Hooks for the system prompt
---------------------------
- `SYSTEM_PROMPT_SUFFIX: str`
    Text added to the end of the system prompt.
- `state_reference_mode(env) -> str`
    How much state detail to show. One of "full", "names_only", or "none".
- `embed_action_schema_in_system_prompt(env) -> bool`
- `render_action_catalog(env) -> str`
    Replaces the list of actions. Used only for a flat action schema.
- `command_batch_example(env) -> list[str]`
    Example commands, as JSON strings. Used only for a command schema.

Hooks for the message sent at each step
---------------------------------------
- `transform_agent_observation(env, observation, step) -> dict`
    Changes the state the agent sees. It may hide factors. It must never add them.
- `format_action_reminders(env, state, step) -> str`
- `action_history_limit(env) -> int`
    How many recent steps of history to show. The default is 3.
- `format_history_utility(env, utility, step) -> str`
    The utility text shown after each history entry.
- `show_dynamics_reasoning_in_history(env) -> bool`
    Whether to show the dynamics model's reasoning. The default is True.
- `format_state_delta(env, previous, current, step) -> str`
- `format_step_menu(env, state) -> str`
- `command_batch_checklist(env) -> list[str]`
    Extra checklist lines for a command schema.
- `activity_menu_style(env) -> dict`
    Wording for the step menu. Keys: heading, lede, blocked_heading, value_hint, output_shape.
- `activity_example_value(env, arg) -> Any`
    An example value for a required activity argument. Return None to use the generic example.
- `activity_availability(env, param, state, step) -> (bool, str) | None`
    An extra on/off gate for an activity that is otherwise available.
- `activity_blocked_reason(env, param, state, step) -> str`
    The environment's own wording for why an activity is blocked.
- `validity_checklist(env, state, step) -> str`
    Replaces the generic checklist of validity rules.
- `format_pending_opportunities(env, step=, reveal_utility=) -> str`

Hooks for the action history
----------------------------
- `capture_step_context(env, state, step) -> Any`
    Saves facts about this step. They are used later to write this step's history entry.
- `format_history_events(env, action, selection_events, step_context, streaks) -> list[str]`
"""

from __future__ import annotations

from fuzzy_bench.runtime.loader import import_env_module
from types import ModuleType
from typing import Any


def load_agent_prompt_extras(env: Any) -> ModuleType | None:
    """Load the environment's `agent_prompt_extras.py` file.

    Returns None if the environment has no such file.
    """
    mdp = getattr(env, "mdp", env)
    env_name = getattr(mdp, "env_name", "")
    if not env_name:
        return None
    try:
        return import_env_module(env_name, "agent_prompt_extras")
    except ModuleNotFoundError:
        return None


def call_optional(extras: ModuleType | None, name: str, *args: Any, **kwargs: Any) -> Any:
    """Call the hook named `name`, if the environment defines it.

    Returns an empty string if the hook does not exist.
    """
    fn = getattr(extras, name, None) if extras is not None else None
    return fn(*args, **kwargs) if callable(fn) else ""


def text_optional(extras: ModuleType | None, name: str) -> str:
    """Read the text constant named `name`, if the environment defines it.

    Returns an empty string if it does not exist or is not text.
    """
    value = getattr(extras, name, "") if extras is not None else ""
    return value if isinstance(value, str) else ""
