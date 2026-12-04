"""The LLM policy agent: a language model chooses each action.

Every model in the evaluation plays through this agent.

What happens at each step:
1. Build a message for the model. It holds the current state, recent history,
   and which actions are allowed right now.
2. Send the message to the model.
3. Pull the JSON action out of the model's reply.
4. Check that the action is valid.
   If it is not, tell the model what was wrong and ask again.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from copy import deepcopy
from typing import Any, Dict, List

from pathlib import Path

from fuzzy_bench.agents.base import Agent, build_system_prompt
from fuzzy_bench.agents.prompts.prompt_extras import call_optional, load_agent_prompt_extras, text_optional
from fuzzy_bench.runtime.action import (
    ActionConfig, ActionValidator, extract_structural_actions_list, is_param_active,
)
from fuzzy_bench.agents.prompts.action_catalog_prompt import (
    agent_visible_arguments,
    argument_constraint,
    is_command_batch_schema,
)
from fuzzy_bench.runtime.state import get_hidden_factor_names


# The base system prompt. Environment details are added to it at the start of each episode.
SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "llm_policy_system.md").read_text()

# Matches a name in a formula, such as `wellbeing` or `career_score`.
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def utility_formula_factors(persona: Dict[str, Any] | None, shared: Dict[str, Any] | None) -> set:
    """Find every name that the persona's utility formula uses.

    The formula may use shared terms. Each shared term has its own formula.
    Those formulas are searched too, all the way down.
    """
    shared = shared if isinstance(shared, dict) else {}
    pending = [str((persona or {}).get("formula") or "")]
    seen_terms: set = set()
    names: set = set()
    while pending:
        for ident in _IDENT_RE.findall(pending.pop()):
            if ident in names:
                continue
            names.add(ident)
            defn = shared.get(ident)
            if ident not in seen_terms and isinstance(defn, dict) and defn.get("formula"):
                seen_terms.add(ident)
                pending.append(str(defn["formula"]))
    return names


def utility_depends_on_hidden_factors(env: Any) -> bool:
    """Return True if the utility formula uses any factor the agent cannot see.

    If it does, showing the utility at each step would leak the hidden value.
    """
    state_cfg = getattr(env, "state_cfg", None)
    if not isinstance(state_cfg, dict):
        return False
    hidden = get_hidden_factor_names(state_cfg, "llm_agents")
    if not hidden:
        return False
    factors = utility_formula_factors(
        getattr(env, "persona_cfg", None), getattr(env, "shared_utility", None),
    )
    return bool(factors & hidden)


# The allowed values for how much state to show in the system prompt.
_VALID_SHOW_STATE = {"full", "names_only", "none"}

# Default wording for the menu of allowed settings shown at each step.
# Used only for a flat action schema.
# An environment can change this wording with its `activity_menu_style` hook.
_DEFAULT_MENU_STYLE = {
    "heading": "Available Settings This Step",
    "lede": "Use exactly these field names and value shapes.",
    "blocked_heading": "Key Blocked Settings",
    "value_hint": "value",
    "output_shape": True,
}

# Rules shown at the end of each step's message.
# An environment can replace them with its `validity_checklist` hook.
_GENERIC_VALIDITY_CHECKLIST = (
    "\n## Current-Step Validity Checklist\n"
    "- Use only action groups and field names shown above. Do not invent groups.\n"
    "- Do not use blocked or absent structural actions.\n"
    "- Use exact enum labels as written, including underscores.\n"
    "- Omit any group you are not using rather than sending it empty."
)


def env_validation_context(env: Any) -> Dict[str, Any] | None:
    """Get the extra validation settings that `env.step` uses.

    The agent checks actions before sending them to the environment.
    Using the same settings makes the agent's check agree with `env.step`.

    Returns None if the environment has no such settings.
    """
    getter = getattr(env, "_merged_action_validation_context", None)
    if not callable(getter):
        return None
    try:
        ctx = getter()
    except Exception:
        return None
    return ctx if isinstance(ctx, dict) else None


def engine_check_state(state: Dict[str, Any], env: Any) -> Dict[str, Any]:
    """Return the agent's state, filled in with the keys it is missing.

    Why this is needed:
    - The agent's state leaves some keys out. Examples: engine bookkeeping,
      like how many times a leave was used, and hidden factors, like a draft order.
    - But the rules that decide which actions are allowed may read those keys.

    So the agent's own checks use this full view, to match `env.step`.
    This full view is only used for checks. It is never shown to the agent.
    """
    full = getattr(env, "state", None)
    if not isinstance(full, dict):
        return state
    private = {k: v for k, v in full.items() if k not in state}
    return {**state, **private} if private else state


class LLMPolicyAgent(Agent):
    """An agent that asks a language model to choose each action."""

    def __init__(self, llm_client: Any, model: str = "gpt-5.2",
                 temperature: float = 0.0):
        self._client = llm_client
        self._model = model
        self._temperature = temperature
        # How much state and utility the system prompt shows.
        # These are set again at the start of each episode.
        self._resolved_show_state = "full"
        self._resolved_show_utility = "full"
        # Facts about the environment, copied at the start of each episode.
        self._action_cfg: Dict = {}
        self._env_description: str = ""
        self._step_labels: List[str] = []
        self._params: List[Dict] = []
        self._budgets: List[Dict] = []
        # The system prompt. It is rebuilt with environment details at the start of each episode.
        self._system_prompt: str = SYSTEM_PROMPT
        # One entry per finished step. Recent entries are shown to the model.
        self._action_history: List[Dict] = []
        # The environment's optional prompt hooks (see prompts/prompt_extras.py).
        self._env_extras: Any = None
        self._env: Any = None
        self._menu_style: Dict[str, Any] = dict(_DEFAULT_MENU_STYLE)
        # Facts saved during a step, used later to write that step's history entry.
        self._step_context: Any = None
        self._embed_action_schema = False
        # The state shown at the last step. Used to describe what changed.
        self._previous_observation: Dict[str, Any] | None = None
        # How many replies had no JSON action we could read.
        self.parse_failures = 0
        # The fields below are read by the trace logger.
        self.last_prompt: str = ""
        self.last_response: str = ""
        self.last_reasoning: str = ""
        self.last_attempts: List[Dict[str, Any]] = []
        self.last_prompt_tokens: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cache_read_tokens: int = 0
        self.total_cache_creation_tokens: int = 0

    @property
    def name(self) -> str:
        return f"llm_policy({self._model})"

    def on_episode_start(self, initial_state: Dict[str, Any], env: Any):
        """Reset the agent's memory and build the system prompt for this environment."""
        action_cfg = env.action_cfg
        self._action_cfg = action_cfg
        self._env_description = env.domain.get("description", "")
        self._step_labels = env.domain.get("step_labels", [])
        self._params = action_cfg.get("parameters", [])
        self._budgets = action_cfg.get("budgets", [])
        self._action_history = []
        self._rejection_streaks = {}
        self._step_context = None
        self._env = env
        # Load the environment's optional prompt hooks, then read the ones used here.
        self._env_extras = load_agent_prompt_extras(env)
        style = call_optional(self._env_extras, "activity_menu_style", env)
        self._menu_style = {**_DEFAULT_MENU_STYLE, **(style if isinstance(style, dict) else {})}
        state_reference = call_optional(
            self._env_extras, "state_reference_mode", env,
        ) or None
        if state_reference not in _VALID_SHOW_STATE | {None}:
            raise ValueError(
                "state_reference_mode must be full, names_only, or none; "
                f"got {state_reference!r}"
            )
        self._embed_action_schema = bool(call_optional(
            self._env_extras, "embed_action_schema_in_system_prompt", env,
        ))
        self._previous_observation = None
        self.parse_failures = 0
        suffixes = []
        env_suffix = text_optional(self._env_extras, "SYSTEM_PROMPT_SUFFIX")
        if env_suffix:
            suffixes.append(env_suffix)

        # The base prompt describes the older action format,
        # with "time_allocation" and "structural_actions".
        # If this environment uses action groups instead,
        # add a note telling the model to ignore that older format.
        group_names = [
            group.get("name")
            for group in action_cfg.get("groups", [])
            if isinstance(group, dict) and group.get("name")
        ]
        if group_names and "time_allocation" not in group_names:
            suffixes.append(
                "## Action Envelope Override\n"
                "This environment does **not** use the legacy `time_allocation` / "
                "`structural_actions` envelope mentioned above. Do not emit either "
                "field. The **Grouped Action Schema** above is authoritative: "
                "use its group names, decision names, and argument shapes. "
                "The legacy requirement for a current-step Available list does "
                "not apply to these groups."
            )

        # Decide how much state and utility the system prompt shows.
        # - State: use the environment's choice if it gave one.
        #   If not: no state for a command schema, full state otherwise.
        # - Utility: only the plain-words goal for a command schema, full formula otherwise.
        command_batch = is_command_batch_schema(action_cfg)
        self._resolved_show_state = state_reference or ("none" if command_batch else "full")
        self._resolved_show_utility = "vague" if command_batch else "full"
        self._system_prompt = build_system_prompt(
            SYSTEM_PROMPT,
            env,
            show_state=self._resolved_show_state,
            show_utility=self._resolved_show_utility,
            suffixes=tuple(suffixes),
        )

    def _history_limit(self, env: Any) -> int:
        """How many recent steps of history to show.

        Uses the environment's `action_history_limit` hook if it returns a whole number of 1 or more.
        Otherwise uses 3.
        """
        requested = call_optional(self._env_extras, "action_history_limit", env)
        return requested if isinstance(requested, int) and not isinstance(requested, bool) and requested >= 1 else 3

    def _show_dynamics_reasoning(self, env: Any) -> bool:
        """Whether to show the dynamics model's reasoning in the history. The default is True."""
        fn = getattr(
            self._env_extras, "show_dynamics_reasoning_in_history", None,
        ) if self._env_extras is not None else None
        return bool(fn(env)) if callable(fn) else True

    def record_action(self, step: int, action: Dict, utility: float,
                      dynamics_reasoning: str = "", selection_events: list = None,
                      dynamics_meta: dict = None):
        """Save a finished step to the history that is shown to the model.

        The runner calls this after each step.

        The entry holds a one-line summary of the action, the utility,
        and the dynamics model's reasoning.

        `dynamics_meta` is not used here.
        It is accepted only because the runner passes it.
        """
        # --- Part 1: summarize hours spent, largest first. ---
        ta = action.get("time_allocation", {})
        def _hours(v):
            # A time value may be a number, a dict with "hours", or a list of such dicts.
            if isinstance(v, (int, float)):
                return v
            if isinstance(v, list):
                return sum(c.get("hours", 0) for c in v if isinstance(c, dict))
            if isinstance(v, dict):
                return v.get("hours", 0)
            return 0
        # Some environments do not use "time_allocation" at all.
        # For example, a command schema. Then `ta` may be missing or may be a list.
        if isinstance(ta, dict):
            top = sorted(
                ((k, _hours(v)) for k, v in ta.items() if _hours(v) > 0),
                key=lambda x: -x[1])
            summary = ", ".join(f"{k} {v}h" for k, v in top)
        else:
            summary = ""
        # --- Part 2: add the names of structural actions. ---
        # No config is passed here, so this only finds actions under
        # the standard "structural_actions" or "structural" keys.
        structural = [
            (name, args if isinstance(args, dict) else {})
            for name, args in extract_structural_actions_list(action)
        ]
        sa_names = [name for name, _args in structural]
        if not sa_names:
            # None found. Try a command schema's "commands" key instead.
            cmds = action.get("commands")
            if isinstance(cmds, list):
                for c in cmds:
                    if isinstance(c, dict) and c.get("name"):
                        sa_names.append(c["name"])
        if sa_names:
            summary += f" + {', '.join(sa_names)}"
        # --- Part 3: for a grouped schema, list what was chosen in each group. ---
        if not summary and self._action_cfg.get("groups"):
            items = []
            for group in self._action_cfg.get("groups") or []:
                name = group.get("name")
                value = action.get(name)
                if isinstance(value, dict) and value:
                    items.append(f"{name}: {', '.join(value)}")
                elif isinstance(value, list):
                    items.extend(
                        str(item.get("name")) for item in value
                        if isinstance(item, dict) and item.get("name")
                    )
            summary = ", ".join(items) or "no changes"
        # --- Part 4: let the environment add its own history lines. ---
        label = self._step_labels[step - 1] if 0 < step <= len(self._step_labels) else ""
        # `getattr` is used below so this still works if `on_episode_start` was never called.
        streaks = getattr(self, "_rejection_streaks", None)
        if streaks is None:
            streaks = self._rejection_streaks = {}
        # Use the saved step context only if it was saved for this same step.
        snapshot = getattr(self, "_step_context", None)
        step_context = snapshot[1] if isinstance(snapshot, tuple) and snapshot[0] == step else None
        selection_lines = list(call_optional(
            getattr(self, "_env_extras", None), "format_history_events",
            getattr(self, "_env", None), action, selection_events or [], step_context, streaks,
        ) or [])
        self._action_history.append({
            "step": step, "label": label, "summary": summary,
            "utility": utility, "dynamics_reasoning": dynamics_reasoning,
            "selection_events": selection_events or [],
            "selection_lines": selection_lines,
        })

    def export_runtime_state(self) -> Dict[str, Any]:
        """Save the agent's memory, so a paused episode can be resumed later.

        After resuming, the model must see exactly the same prompts as before.

        Why not just call `record_action` again for each past step?
        That would not rebuild everything:
        - The last state shown is needed to describe what changed.
        - The environment's step context only exists while its step is running.
        """
        streaks = getattr(self, "_rejection_streaks", None) or {}
        return {
            "action_history": deepcopy(self._action_history),
            "rejection_streaks": [[_json_key(k), v] for k, v in streaks.items()],
            "previous_observation": deepcopy(self._previous_observation),
        }

    def load_runtime_state(self, state: Dict[str, Any]) -> None:
        """Restore memory saved by `export_runtime_state`."""
        if "action_history" in state:
            self._action_history = deepcopy(state["action_history"])
        if "rejection_streaks" in state:
            self._rejection_streaks = {_tuple_key(k): v for k, v in state["rejection_streaks"]}
        if "previous_observation" in state:
            self._previous_observation = deepcopy(state["previous_observation"])

    def select_action(self, state: Dict[str, Any], env: Any, step: int,
                      max_retries: int = 3) -> Dict[str, Any]:
        """Ask the model for this step's action, and retry if the action is bad.

        The model gets up to `max_retries` extra tries. A retry happens when:
        - the reply has no JSON action we can read, or
        - the action breaks the environment's rules.

        Before each retry, the model is told what went wrong.

        If every try fails, the last action is returned anyway.
        (If the last reply had no readable JSON, that is an empty action.)
        """
        label =self._step_labels[step - 1] if 0 < step <= len(self._step_labels) else f"Step {step}"
        user_msg = self._build_user_message(state, env, step, label)
        self.last_prompt = user_msg

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_msg},
        ]
        # Imported here, not at the top, so tests can swap out fuzzy_bench.runtime.action.
        from fuzzy_bench.runtime.action import validate_action

        # How many times the model has asked for action details this step.
        lookup_count = 0
        # A record of each try, for the trace.
        # One row per model reply, with the errors that caused a retry.
        self.last_attempts = []
        for attempt in range(max_retries + 1):
            response = self._client.chat(messages)
            failures_before = self.parse_failures
            action = self._parse_action(response.content)
            # Progressive action menu:
            # Instead of an action, the model may ask for details on some actions.
            # Its reply then looks like {"request_action_details": [names]}.
            # Answer with those details, and ask again. This does not count as a retry.
            # Limits: after 3 lookups, the model is told to stop asking.
            # If it asks a 5th time, raise an error.
            while (
                self._action_cfg.get("progressive_action_menu")
                and set(action) == {"request_action_details"}
            ):
                from fuzzy_bench.agents.prompts.action_menu import actions, catalog
                names = action["request_action_details"]
                valid_names = actions(self._action_cfg)
                if lookup_count >= 3:
                    details = "Lookup limit reached. Submit your action now."
                elif (
                    not isinstance(names, list)
                    or not names
                    or any(
                        not isinstance(name, str)
                        or (name != "all" and name not in valid_names)
                        for name in names
                    )
                ):
                    details = 'Request declared action names or ["all"].'
                else:
                    details = catalog(
                        self._action_cfg, None if "all" in names else names,
                    )
                if lookup_count >= 4:
                    raise ValueError(
                        "Agent did not submit an action after the detail lookup limit"
                    )
                lookup_count += 1
                # Count the tokens of this lookup reply.
                self.total_input_tokens += response.input_tokens
                self.total_output_tokens += response.output_tokens
                self.total_cache_read_tokens += getattr(
                    response, "cache_read_tokens", 0,
                ) or 0
                self.total_cache_creation_tokens += getattr(
                    response, "cache_creation_tokens", 0,
                ) or 0
                messages.extend([
                    {"role": "assistant", "content": response.content},
                    {"role": "user", "content": details},
                ])
                self.last_prompt += (
                    "\n\n## Action-detail lookup\n" + response.content
                    + "\n\n" + details
                )
                response = self._client.chat(messages)
                failures_before = self.parse_failures
                action = self._parse_action(response.content)
            self.last_response = response.content
            # If the client did not report a token count, guess it as 1 token per 4 characters.
            self.last_prompt_tokens = response.input_tokens or (sum(len(m["content"]) for m in messages) // 4)
            self.total_input_tokens += response.input_tokens
            self.total_output_tokens += response.output_tokens
            self.total_cache_read_tokens += getattr(response, "cache_read_tokens", 0) or 0
            self.total_cache_creation_tokens += getattr(
                response, "cache_creation_tokens", 0,
            ) or 0
            # Save the reasoning from this reply.
            # Each try overwrites it, so in the end it matches the action that is used.
            self.last_reasoning = _reasoning_text(response.content)
            # Case 1: the reply had no JSON action we could read.
            if self.parse_failures > failures_before:
                parse_error = "response did not contain a JSON action"
                self.last_attempts.append({"attempt": attempt + 1, "errors": [parse_error]})
                if attempt < max_retries:
                    print(
                        f"  [llm_policy] retrying (attempt {attempt + 2} of {max_retries + 1})",
                        file=sys.stderr,
                    )
                    retry_msg = (
                        "Your response did not contain a JSON action. Return one JSON "
                        "action object in a ```json code block."
                    )
                    messages.extend([
                        {"role": "assistant", "content": response.content or "(empty response)"},
                        {"role": "user", "content": retry_msg},
                    ])
                    self._record_retry_in_prompt(attempt, response.content, retry_msg)
                    continue
                print(
                    "  [llm_policy] no parseable action after "
                    f"{max_retries + 1} attempts; using an empty action",
                    file=sys.stderr,
                )
                self.last_attempts[-1]["empty_action_used"] = True
                return action

            # Case 2: we have an action. Check it against the environment's rules.
            result = validate_action(
                action, env.action_cfg, engine_check_state(state, env), step, env.domain,
                validation_context=env_validation_context(env),
            )
            if result.valid:
                self.last_attempts.append({"attempt": attempt + 1, "errors": []})
                return action
            self.last_attempts.append({
                "attempt": attempt + 1, "errors": [str(e) for e in result.errors],
            })

            if attempt < max_retries:
                # The action broke a rule. Send the errors to the model and ask for a fix.
                error_msg = (
                    "Your action was REJECTED for these errors:\n"
                    + "\n".join(f"  - {e}" for e in result.errors)
                    + "\n\nFix these issues and return a corrected JSON action."
                    + " Preserve strategic choices from your previous action, including "
                    "respond_to_opportunity accept/decline decisions, unless an error "
                    "specifically says that choice is invalid. Follow the current-step "
                    "Required JSON Shape exactly, satisfy all stated budgets, and only "
                    "use available fields and actions."
                )
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": error_msg})
                self._record_retry_in_prompt(attempt, response.content, error_msg)

        # Every try failed. Return the last action anyway.
        return action

    def _record_retry_in_prompt(self, attempt: int, content: str, feedback: str) -> None:
        """Add a failed try, and what we told the model, to `last_prompt`.

        The trace saves `last_prompt` and `last_response`.
        Adding failed tries here means the trace shows the whole back-and-forth,
        not just the final reply.
        """
        self.last_prompt += (
            f"\n\n## Retry after attempt {attempt + 1}\n"
            + (content or "(empty response)") + "\n\n" + feedback
        )

    def _build_user_message(self, state: Dict[str, Any], env: Any,
                            step: int, label: str) -> str:
        """Write the message the model sees at this step.

        The message has these sections, in order. Each one is skipped if empty.
        - Step header.
        - Reminders from the environment.
        - Errors, if the engine rejected the last action.
        - Recent action history.
        - What changed since the last step.
        - The environment's own step menu.
        - Which actions are allowed and blocked right now.
        - The required JSON shape and a validity checklist.
        - The current state.
        - Pending opportunities, such as offers.

        Which sections appear depends on the action schema:
        flat, grouped, or a list of commands.
        """
        # Some environments block actions in ways the schema cannot describe.
        # Their plugin returns these as {action name: reason}.
        # Actions in this dict are always shown as blocked, never as available.
        check_state = engine_check_state(state, env)
        unavailable = call_optional(
            getattr(env, "_plugin", None), "agent_unavailable", env, check_state, step,
        ) or {}
        available, blocked = self._compute_availability(check_state, {}, step, unavailable)
        # Save facts about this step. `record_action` uses them later
        # to write this step's history entry.
        self._step_context = (step, call_optional(
            self._env_extras, "capture_step_context", env, state, step,
        ) or None)
        command_batch = is_command_batch_schema(self._action_cfg)
        grouped = bool(self._action_cfg.get("groups"))

        # The environment may hide some factors from the state shown to the model.
        # It is never allowed to add factors. Adding one raises an error.
        authorized_state = deepcopy(state)
        display_state = call_optional(
            self._env_extras, "transform_agent_observation",
            env, deepcopy(authorized_state), step,
        ) or authorized_state
        if not isinstance(display_state, dict):
            raise TypeError("transform_agent_observation must return a dict")
        extra_factors = set(display_state) - set(authorized_state)
        if extra_factors:
            raise ValueError(
                "transform_agent_observation cannot add state factors: "
                + ", ".join(sorted(extra_factors))
            )
        # Round decimals to 3 places, to keep the prompt short.
        state_summary = {
            k: round(v, 3) if isinstance(v, float) else v
            for k, v in display_state.items()
        }

        step_header = f"{label} (step {step} of {env.episode_length})" if label else f"Step {step} of {env.episode_length}"
        parts = [
            f"## {step_header}",
        ]

        reminders = call_optional(
            self._env_extras, "format_action_reminders", env, authorized_state, step,
        )
        if reminders:
            parts.append(f"\n{reminders}")

        # If the engine rejected the last action, show the errors and that action.
        pending = getattr(env, "pending_validation_errors", None)
        if pending:
            failed_action = getattr(env, "pending_failed_action", None)
            failed_json = (
                "\n\nYour previous (invalid) action — make the minimum change to fix the errors above, keep everything else:\n"
                + json.dumps(failed_action, indent=2)
                if failed_action else ""
            )
            parts.append(
                "\n## Engine rejected your last action (not applied — fix and resubmit)\n"
                + "\n".join(f"- {e}" for e in pending)
                + "\n\nYou have **one** correction attempt; if it is also rejected, a minimal "
                "fallback action is applied for this step instead."
                + failed_json
            )

        # Recent history: one line per recent step.
        if self._action_history:
            parts.append("\n## Recent Command Batches" if command_batch else "\n## Recent Action History")
            recent_history = self._action_history[-self._history_limit(env):]
            if len(self._action_history) > len(recent_history):
                parts.append(f"  ({len(self._action_history) - len(recent_history)} earlier step(s) omitted)")
            last_idx = len(recent_history) - 1
            for i, ah in enumerate(recent_history):
                step_id = ah.get("label") or f"Step {ah['step']}"
                if command_batch:
                    parts.append(f"  - {step_id}: {ah['summary']}")
                    continue
                utility_suffix = ""
                # Show the utility after each step only when both are true:
                # - the system prompt shows the full utility formula, and
                # - the formula uses no hidden factors.
                # Why the second rule: if the formula uses a hidden factor,
                # the model could work out that hidden value from the utility.
                # (The formula itself still appears in the system prompt.)
                if (
                    self._resolved_show_utility == "full"
                    and not utility_depends_on_hidden_factors(env)
                ):
                    utility_fn = getattr(
                        self._env_extras, "format_history_utility", None,
                    ) if self._env_extras is not None else None
                    if callable(utility_fn):
                        utility_suffix = utility_fn(env, ah["utility"], ah["step"])
                    else:
                        utility_suffix = f" → utility {ah['utility']:.4f}"
                parts.append(f"  - {step_id}: {ah['summary']}{utility_suffix}")
                for line in self._history_selection_lines(ah):
                    parts.append(f"    {line}")
                # The dynamics reasoning is shown for the most recent step only.
                if self._show_dynamics_reasoning(env) and i == last_idx and ah.get("dynamics_reasoning"):
                    parts.append(f"    Dynamics: {ah['dynamics_reasoning']}")

        # What changed since the last step. Only shown if the environment has the hook.
        delta_fn = getattr(
            self._env_extras, "format_state_delta", None,
        ) if self._env_extras is not None else None
        if callable(delta_fn):
            delta = delta_fn(env, self._previous_observation, display_state, step)
            if delta:
                parts.append(f"\n{delta}")
            self._previous_observation = deepcopy(display_state)

        menu = call_optional(
            self._env_extras, "format_step_menu", env, display_state,
        )
        if menu:
            parts.append(f"\n{menu}")

        # The menu of what the model may do this step.
        # - Command schema: list the commands.
        # - Flat schema: list available and blocked settings.
        # - Grouped schema: nothing here. The system prompt already lists the groups.
        if command_batch:
            parts.append(self._command_batch_prompt(step, state))
        elif not grouped:
            style = self._menu_style
            parts.append(f"\n## {style['heading']}\n{style['lede']}\n"
                         + "\n".join(f"- {a}" for a in available))

            # Show at most 8 blocked settings, to keep the prompt short.
            if blocked:
                shown = blocked[:8]
                lines = [f"- {name}: {reason}" for name, reason in shown]
                if len(blocked) > len(shown):
                    lines.append(f"- ... {len(blocked) - len(shown)} more blocked")
                parts.append(f"\n## {style['blocked_heading']}\n" + "\n".join(lines))

        # Structural actions: one-off decisions, like applying or accepting an offer.
        # Split them into available and blocked for this step.
        # Both lists are shown only for a flat schema.
        struct_params = [p for p in self._params if _is_structural_param(p)]
        active_struct_params = [
            p for p in struct_params
            if p["name"] not in unavailable
            and is_param_active(p, check_state, {}, step, action_schema=self._action_cfg)
        ]
        active_struct = [p["name"] for p in active_struct_params]
        struct_blocked = [
            (p["name"], unavailable.get(p["name"]) or self._blocked_reason(p, check_state, step))
            for p in struct_params
            if p["name"] not in active_struct
        ]
        struct_available = self._structural_action_info(active_struct_params)
        if struct_available and not command_batch and not grouped:
            parts.append(
                "\n## Available Structural Actions\n"
                f"Valid structural action names this step: {', '.join(f'`{n}`' for n in active_struct)}\n"
                + "\n".join(struct_available)
            )
        if struct_blocked and not command_batch and not grouped:
            shown_s = struct_blocked[:8]
            slines = [f"- {n}: {r}" for n, r in shown_s]
            if len(struct_blocked) > len(shown_s):
                slines.append(f"- ... {len(struct_blocked) - len(shown_s)} more blocked")
            parts.append(
                "\n## Blocked Structural Actions\n"
                "Do not include these names in `structural_actions` this step. "
                "Any structural action not listed above as available is also invalid.\n"
                + "\n".join(slines)
            )

        # Flat schema only: show the required JSON shape and the validity checklist.
        if not command_batch and not grouped:
            if self._menu_style["output_shape"]:
                shape = self._output_shape_block(
                    # Each available line starts with the setting name in backticks.
                    # This pulls that name back out.
                    {a.split("`")[1] for a in available if "`" in a},
                    set(active_struct),
                )
                if shape:
                    parts.append(shape)
            parts.append(
                call_optional(self._env_extras, "validity_checklist", env, check_state, step)
                or _GENERIC_VALIDITY_CHECKLIST
            )

        # The current state and pending opportunities.
        # A command schema leaves these out.
        if not command_batch:
            parts.append(f"\n## Current State\n```json\n{json.dumps(state_summary, indent=2)}\n```")

            opp_text = self._format_pending_opportunities(env, step)
            if opp_text:
                parts.append(f"\n{opp_text}")

        return "\n".join(p for p in parts if p)

    def _format_pending_opportunities(self, env: Any, step: int) -> str:
        """Ask the environment to describe open opportunities, such as offers.

        Returns an empty string if the environment has no such hook.
        """
        fn = getattr(self._env_extras, "format_pending_opportunities", None)
        if not callable(fn):
            return ""
        # Different environments' hooks take different arguments.
        # Pass only the arguments this hook accepts.
        accepted = inspect.signature(fn).parameters
        kwargs = {
            name: value for name, value in (
                ("step", step),
                ("reveal_utility", self._resolved_show_utility == "full"),
            ) if name in accepted
        }
        return fn(env, **kwargs)

    def _command_batch_prompt(self, step: int, state: Dict[str, Any]) -> str:
        """For a command schema: list the commands allowed this step, and a short checklist."""
        valid = []
        lines = [
            "\n## Available CLI Commands This Step",
            "Return `{\"commands\": [...]}`. Each command object is flat: put arguments next to `name`, not inside `args`.",
        ]
        for p in self._params:
            if p.get("parameter_group") != "commands":
                continue
            if not is_param_active(p, state, {}, step, action_schema=self._action_cfg):
                continue
            valid.append(p["name"])
            desc = p.get("description", "").strip()
            args = p.get("arguments", []) or []
            if args:
                arg_bits = []
                for a in args:
                    req = "required" if a.get("required") else "optional"
                    vals = a.get("values") or []
                    val_text = f" one of {vals}" if vals else ""
                    arg_bits.append(f'{a["name"]} ({req}{val_text})')
                lines.append(f'- `{p["name"]}`: {desc} Args: {", ".join(arg_bits)}')
            else:
                lines.append(f'- `{p["name"]}`: {desc}')
        if valid:
            lines.append("\nValid command names: " + ", ".join(f"`{n}`" for n in valid))
        lines.extend([
            "",
            "Command-batch checklist:",
            "- Use only command names listed above.",
        ])
        lines.extend(call_optional(self._env_extras, "command_batch_checklist", self._env) or [])
        return "\n".join(lines)

    def _compute_availability(
        self, state: Dict, action: Dict, step: int, unavailable: Dict[str, str],
    ):
        """Sort the non-structural settings into two lists for this step.

        Returns `(available, blocked)`:
        - `available`: one line per allowed setting, saying what value it takes.
        - `blocked`: one `(name, reason)` pair per setting that is not allowed.

        A setting is blocked if any of these is true:
        - the environment's plugin blocked it (it is in `unavailable`),
        - its availability rule in `action.yaml` is not met, or
        - the environment's `activity_availability` hook says no.
        """
        available = []
        blocked = []
        for p in self._params:
            if _is_structural_param(p):
                continue
            name = p["name"]
            if name in unavailable:
                blocked.append((name, unavailable[name]))
            elif not is_param_active(p, state, action, step, action_schema=self._action_cfg):
                blocked.append((name, self._blocked_reason(p, state, step)))
            else:
                # The setting passes the normal rules.
                # The environment's hook may still block it. The hook returns either:
                # - None: no opinion, so the setting is available, or
                # - (is_available, text): if available, the text is added to its line;
                #   if not, the text is the reason it is blocked.
                gate = call_optional(
                    self._env_extras, "activity_availability", self._env, p, state, step,
                ) or None
                if gate is None:
                    available.append(self._time_activity_info(p))
                elif gate[0]:
                    available.append(self._time_activity_info(p) + gate[1])
                else:
                    blocked.append((name, gate[1]))
        return available, blocked

    def _time_activity_info(self, param: Dict) -> str:
        """Write one short line saying what value a setting takes.

        Examples of the output:
        - `sleep`: number in [0, 80]
        - `major`: one of `cs`, `math`, ...
        - `course`: object with `subject`. Example: `{"subject": "cs"}`
        """
        name = param["name"]
        ptype = param.get("type", "")
        args = param.get("arguments", []) or []
        required = [a for a in args if a.get("required")]

        def _enum_values(a: Dict) -> str:
            # List the allowed values. Show at most 12, then "...".
            vals = a.get("values") or []
            if not vals:
                return ""
            shown = vals[:12]
            suffix = ", ..." if len(vals) > len(shown) else ""
            return " one of " + ", ".join(f"`{v}`" for v in shown) + suffix

        def _example_value(a: Dict):
            # Pick an example value. The environment's hook gets the first say.
            # Otherwise use the first allowed value, or a placeholder.
            atype = str(a.get("type") or "").lower()
            vals = a.get("values") or []
            example = call_optional(self._env_extras, "activity_example_value", self._env, a)
            if example not in (None, ""):
                return example
            if atype == "enum":
                return vals[0] if vals else "value"
            if atype == "list":
                return ["value"]
            return "value"

        if ptype == "parameterized_list":
            req_fields = ", ".join(
                f"`{a['name']}`{_enum_values(a)}" for a in required
            )
            example = {a["name"]: _example_value(a) for a in required}
            return (
                f"`{name}`: one object or a list of objects, each with {req_fields}. "
                f"Example: `{json.dumps([example])}`"
            )
        if ptype == "parameterized":
            req_fields = ", ".join(
                f"`{a['name']}`{_enum_values(a)}" for a in required
            )
            example = {a["name"]: _example_value(a) for a in required}
            return (
                f"`{name}`: object with {req_fields}. "
                f"Example: `{json.dumps(example)}`"
            )
        if ptype == "enum":
            values = param.get("values") or []
            if values:
                shown = values[:12]
                suffix = ", ..." if len(values) > len(shown) else ""
                return f"`{name}`: one of " + ", ".join(
                    f"`{value}`" for value in shown) + suffix
            return f"`{name}`: enum"
        if ptype in ("continuous", "numeric", "integer"):
            bounds = param.get("range")
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                low, high = bounds
                if low is not None and high is not None:
                    return f"`{name}`: number in [{low}, {high}]"
                if low is not None:
                    return f"`{name}`: number >= {low}"
                if high is not None:
                    return f"`{name}`: number <= {high}"
            return f"`{name}`: number"
        return f"`{name}`: {self._menu_style['value_hint']}"

    def _blocked_reason(self, param: Dict, state: Dict, step: int) -> str:
        """Explain, in words, why a setting is blocked this step.

        The first reason found is used:
        1. The environment's `activity_blocked_reason` hook.
        2. The same message the validator would give.
        3. The setting's "when" rule from `action.yaml`.
        4. The fallback text "prerequisite not met".
        """
        env_reason = call_optional(
            self._env_extras, "activity_blocked_reason", self._env, param, state, step,
        )
        if env_reason:
            return env_reason
        avail = param.get("availability")
        return ActionValidator._check_avail(
            ActionConfig._parse_param(param), step, state, {},
        ) or (
            f"requires {avail['when']}" if isinstance(avail, dict) and avail.get("when")
            else "prerequisite not met"
        )

    def _structural_action_info(self, params: List[Dict]) -> list:
        """Describe each given structural action: what it does, its arguments, and its JSON format."""
        lines = []
        for p in params:
            name = p["name"]
            desc = p.get("description", "").strip()
            args = agent_visible_arguments(p.get("arguments"))
            if args:
                arg_strs = []
                for a in args:
                    req = "required" if a.get("required") else "optional"
                    multi = " (can pick multiple)" if a.get("multi") else ""
                    arg_strs.append(f'{a["name"]}: {argument_constraint(a)} ({req}){multi}')
                arg_fmt_parts = [f'"{a["name"]}": ...' for a in args]
                arg_fmt = ", ".join(arg_fmt_parts)
                lines.append(
                    f'- {name}: {desc}\n'
                    f'  Arguments: {"; ".join(arg_strs)}\n'
                    f'  Format: {{"name": "{name}", "args": {{{arg_fmt}}}}}')
            else:
                lines.append(f'- {name}: {desc}\n  Format: "{name}"')
        return lines

    def _history_selection_lines(self, entry: Dict[str, Any]) -> List[str]:
        """The environment's extra lines for one history entry."""
        lines = entry.get("selection_lines")
        if isinstance(lines, list):
            return [str(line) for line in lines]
        # Older entries may not have these lines saved.
        # Build them now from the saved events. The step context is gone, so pass None.
        return [str(line) for line in call_optional(
            self._env_extras, "format_history_events",
            None, {}, entry.get("selection_events") or [], None, None,
        ) or []]

    def _output_shape_block(self, available_names, structural_names) -> str:
        """Show an example JSON with the right shape, using only actions allowed this step.

        Each field is placed inside the group that `action.yaml` puts it in.
        Returns an empty string if the actions have no groups.
        """
        by_group: Dict[str, List[Dict]] = {}
        for parameter in self._params:
            name = parameter.get("name")
            if name not in available_names and name not in structural_names:
                continue
            by_group.setdefault(str(parameter.get("group") or ""), []).append(parameter)
        if not by_group or list(by_group) == [""]:
            return ""
        kinds = {
            str(group.get("name")): str(group.get("kind") or "")
            for group in self._action_cfg.get("groups", [])
        }
        shape: Dict[str, Any] = {}
        for group, parameters in by_group.items():
            if not group:
                continue
            # An "event_list" group is a list of {name, args} items.
            # Any other group is a dict of {field name: value}.
            if kinds.get(group) == "event_list":
                shape[group] = [{
                    "name": parameters[0].get("name"),
                    "args": {"...": "..."},
                }]
            else:
                shape[group] = {
                    str(parameter.get("name")): "..."
                    for parameter in parameters
                }
        return (
            "\n## Required JSON Shape\n"
            "Every field must sit inside its group. Do not put an action name at "
            "the top level. Omit groups you are not using this step.\n"
            "```json\n" + json.dumps(shape, indent=2) + "\n```"
        )

    def _parse_action(self, content: str) -> Dict[str, Any]:
        """Pull the JSON action out of the model's reply.

        Where it looks, in order:
        1. Inside a ```json code block.
        2. The first `{ ... }` in the reply that is a valid JSON object.

        If nothing is found, it adds 1 to `parse_failures` and returns an empty dict.
        """
        def load_object(raw: str) -> Dict[str, Any] | None:
            # Read `raw` as a JSON object. Return None if that fails.
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                # Models often leave a comma before a closing `]` or `}`.
                # Remove those commas and try again.
                # Commas inside quoted text are kept.
                chars = []
                in_string = False
                escaped = False
                i = 0
                while i < len(raw):
                    char = raw[i]
                    if in_string:
                        chars.append(char)
                        if escaped:
                            escaped = False
                        elif char == "\\":
                            escaped = True
                        elif char == '"':
                            in_string = False
                        i += 1
                        continue
                    if char == '"':
                        in_string = True
                        chars.append(char)
                    elif char == ",":
                        j = i + 1
                        while j < len(raw) and raw[j].isspace():
                            j += 1
                        if j >= len(raw) or raw[j] not in "]}":
                            chars.append(char)
                    else:
                        chars.append(char)
                    i += 1
                try:
                    parsed = json.loads("".join(chars))
                except json.JSONDecodeError:
                    return None
            return parsed if isinstance(parsed, dict) else None

        content = content or ""
        # Try 1: a ```json code block.
        m = re.search(r"```(?:json)?\s*\n(.*?)\n```", content, re.DOTALL)
        if m:
            parsed = load_object(m.group(1))
            if parsed is not None:
                return parsed
        # Try 2: walk through the reply. At each `{`, find its matching `}`
        # by counting brackets, and try to read the text between them.
        for i, c in enumerate(content):
            if c != "{":
                continue
            depth = 0
            for j in range(i, len(content)):
                if content[j] == "{":
                    depth += 1
                elif content[j] == "}":
                    depth -= 1
                    if depth == 0:
                        parsed = load_object(content[i:j + 1])
                        if parsed is not None:
                            return parsed
                        break
        self.parse_failures += 1
        print(
            "  [llm_policy] could not parse a JSON action from the model response "
            f"(response head: {content[:160]!r})",
            file=sys.stderr,
        )
        return {}


def _reasoning_text(content: str | None) -> str:
    """Return the text inside the reply's `<reasoning>` tags, or an empty string if there are none."""
    match = re.search(
        r"<reasoning>(.*?)</reasoning>", content or "", re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def _json_key(key: Any) -> Any:
    """Turn tuples into lists, so the key can be saved as JSON. Works on nested tuples too."""
    return [_json_key(k) for k in key] if isinstance(key, tuple) else key


def _tuple_key(key: Any) -> Any:
    """Undo `_json_key`: turn lists back into tuples, so the key can be used in a dict."""
    return tuple(_tuple_key(k) for k in key) if isinstance(key, list) else key


def _is_structural_param(param: Dict[str, Any]) -> bool:
    """Return True if this setting is a structural action (a one-off decision, not an amount of time)."""
    return param.get("parameter_group") == "structural" or param.get("type") in {
        "structural",
        "trigger",
    }
