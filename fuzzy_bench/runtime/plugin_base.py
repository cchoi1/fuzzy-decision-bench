"""The base class for environment plugins.

What a plugin is:
The code that is special to one environment.
The engine itself is shared by every environment. The plugin adds the parts that differ.

How to write one:
- Put it in `environments/<name>/plugin.py`, as a class named `Plugin`.
- Make it a subclass of `EnvironmentPlugin`.
- Override only the hooks you need. A "hook" is a method the engine calls at a set time.
- Every hook here has a safe default. So an empty subclass already works.

Words used below:
- "Action": the agent's choice for this step, as a dict.
- "Dynamics": the language model that predicts the next state.

The order of hooks in one step:
  1. `check_early_return`: may skip the whole step. Runs before the action is checked.
  2. `pre_dynamics`: may change the action. Runs before the dynamics model.
     (Then the dynamics model runs, along with any code phases listed in `dynamics.yaml`.)
  3. `post_dynamics`: runs right after the dynamics model.
  4. `finalize_transition_state`: applies each factor's rules to the new state.
  5. `resolve_outcomes`: sets the factors marked `dynamics: outcome_resolver`.
  6. `on_post_step`: last cleanup for the step.
After the step, `is_terminal` is asked whether the episode should end early.

At the start of an episode, `on_reset` runs once, after the first state is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Tuple

from fuzzy_bench.runtime.issues import ValidationIssue, issue
from fuzzy_bench.runtime.output_contract import OutputContract
from fuzzy_bench.runtime.state import Owner, StrEnum, apply_yaml_state_constraints

@dataclass
class StepContext:
    """The data for one step. It is passed from hook to hook.

    - `env`: the environment (`MDPEnv`).
    - `step`: the number of the step being run. Steps start at 1.
    - `old_state`: the state before the step.
    - `action`: the agent's action. `pre_dynamics` may replace it.
    - `transition`: what the dynamics model returned (a `TransitionResult`).
    - `proposed_state`: the state after dynamics. Code phases may change it.
    - `final_state`: the state after every rule and outcome.
    - `phase_data`: extra data that `pre_dynamics` hands to `post_dynamics`.
    - `warnings`: messages that end up in the step's `info["warnings"]`.
    """

    env: Any
    step: int
    old_state: Dict[str, Any]
    action: Dict[str, Any]
    transition: Any = None
    proposed_state: Dict[str, Any] | None = None
    final_state: Dict[str, Any] | None = None
    phase_data: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class EnvironmentPlugin:
    """A plugin that does nothing. Make a subclass, and override only what you need."""

    def __init__(self, **_: Any) -> None:
        """Accept the engine's settings, and ignore them.

        The engine passes things like the model name, the seed, and the configs.
        A subclass can read the ones it needs.
        """
        pass

    # ── Episode lifecycle ──────────────────────────────────────────────

    def on_reset(self, env: Any) -> None:
        """Run once per episode, after the first state is built."""
        pass

    # ── Step hooks ────────────────────────────────────────────────────

    def check_early_return(self, env: Any, action: Dict[str, Any]) -> str | None:
        """Decide whether to skip this step.

        Return a warning message to skip the step. Return None to run it as normal.

        For a skipped step:
        - The engine does not check the action, and does not run dynamics.
        - The state does not change.
        - The step still counts toward `episode_length`.
        """
        return None

    def pre_dynamics(
        self, env: Any, action: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Change the action before dynamics runs, if needed.

        Returns `(action, data)`:
        - `action`: the action to use from here on.
        - `data`: a dict of extra data. It is passed to `post_dynamics`.
        """
        return action, {}

    def run_pre_transition(self, ctx: StepContext) -> StepContext:
        """Run the stage before dynamics.

        By default it calls `pre_dynamics`, then saves the returned data in `ctx.phase_data`.
        Override this instead of `pre_dynamics` if you want to work on `ctx` directly.
        """
        action, data = self.pre_dynamics(ctx.env, ctx.action)
        ctx.action = action
        if isinstance(data, dict):
            ctx.phase_data.update(data)
        return ctx

    def post_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
        transition: Any,
        context: Dict[str, Any],
    ) -> None:
        """Runs right after dynamics.

        `transition` is what dynamics returned.
        `context` is the data that `pre_dynamics` returned.
        """
        pass

    def run_post_transition(self, ctx: StepContext) -> StepContext:
        """Run the stage after dynamics.

        By default it calls `post_dynamics`.
        Override this instead if you want to work on `ctx` directly.
        """
        self.post_dynamics(ctx.env, ctx.action, ctx.transition, ctx.phase_data)
        return ctx

    def finalize_transition_state(
        self,
        env: Any,
        old_state: Dict[str, Any],
        new_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply each factor's rules to the new state, and return the result.

        By default it applies the rules written in `state.yaml`:
        keep numbers in range, never let "ratchet" factors go down,
        and never change "fixed" factors.
        (See `runtime/state.py`.)

        Override this to add rules for one environment.
        """
        return apply_yaml_state_constraints(old_state, new_state, env.state_cfg)

    def on_post_step(
        self, env: Any, action: Dict[str, Any], old_state: Dict[str, Any]
    ) -> None:
        """Runs at the very end of a step, after outcomes are set.

        `old_state` is the state from before the step.
        """
        pass

    def is_terminal(self, env: Any, state: Dict[str, Any]) -> bool:
        """Return True to end the episode early.

        The engine asks after every step, including skipped steps.
        Use it for events such as going bankrupt or being fired.
        By default, an episode only ends after `episode_length` steps.
        """
        return False

    def run_post_step(self, ctx: StepContext) -> StepContext:
        """Run the end-of-step stage.

        By default it calls `on_post_step`.
        Override this instead if you want to work on `ctx` directly.
        """
        self.on_post_step(ctx.env, ctx.action, ctx.old_state)
        return ctx

    def run_declared_phase(self, hook: str, ctx: StepContext) -> StepContext:
        """Run a code phase that is listed in `dynamics.yaml`.

        The phase names its hook as "plugin.<method name>",
        for example "plugin.apply_tuition".
        That method of this plugin is called with `ctx`. It may change `ctx`.
        It may return `ctx`, or None. Either way, `ctx` is returned.

        Raises:
        - ValueError if the hook does not start with "plugin.".
        - AttributeError if this plugin has no such method.
        """
        prefix = "plugin."
        if not hook.startswith(prefix):
            raise ValueError(f"unsupported declared phase hook {hook!r}")
        fn = getattr(self, hook[len(prefix):], None)
        if not callable(fn):
            raise AttributeError(f"unknown declared phase hook {hook!r}")
        return fn(ctx) or ctx

    def validate_dynamics_transition(
        self,
        old_state: Dict[str, Any],
        new_state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        dynamics_meta: Dict[str, Any] | None = None,
    ) -> None:
        """Check an answer from the dynamics model.

        Raise ValueError to reject the answer. The dynamics model is then asked again.
        Return normally to accept it.
        """
        pass

    # ── Outcome resolution ────────────────────────────────────────────

    def resolve_outcomes(
        self,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        rng: Any,
        *,
        resolution_history: List[Dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Decide the outcome factors for this step. Return them as `{factor: value}`.

        Outcome factors are the ones marked `dynamics: outcome_resolver`.
        Only this hook may set them. The dynamics model may not.

        `resolution_history` lists the earlier outcome scores in this episode.
        The engine also passes `rarity_label` and `episode_length` in `kwargs`.

        The engine cleans the returned values before using them.
        For a numeric factor: the number is kept inside the factor's range,
        and a value that is not a number is dropped.
        """
        return {}

    # ── Fallback action ───────────────────────────────────────────────

    def fallback_action(self) -> Dict[str, Any]:
        """Return a simple action that is always allowed.

        It is used when the agent fails to give a valid action.
        """
        return {}

    def extra_fallback_actions(
        self, env: Any, previous_action: Dict[str, Any] | None,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Return more backup actions to try, after `fallback_action`.

        Each item is `(source, action)`. `source` is a short label for where the action came from.
        """
        return []

    def action_validation_context(self, env: Any) -> Dict[str, Any]:
        """Return extra settings for checking actions.

        They are combined with the domain's `action_validation_context`.
        Where both set the same key, the value from here wins.
        """
        return {}

    # ── Dynamics LLM structured output ────────────────────────────────

    def dynamics_response_format(self) -> Dict[str, Any] | None:
        """Return a JSON schema that the dynamics model's reply must follow, or None.

        The shape is:
            {"type": "json_schema", "name": ..., "schema": ..., "strict": True or False}
        None means the reply's shape is not forced.
        """
        return None

    def dynamics_result_only(self) -> bool:
        """Return True if the dynamics model replies only with judged results, not state changes."""
        return False

    def dynamics_max_attempts(self) -> int:
        """Return how many times to ask the dynamics model, before giving up on one step."""
        return 3

    def dynamics_fail_on_invalid_response(self) -> bool:
        """Return True to raise an error when the dynamics model never gives a valid answer.

        If False, the old state is kept, and the episode goes on.
        """
        return False

    def dynamics_engine_computes_changed_factors(self) -> bool:
        """Return True to have the engine work out which factors changed.

        The list goes in `info["dynamics_meta"]["changed_factors"]`.
        """
        return False

    def dynamics_output_contract(self) -> OutputContract | None:
        """Return the rules for extra fields in the dynamics reply, or None.

        These are fields beside the state changes, such as decisions or scores.
        See `runtime/output_contract.py`.
        If None, the environment's own `output_contract` config is used, if it has one.
        """
        return None

    def build_dynamics_model(
        self,
        *,
        env: Any,
        dynamics_cfg: Dict[str, Any],
        default_model_kwargs: Dict[str, Any],
    ) -> Any | None:
        """Return a custom dynamics model, or None to use the standard one.

        `default_model_kwargs` are the settings the standard model would get.
        A custom model can reuse them.
        """
        return None

    def dynamics_prompt_state_transform(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Change the state that the dynamics model is shown. By default, it is shown as is."""
        return state

    def dynamics_prompt_action_transform(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """Change the action that the dynamics model is shown. By default, it is shown as is."""
        return action

    def dynamics_prompt_context(
        self,
        env: Any,
        state: Dict[str, Any],
        action: Dict[str, Any],
        step: int,
        labels: Any = None,
    ) -> str:
        """Return extra text to add to this step's dynamics prompt. An empty string means none.

        `labels` is the list of step labels from the domain config.
        """
        return ""

    # ── Interactive episode CLI ───────────────────────────────────────
    # These hooks are used by the command-line tool for stepping through an episode by hand.
    # `show` and `step` are commands in that tool.

    def interactive_status_lines(
        self, session: Dict[str, Any], state: Dict[str, Any],
    ) -> List[str]:
        """Return lines that `show` prints after the current state. For example, a pace check."""
        return []

    def interactive_action_summary(self, action: Dict[str, Any]) -> str:
        """Return a short summary of one past action, for the history that `show` prints."""
        return ""

    def interactive_detail_lines(self, state: Dict[str, Any]) -> List[str]:
        """Return extra sections that `show` prints after the action history."""
        return []

    def interactive_step_lines(self, next_state: Dict[str, Any]) -> List[str]:
        """Return lines that `step` prints about the new state."""
        return []

    def interactive_last_step_lines(self, step_number: int, step: Dict[str, Any]) -> List[str]:
        """Return lines that `show` prints about the last committed step (its trace record)."""
        return []

    # ── Preview / snapshot ────────────────────────────────────────────

    def runtime_attr_prefixes(self) -> Tuple[str, ...]:
        """Return name prefixes of extra `env` attributes to save and put back.

        Every `env` attribute whose name starts with one of these prefixes is saved before a step.
        It is put back after a preview step, or after a step that fails.
        Use this for data the plugin stores on `env` during a step.
        """
        return ()


# ── The phase list in dynamics.yaml ──────────────────────────────────────────

class PhaseType(StrEnum):
    """What runs in a phase."""

    CODE = "code"
    LLM = "llm"
    RESOLVER = "resolver"
    DERIVED = "derived"
    NOOP = "noop"


# The owner a phase gets when it does not name one.
_DEFAULT_OWNER = {PhaseType.LLM: Owner.LLM, PhaseType.RESOLVER: Owner.RESOLVER, PhaseType.DERIVED: Owner.DERIVED}


@dataclass(frozen=True)
class PhaseSpec:
    """One phase: its name, what runs, whose writes it makes, and (for code) the hook."""

    name: str
    type: PhaseType
    owner: Owner
    hook: str | None = None


def read_phases(raw: Mapping[str, Any]) -> tuple[tuple[PhaseSpec, ...], tuple[ValidationIssue, ...]]:
    """Read the phase list in `dynamics.yaml`: the stages one step runs, in order.

    Each phase names its `type`, which says what runs, and optionally an `owner`
    (whose writes its changes count as) and, for a code phase, a `hook`:
    "llm" runs the dynamics model; "code" and "derived" run the plugin method named
    by `hook` (see `run_declared_phase`); "noop" runs nothing. Without a
    `dynamics.yaml`, a step runs the dynamics model once.

    Returns `(phases, problems)`. A phase without a name is skipped.
    """
    issues: list[ValidationIssue] = []
    phases: list[PhaseSpec] = []
    for idx, entry in enumerate(raw.get("phases", []) or []):
        path = f"phases[{idx}]"
        if not isinstance(entry, dict):
            issues.append(issue("phase must be a mapping", path=path))
            continue
        name = str(entry.get("name") or "")
        if not name:
            issues.append(issue("phase missing name", path=path))
            continue
        phase_type = _enum(PhaseType, entry.get("type"), PhaseType.NOOP, f"{path}.type", issues)
        owner = _enum(Owner, entry.get("owner") or _DEFAULT_OWNER.get(phase_type, Owner.ENGINE),
                      Owner.ENGINE, f"{path}.owner", issues)
        if phase_type == PhaseType.CODE and not entry.get("hook"):
            issues.append(issue("code phase requires hook", path=path, code="missing_hook"))
        phases.append(PhaseSpec(name=name, type=phase_type, owner=owner, hook=entry.get("hook")))
    return tuple(phases), tuple(issues)


def _enum(enum_cls, value: Any, default, path: str, issues: list[ValidationIssue]):
    """`value` as a member of `enum_cls` (case does not matter); `default` and a problem if it is unknown."""
    try:
        return enum_cls(str(value).lower())
    except ValueError:
        issues.append(issue(f"unknown value {value!r}", path=path))
        return default
