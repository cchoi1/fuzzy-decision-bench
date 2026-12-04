"""Run one environment as a Markov decision process (MDP).

What an MDP is here:
A loop. At each step, the agent picks an action, and the engine works out the next state.
At the end of the episode, there is one reward (the score).

The engine knows nothing about any one environment. It only does these jobs:
- builds the first state (see `runtime/initial_state.py`),
- checks each action against `action.yaml` (see `runtime/action.py`),
- asks the dynamics model for the next state (see `runtime/dynamics.py`),
- applies each factor's rules (see `EnvironmentPlugin.finalize_transition_state`),
- scores the episode with `utility.yaml` (see `runtime/utility.py`).

The code for one environment lives in its `plugin.py` (see `plugin_base.py`).

Optional `domain` keys the engine reads:
- `action_validation_context`: default settings for checking actions.
- `missing_initial_state_message`: the error to show when no first state exists.
- `step_labels`: a name for each step. It is passed to the dynamics model.
"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin, StepContext, read_phases
from fuzzy_bench.runtime.initial_state import initialize_state, load_init_subtypes
from fuzzy_bench.runtime.action import validate_action
from fuzzy_bench.runtime.dynamics import LLMDynamicsModel
from fuzzy_bench.runtime.utility import compute_reward


# ── Plugin loader ────────────────────────────────────────────────────

def _load_plugin(env_name: str, **kwargs: Any) -> EnvironmentPlugin:
    """Load the `Plugin` class from `environments/<env_name>/plugin.py`, and create it.

    - If there is no `plugin.py`, or it has no `Plugin` class: use the base plugin, which does nothing.
    - If `plugin.py` exists but fails to import: raise the error.
      Why: a broken plugin should be noticed, not quietly replaced.
    """
    from fuzzy_bench.runtime.loader import env_module_name, import_env_module

    module_name = env_module_name(env_name, "plugin")
    try:
        mod = import_env_module(env_name, "plugin")
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        return EnvironmentPlugin(**kwargs)
    cls = getattr(mod, "Plugin", None)
    return cls(**kwargs) if cls is not None else EnvironmentPlugin(**kwargs)


# ── Helpers ─────────────────────────────────────────────────────────

def _pick_persona(personas: Any, name: str) -> Dict[str, Any]:
    """Return the utility persona called `name`, from `utility.yaml`.

    A utility persona is the goal the episode is scored against.
    `personas` may be a list of dicts, or a dict keyed by name.

    Returns `{}` if there are no personas, or if a dict has no such name.
    Raises ValueError if a non-empty list has no persona with that name.
    """
    if isinstance(personas, list):
        if not personas:
            return {}
        match = next((p for p in personas if p.get("name") == name), None)
        if match is None:
            valid = [p.get("name") for p in personas if isinstance(p, dict)]
            raise ValueError(
                f"Unknown utility persona '{name}'. "
                f"Valid names: {valid}. "
                f"Pass --utility <name> with one of these values."
            )
        return match
    return personas.get(name, {}) if isinstance(personas, dict) else {}


# ── Transition dispatch ─────────────────────────────────────────────

@dataclass(frozen=True)
class TransitionResult:
    """The result of one call to the dynamics model.

    - `next_state`: the full state after the step.
    - `rarity_label`: how unusual the dynamics model judged the outcome to be, if it said.
    - `dynamics_meta`: extra details from the dynamics model, such as warnings.
    """

    next_state: Dict[str, Any]
    rarity_label: str | None = None
    dynamics_meta: Dict[str, Any] | None = None


class InvalidActionError(Exception):
    """Raised when an action breaks the rules in `action.yaml`.

    `errors` is the list of what is wrong.
    """

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__(f"Invalid action: {errors}")


# ── Environment ─────────────────────────────────────────────────────

class MDPEnv:
    """One environment, built from its YAML files and its plugin.

    How to use it:
        env = MDPEnv("<env_name>", persona="<persona_name>", seed=0)
        state = env.reset()
        for _ in range(env.episode_length):
            state, reward, done, info = env.step(action)

    The reward is 0.0 at every step except the last.
    The last step returns the episode's score.

    What happens with an invalid action:
    1. The first invalid action in a step returns `info["valid_action"] = False`,
       and the problems in `info["errors"]`. Nothing changes. The step does not move on.
    2. The caller may then send one corrected action.
    3. If that is also invalid, `InvalidActionError` is raised.
    `preview_step` raises `InvalidActionError` straight away, with no second try.
    """

    def __init__(
        self,
        env_name: str,
        persona: str = "default",
        seed: int = 0,
        llm_client: Any = None,
        dynamics_model: str = "gpt-5.5",
        dynamics_temperature: float = 0.0,
        dynamics_mode: str | None = None,
        dynamics_prompt: str | None = None,
        init_idx: int | None = None,
        state_init_dir: str | None = None,
        utility_persona: str | None = None,
    ):
        """Load the environment's config, its plugin, and its dynamics model.

        Args:
            env_name: The environment's folder name under `environments/`.
            persona: Which bank of starting states to use.
            seed: The seed for the random number generator.
            llm_client: The client used to call language models.
            dynamics_model: The name of the dynamics model.
            dynamics_temperature: The dynamics model's temperature.
            dynamics_mode: "llm" or "noop". If not given, the environment's own setting is used.
            dynamics_prompt: Use a different dynamics prompt than the default.
            init_idx: Always start from this index in the bank of starting states.
            state_init_dir: The folder that holds the bank. The default is "state_init".
            utility_persona: The goal used for scoring. If not given, `persona` is used.
        """
        self.dynamics_prompt_override = dynamics_prompt
        # Imported here, not at the top of the file.
        # Why: the loader imports runtime.action when it loads,
        # so importing it at the top here would be circular.
        from fuzzy_bench.runtime.loader import load_environment
        env_data = load_environment(env_name, dynamics_prompt=dynamics_prompt)
        self.env_name = env_name
        self.env_dir = env_data["env_dir"]
        self.dynamics_prompt_name = env_data.get("dynamics_prompt_name")
        self.domain = env_data["domain"]
        self.state_cfg = env_data["state"]
        self.action_cfg = env_data["action"]
        self.utility_cfg = env_data["utility"]
        self.output_contract = env_data.get("output_contract")
        # The phase list in dynamics.yaml (empty: one dynamics call per step).
        self.phases, _ = read_phases(env_data.get("dynamics_cfg") or {})

        self.episode_length = self.domain["episode_length"]
        self.persona_name = persona
        self.utility_persona_name = utility_persona or persona
        self.persona_cfg = _pick_persona(
            self.utility_cfg.get("personas", []), self.utility_persona_name)
        self.shared_utility = self.utility_cfg.get("shared", {})

        self.seed = seed
        self.rng = random.Random(seed)
        self.dynamics_mode = dynamics_mode or env_data["dynamics_mode"]
        self.state_init_dir = state_init_dir

        self._plugin = _load_plugin(
            env_name,
            llm_client=llm_client,
            dynamics_model=dynamics_model,
            dynamics_temperature=dynamics_temperature,
            state_cfg=self.state_cfg,
            action_cfg=self.action_cfg,
            seed=seed,
        )

        # Build the dynamics model, only in "llm" mode.
        # The plugin may supply its own model. If it does not, the standard one is used.
        self.dynamics: Any | None = None
        if self.dynamics_mode == "llm":
            _dyn_opts = self.domain.get("dynamics", {}) or {}
            model_kwargs = dict(
                dynamics_prompt=env_data.get("dynamics_prompt", ""),
                model=dynamics_model,
                temperature=dynamics_temperature,
                llm_client=llm_client,
                state_cfg=self.state_cfg,
                action_cfg=self.action_cfg,
                transition_validator=self._plugin.validate_dynamics_transition,
                output_contract=(
                    self._plugin.dynamics_output_contract()
                    or self.output_contract
                ),
                state_delta_key_aliases=_dyn_opts.get("state_delta_key_aliases"),
                non_structural_action_heading=_dyn_opts.get(
                    "non_structural_action_heading", "Action parameters"
                ),
                response_format=self._plugin.dynamics_response_format(),
                result_only=self._plugin.dynamics_result_only(),
                max_attempts=self._plugin.dynamics_max_attempts(),
                fail_on_invalid_response=self._plugin.dynamics_fail_on_invalid_response(),
                prompt_context_builder=lambda state, action, step, labels: (
                    self._plugin.dynamics_prompt_context(self, state, action, step, labels)
                ),
                prompt_state_transform=self._plugin.dynamics_prompt_state_transform,
                prompt_action_transform=self._plugin.dynamics_prompt_action_transform,
            )
            self.dynamics = self._plugin.build_dynamics_model(
                env=self,
                dynamics_cfg=env_data.get("dynamics_cfg") or {},
                default_model_kwargs=model_kwargs,
            ) or LLMDynamicsModel(**model_kwargs)

        self._init_idx = init_idx
        # The current state.
        self.state: Dict[str, Any] = {}
        # How many steps have been taken this episode.
        self.step_count: int = 0
        # One entry per step: the step number, action, new state, and reward.
        self.trajectory: List[Dict[str, Any]] = []
        # Earlier outcome scores this episode. Plugins may show them in prompts.
        self._outcome_resolution_history: List[Dict[str, Any]] = []
        # How many invalid actions have been sent in the current step (see the class docstring).
        # The errors and the failed action are kept, so the agent can be shown them.
        self._step_validation_failures: int = 0
        self.pending_validation_errors: List[str] | None = None
        self.pending_failed_action: Dict[str, Any] | None = None

    # ── Reset ──────────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        """Start a new episode, and return a copy of the first state.

        It also sets two attributes about the chosen starting state:
        - `init_index`: its index in the bank, or None if it was drawn from `init.yaml`.
        - `init_subtypes`: its subtype tags, or an empty list.

        Every per-episode record (history, logs, retry counters) is cleared.
        Then the plugin's `on_reset` runs.

        Raises ValueError if no first state is available.
        """
        state = initialize_state(
            self.env_dir, self.persona_name, self.rng, self.state_cfg,
            init_idx=self._init_idx, state_init_dir=self.state_init_dir)
        if state is None:
            msg = self.domain.get("missing_initial_state_message")
            if not isinstance(msg, str) or not msg.strip():
                msg = (
                    f"No initial state available for persona {self.persona_name!r}. "
                    "Configure state initialization for this environment."
                )
            raise ValueError(msg)
        init_idx = state.pop("_init_index", None)
        self.init_index = init_idx
        self.init_subtypes = []
        if init_idx is not None:
            persona_subtypes = load_init_subtypes(
                self.env_dir, state_init_dir=self.state_init_dir
            ).get(self.persona_name, [])
            if isinstance(persona_subtypes, dict):
                self.init_subtypes = persona_subtypes.get(init_idx, [])
            elif init_idx < len(persona_subtypes):
                self.init_subtypes = persona_subtypes[init_idx]

        self.state = state
        self.step_count = 0
        self.trajectory = []
        self._outcome_resolution_history = []
        self._step_validation_failures = 0
        self.pending_validation_errors = None
        self.pending_failed_action = None
        self._plugin.on_reset(self)
        return deepcopy(self.state)

    # ── Step / Preview ─────────────────────────────────────────────

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply one action. Returns `(state, reward, done, info)`.

        - `state`: a copy of the new state.
        - `reward`: 0.0, except on the last step, where it is the episode's score.
        - `done`: True if the episode is over.
        - `info`: extra details, such as warnings and `phases` (one record per phase of the step).

        If the step fails part-way, everything is put back as it was,
        and the error is raised again.
        Two exceptions:
        - The dynamics model's token counts are not put back, because those tokens were really spent.
        - `InvalidActionError` puts nothing back. It happens before any state change,
          and its retry counter must be kept.
        """
        snap = self._runtime_snapshot()
        try:
            next_state, reward, done, info = self._execute_step(action, log_trajectory=True)
        except InvalidActionError:
            raise
        except BaseException:
            snap["dyn_snap"] = None  # keep the spent-token counts and the call log
            self._runtime_restore(snap)
            raise
        return deepcopy(next_state), reward, done, info

    def preview_step(
        self,
        action: Dict[str, Any],
        *,
        state_override: Dict[str, Any] | None = None,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Try a step, then undo all of its effects. Returns what `step` would return.

        Use it to see what an action would do, without really taking it.
        `state_override`, if given, is used as the current state for this preview only.
        An invalid action raises `InvalidActionError` straight away.

        Note: everything is put back afterwards, including the dynamics model's
        token counts. This is on purpose: tokens spent on a preview are not
        counted in the episode totals.
        """
        with self._preserve_runtime():
            if state_override is not None:
                self.state = deepcopy(state_override)
            next_state, reward, done, info = self._execute_step(action, log_trajectory=False)
            return deepcopy(next_state), reward, done, deepcopy(info)

    def _execute_step(
        self,
        action: Dict[str, Any],
        *,
        log_trajectory: bool,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Do the work of `step` and `preview_step`.

        `log_trajectory` is True for a real step, and False for a preview.

        Steps:
         1. Ask the plugin whether to skip this step. If so, count the step and stop.
         2. Check the action. If it is invalid, see the class docstring for what happens.
         3. Run the plugin's stage before dynamics. It may change the action.
         4. Run the dynamics model, and any code phases from `dynamics.yaml`.
         5. Run the plugin's stage after dynamics.
         6. Apply each factor's rules to the new state.
         7. Ask the plugin for outcome values, clean them, and add them to the state.
         8. Count the step, and run the plugin's end-of-step stage.
         9. Record what each phase did.
        10. Check whether the episode is over, and work out the reward.
        11. Collect the warnings, and return.
        """
        # Checking may rewrite the action, so work on a copy.
        action = deepcopy(action)
        old_state = deepcopy(self.state)

        # Step 1: maybe skip.
        # An action that is not a dict skips the plugin hook. The check below rejects it.
        skip_reason = (
            self._plugin.check_early_return(self, action)
            if isinstance(action, dict) else None
        )
        if skip_reason:
            self.step_count += 1
            done = (
                self.step_count >= self.episode_length
                or bool(self._plugin.is_terminal(self, self.state))
            )
            reward = self._log_step_and_reward(action, done, log_trajectory)
            return self.state, reward, done, {"warnings": [skip_reason]}

        # Step 2: check the action.
        validation = self._validate_action(action)
        if not validation.valid:
            # A preview never gets a second try.
            if not log_trajectory:
                raise InvalidActionError(validation.errors)
            # Second invalid action in this step: clear the retry records and raise.
            if self._step_validation_failures >= 1:
                self._step_validation_failures = 0
                self.pending_validation_errors = None
                self.pending_failed_action = None
                raise InvalidActionError(validation.errors)
            # First invalid action: remember it, and return without changing anything.
            self._step_validation_failures = 1
            self.pending_validation_errors = list(validation.errors)
            self.pending_failed_action = action
            return self.state, 0.0, False, {
                "valid_action": False,
                "errors": self.pending_validation_errors,
                "warnings": list(validation.warnings or []),
            }

        # The action is valid. Clear the retry records.
        self._step_validation_failures = 0
        self.pending_validation_errors = None
        self.pending_failed_action = None
        # The checker may have cleaned up the action. If so, use its cleaned-up version.
        if validation.coerced_action is not None:
            action.clear()
            action.update(validation.coerced_action)

        # Step 3: the plugin's stage before dynamics.
        ctx = StepContext(
            env=self,
            step=self.step_count + 1,
            old_state=old_state,
            action=action,
        )
        ctx = self._plugin.run_pre_transition(ctx)
        action = ctx.action

        # Step 4: dynamics, plus any code phases.
        transition, transition_state, phase_records, ctx = self._run_transition_phases(action, ctx)
        ctx.transition = transition
        ctx.proposed_state = self.state

        # Step 5: the plugin's stage after dynamics.
        handed_over = ctx.proposed_state
        ctx = self._plugin.run_post_transition(ctx)
        # A hook may edit `ctx.proposed_state` in place or assign a new dict; honor both.
        if ctx.proposed_state is not handed_over and isinstance(ctx.proposed_state, dict):
            self.state = ctx.proposed_state

        # Step 6: each factor's rules.
        self.state = self._plugin.finalize_transition_state(
            self, old_state, self.state,
        )

        # Step 7: outcomes.
        # This runs after the factor rules, so outcomes are based on the corrected values.
        outcomes = self._plugin.resolve_outcomes(
            self.state, action, self.step_count + 1, self.rng,
            resolution_history=list(self._outcome_resolution_history),
            rarity_label=transition.rarity_label,
            episode_length=self.episode_length,
        )
        outcomes = self._sanitize_outcomes(outcomes, ctx.warnings)
        # Add each numeric outcome to the history, so later steps can see earlier scores.
        step_label = self.step_count + 1
        for factor, score in outcomes.items():
            try:
                s = float(score)
            except (TypeError, ValueError):
                continue
            self._outcome_resolution_history.append({
                "step": step_label,
                "outcome_factor": factor,
                "score": s,
            })
        self.state.update(outcomes)

        # Step 8: count the step, then the plugin's end-of-step stage.
        self.step_count += 1
        ctx.final_state = self.state
        self._plugin.run_post_step(ctx)

        # Step 9: one record per phase, plus a last "finalize" record for everything
        # that changed after the phases (rules and outcomes). Returned in `info["phases"]`.
        phase_records.append(_phase_record("finalize", "engine", transition_state, deepcopy(self.state)))

        # Step 10: is the episode over? Then work out the reward.
        done = (
            self.step_count >= self.episode_length
            or bool(self._plugin.is_terminal(self, self.state))
        )
        reward = self._log_step_and_reward(action, done, log_trajectory)

        # Step 11: collect warnings from the check, the dynamics model, and the plugin.
        # A dynamics or plugin warning that is already in the list is not added again.
        dynamics_meta = (
            transition.dynamics_meta
            if isinstance(transition.dynamics_meta, dict)
            else {}
        )
        if self._plugin.dynamics_engine_computes_changed_factors():
            dynamics_meta["changed_factors"] = sorted(
                key
                for key in set(old_state) | set(self.state)
                if old_state.get(key) != self.state.get(key)
            )
        warnings = list(validation.warnings or [])
        for item in dynamics_meta.get("warnings") or []:
            if str(item) not in warnings:
                warnings.append(str(item))
        for item in ctx.warnings or []:
            if str(item) not in warnings:
                warnings.append(str(item))
        return self.state, reward, done, {
            "valid_action": True,
            "warnings": warnings,
            "dynamics_meta": deepcopy(dynamics_meta),
            "phases": phase_records,
        }

    def _log_step_and_reward(
        self, action: Dict[str, Any], done: bool, log_trajectory: bool,
    ) -> float:
        """Add the new state to the trajectory, then return the reward.

        The reward is 0.0 unless `done` is True. Then it is the episode's score.

        - A real step adds the state to the trajectory first.
          So the trajectory already ends with the last state when scoring.
        - A preview does not add anything. So scoring adds the last state itself.
        (See `include_terminal` in `runtime/utility.py`.)
        """
        entry: Dict[str, Any] | None = None
        if log_trajectory:
            entry = {
                "step": self.step_count, "action": action,
                "state": deepcopy(self.state), "reward": 0.0,
            }
            self.trajectory.append(entry)
        if not done:
            return 0.0
        reward = compute_reward(
            self.state, self.persona_cfg, self.shared_utility, self.state_cfg,
            trajectory=self.trajectory,
            include_terminal=not log_trajectory,
        )
        if entry is not None:
            entry["reward"] = reward
        return reward

    # Factor types that count as numbers. None means the factor has no type set.
    _NUMERIC_TYPES = (None, "continuous", "integer", "float", "number")

    def _sanitize_outcomes(
        self, outcomes: Any, warnings: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Clean the plugin's outcome values before they go into the state.

        For a numeric factor:
        - The number is moved inside the factor's `range`. The default range is 0 to 1.
          A range end of None means no limit on that side.
        - A value that is not a number, or is NaN or infinite, is dropped.
        Values for other factor types are kept as they are.

        Each change adds a line to `warnings`.
        Returns `{}` if `outcomes` is not a dict.
        """
        if not isinstance(outcomes, dict):
            return {}
        warnings = warnings if warnings is not None else []
        specs = {
            f["name"]: f for f in self.state_cfg.get("factors", []) or []
            if isinstance(f, dict) and f.get("name")
        }
        clean: Dict[str, Any] = {}
        for factor, value in outcomes.items():
            spec = specs.get(factor) or {}
            if spec.get("type") not in self._NUMERIC_TYPES:
                clean[factor] = value
                continue
            number = (
                float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
                else math.nan
            )
            if not math.isfinite(number):
                warnings.append(f"outcome_rejected_non_numeric:{factor}={value!r}")
                continue
            lo, hi = (spec.get("range") or (0.0, 1.0))[:2]
            lo = -math.inf if lo is None else float(lo)
            hi = math.inf if hi is None else float(hi)
            clean[factor] = min(max(number, lo), hi)
            if clean[factor] != number:
                warnings.append(f"outcome_clamped:{factor}:{number:g}->{clean[factor]:g}")
        return clean

    def _merged_action_validation_context(self) -> Dict[str, Any]:
        """Return the settings used to check actions.

        It combines the domain's `action_validation_context` with the plugin's settings.
        Where both set the same key, the plugin's value wins.
        """
        merged: Dict[str, Any] = {}
        base = self.domain.get("action_validation_context")
        if isinstance(base, dict):
            merged.update(base)
        merged.update(self._plugin.action_validation_context(self))
        return merged

    def _validate_action(self, action: Dict[str, Any]):
        """Check `action` for the next step (step number `step_count + 1`), and return the result."""
        return validate_action(
            action, self.action_cfg, self.state,
            self.step_count + 1, self.domain,
            validation_context=self._merged_action_validation_context(),
        )

    def _run_transition_phase(self, action: Dict[str, Any]) -> TransitionResult:
        """Run the dynamics model once ("llm"), or keep the state ("noop"), and save the new state.

        Factors marked `dynamics: outcome_resolver` may only be set by the plugin.
        If the dynamics model changes them, their old values are put back.
        """
        _outcome_names = {
            f["name"] for f in self.state_cfg.get("factors", [])
            if f.get("dynamics") == "outcome_resolver"
        }
        _old_outcome_vals = {k: self.state[k] for k in _outcome_names if k in self.state}

        if self.dynamics_mode == "noop":
            # Keep the state as it is: for checks that should not call a model.
            transition = TransitionResult(next_state=dict(self.state), dynamics_meta={"warnings": ["noop_dynamics"]})
        elif self.dynamics_mode == "llm" and self.dynamics is not None:
            result = self.dynamics.compute_transition(
                self.state, action, self.step_count + 1, self.domain.get("step_labels"),
            )
            # The model can change existing factors but cannot add new ones.
            next_state = dict(self.state)
            next_state.update({k: v for k, v in result.get("next_state", {}).items() if k in next_state})
            transition = TransitionResult(
                next_state=next_state,
                rarity_label=result.get("rarity_label"),
                dynamics_meta=result.get("dynamics_meta"),
            )
        else:
            raise RuntimeError(f"Unsupported dynamics_mode={self.dynamics_mode!r}.")
        self.state = transition.next_state

        # Restore outcome factors that dynamics is not allowed to modify.
        for k, v in _old_outcome_vals.items():
            self.state[k] = v

        return transition

    def _run_transition_phases(
        self,
        action: Dict[str, Any],
        ctx: StepContext,
    ) -> tuple[TransitionResult, Dict[str, Any], list[Dict[str, Any]], StepContext]:
        """Run every phase of the step, and keep a record of each one (see `_phase_record`).

        A phase is one stage of a step, listed in `dynamics.yaml`. Its type says what runs:
        - "llm": the dynamics model.
        - "code" or "derived": a plugin method (see `run_declared_phase`).
        - "noop": nothing.
        Any other type raises RuntimeError.

        If `dynamics.yaml` lists no phases, the dynamics model runs once.

        Returns `(transition, state, records, ctx)`:
        - `transition`: the result of the last dynamics call.
          If no phase called dynamics, its `next_state` is the state before the phases.
        - `state`: a copy of the state after every phase.
        - `records`: one record per phase.
        - `ctx`: the step's context, possibly changed by code phases.
        """
        phases = list(self.phases)
        # No phases listed: run the dynamics model once, and record it as one phase.
        if not phases:
            before = deepcopy(self.state)
            transition = self._run_transition_phase(action)
            after = deepcopy(self.state)
            return transition, after, [
                _phase_record("dynamics", "llm", before, after, deepcopy(transition.dynamics_meta)),
            ], ctx

        records: list[Dict[str, Any]] = []
        transition = TransitionResult(next_state=deepcopy(self.state))
        for phase in phases:
            before = deepcopy(self.state)
            raw_output: Any = None
            if phase.type.value == "llm":
                transition = self._run_transition_phase(action)
                ctx.transition = transition
                ctx.proposed_state = deepcopy(self.state)
                raw_output = deepcopy(transition.dynamics_meta)
            elif phase.type.value in {"code", "derived"}:
                # The plugin method works on `ctx.proposed_state`.
                # Whatever it leaves there becomes the new state.
                ctx.proposed_state = deepcopy(self.state)
                ctx = self._plugin.run_declared_phase(str(phase.hook), ctx)
                if ctx.proposed_state is not None:
                    self.state = deepcopy(ctx.proposed_state)
            elif phase.type.value == "noop":
                pass
            else:
                raise RuntimeError(
                    f"Unsupported declared phase type {phase.type.value!r}; "
                    "resolver phases still belong in plugin post-transition hooks."
                )
            after = deepcopy(self.state)
            records.append(_phase_record(phase.name, phase.owner.value, before, after, raw_output))
        return transition, deepcopy(self.state), records, ctx

    # ── Saving and restoring (for previews and failed steps) ─────────
    #
    # A "snapshot" is a saved copy of everything a step may change.
    # It is taken before a step, and put back after a preview or a failed step.

    # Attribute types that count as plain data, which a snapshot saves.
    _PLAIN_DATA_TYPES = (dict, list, set, frozenset, tuple, str, bytes, int, float, bool, type(None))

    @classmethod
    def _snapshot_plain_attrs(cls, obj: Any) -> Dict[str, Any]:
        """Return full copies of `obj`'s plain-data attributes.

        Functions, clients, and other objects are skipped.
        Why: they are set up once, not data that a step changes.
        Anything that cannot be copied is skipped too.
        """
        out: Dict[str, Any] = {}
        for k, v in vars(obj).items():
            if callable(v) or not isinstance(v, cls._PLAIN_DATA_TYPES):
                continue
            try:
                out[k] = deepcopy(v)
            except Exception:
                continue
        return out

    @classmethod
    def _restore_plain_attrs(cls, obj: Any, snap: Dict[str, Any], keys_before: set) -> None:
        """Put back the attributes saved by `_snapshot_plain_attrs`.

        `keys_before` is the set of attribute names that existed when the snapshot was taken.
        Plain-data attributes that were added after the snapshot are deleted.
        """
        for k in [k for k, v in vars(obj).items()
                  if k not in keys_before and not callable(v)
                  and isinstance(v, cls._PLAIN_DATA_TYPES)]:
            delattr(obj, k)  # plain-data attributes first created after the snapshot
        for k, v in snap.items():
            setattr(obj, k, v)

    def _runtime_snapshot(self) -> Dict[str, Any]:
        """Save everything a step may change, so it can be put back.

        This covers:
        - the state and the step count,
        - the trajectory,
        - the random number generator,
        - the outcome history and the retry counters,
        - `env` attributes the plugin asked to save (see `runtime_attr_prefixes`),
        - the plugin's own plain-data attributes, and
        - the dynamics model's usage counters and call log.
        """
        dyn_snap = None
        if self.dynamics is not None:
            # Save every usage and retry counter (names starting with "total_"), and the call log.
            # Why: a preview must not add to the token, time, or retry totals reported for the episode.
            dyn_snap = {
                k: deepcopy(v) for k, v in vars(self.dynamics).items()
                if k.startswith("total_") or k in {"call_log", "_current_step"}
            }
        # `env` attributes the plugin asks us to save, chosen by the start of their names.
        post_prefixes = self._plugin.runtime_attr_prefixes()
        return {
            "state": deepcopy(self.state),
            "step_count": self.step_count,
            "trajectory": deepcopy(self.trajectory),
            "rng_state": self.rng.getstate(),
            "outcome_resolution_history": deepcopy(self._outcome_resolution_history),
            "validation_retry": (
                self._step_validation_failures,
                deepcopy(self.pending_validation_errors),
                deepcopy(self.pending_failed_action),
            ),
            "post_prefixes": post_prefixes,
            "post_attrs": {k: deepcopy(v) for k, v in self.__dict__.items()
                           if k.startswith(post_prefixes)},
            "dyn_snap": dyn_snap,
            # The plugin's own attributes, such as terminal scores it is holding.
            "plugin_attrs": self._snapshot_plain_attrs(self._plugin),
            "plugin_keys": set(vars(self._plugin)),
        }

    def _runtime_restore(self, snap: Dict[str, Any]) -> None:
        """Put back everything saved by `_runtime_snapshot`.

        `env` attributes matching the plugin's prefixes that were added after
        the snapshot are deleted.
        The dynamics model's counters are left alone when `snap["dyn_snap"]` is None.
        """
        self.state = snap["state"]
        self.step_count = snap["step_count"]
        self.trajectory = snap["trajectory"]
        self._outcome_resolution_history = snap["outcome_resolution_history"]
        self.rng.setstate(snap["rng_state"])
        (
            self._step_validation_failures,
            self.pending_validation_errors,
            self.pending_failed_action,
        ) = snap["validation_retry"]
        post_prefixes, post_attrs = snap["post_prefixes"], snap["post_attrs"]
        for k in [k for k in self.__dict__
                  if k.startswith(post_prefixes) and k not in post_attrs]:
            delattr(self, k)  # attributes first created after the snapshot
        for k, v in post_attrs.items():
            setattr(self, k, v)
        if self.dynamics is not None and snap["dyn_snap"] is not None:
            for k, v in snap["dyn_snap"].items():
                setattr(self.dynamics, k, v)
        self._restore_plain_attrs(self._plugin, snap["plugin_attrs"], snap["plugin_keys"])

    @contextmanager
    def _preserve_runtime(self):
        """Take a snapshot, run the code inside the `with` block, then put the snapshot back.

        The snapshot is put back even if the block raises an error.
        """
        snap = self._runtime_snapshot()
        try:
            yield
        finally:
            self._runtime_restore(snap)


def _phase_record(
    name: str,
    owner: str,
    before: Dict[str, Any],
    after: Dict[str, Any],
    model_output: Any = None,
) -> Dict[str, Any]:
    """What one phase of a step did: who ran it, the state before and after, and, for an
    LLM phase, the model's parsed reply. Career Planning's held-out checks read a phase's
    before and after states; the calibration preflight checks each phase's writes."""
    record = {"name": name, "owner": owner, "before": before, "after": after}
    if model_output is not None:
        record["model_output"] = model_output
    return record

