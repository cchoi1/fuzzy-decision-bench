"""Lifecycle wiring for the YC-Bench validation environment."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from fuzzy_bench.runtime.plugin_base import EnvironmentPlugin

from .updates.observations import OBSERVATION_COMMANDS, observe
from .updates.state_normalization import apply as normalize_after_step
from .updates.state_normalization import reset as normalize_on_reset


class Plugin(EnvironmentPlugin):
    """Connect deterministic observations and normalization to ``MDPEnv``."""

    def on_reset(self, env: Any) -> None:
        normalize_on_reset(env)
        env.state.setdefault("agent_observations", [])

    def pre_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        scratchpad = env.state.get("scratchpad", "") or ""
        touched = False
        observations = []
        for command in action.get("commands") or []:
            if not isinstance(command, dict):
                continue
            name = command.get("name")
            if name == "scratchpad_write":
                scratchpad = str(command.get("content", ""))
                touched = True
            elif name == "scratchpad_append":
                content = str(command.get("content", ""))
                scratchpad = f"{scratchpad}\n{content}" if scratchpad else content
                touched = True
            elif name == "scratchpad_clear":
                scratchpad = ""
                touched = True
            elif name in OBSERVATION_COMMANDS:
                command_state = dict(env.state)
                command_state["scratchpad"] = scratchpad
                result = observe(command_state, command)
                observations.append({
                    "turn": env.step_count + 1,
                    "command": name,
                    "ok": not (isinstance(result, dict) and "error" in result),
                    "result": result,
                })

        return action, {
            "yc_scratchpad_touched": touched,
            "yc_scratchpad": scratchpad,
            "yc_observations": observations,
        }

    def post_dynamics(
        self,
        env: Any,
        action: Dict[str, Any],
        transition: Any,
        context: Dict[str, Any],
    ) -> None:
        if context.get("yc_scratchpad_touched"):
            env.state["scratchpad"] = context.get("yc_scratchpad", "")
        observations = context.get("yc_observations") or []
        if observations:
            log = env.state.get("agent_observations")
            env.state["agent_observations"] = (
                (log if isinstance(log, list) else []) + observations
            )[-12:]

    def on_post_step(self, env: Any, action: Dict[str, Any], old_state: Dict[str, Any]) -> None:
        normalize_after_step(env, action, old_state)
        env.state.setdefault("agent_observations", [])
