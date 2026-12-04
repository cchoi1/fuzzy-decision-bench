"""Scripted reference agent: runs an environment's hand-written policy.

This policy makes no LLM calls. Its score is the lower bound for the environment.

Each environment writes its policy in
`environments/<env>/scripted_reference.py`.
That file has one function:

    def act(state: dict, env, step: int) -> dict

The function gets the state the agent is allowed to see.
It returns the action for that step.

This class finds and loads that file for whichever environment is running.
So every environment's lower bound runs the same way: `--agent scripted_reference`.
"""
from __future__ import annotations

from fuzzy_bench.runtime.loader import import_env_module
from typing import Any, Dict

from fuzzy_bench.agents.base import Agent


class ScriptedReferenceAgent(Agent):
    """At every step, calls `act` from the running environment's `scripted_reference.py`."""

    def __init__(self) -> None:
        self._policy = None
        self._env_name = None

    @property
    def name(self) -> str:
        return "scripted_reference"

    def _load(self, env: Any) -> Any:
        """Import the environment's policy file.

        The file is imported once and then reused.
        It is imported again only if the environment changes.
        """
        env_name = env.env_name
        if self._policy is None or self._env_name != env_name:
            try:
                self._policy = import_env_module(env_name, "scripted_reference")
            except ModuleNotFoundError as exc:
                raise SystemExit(f"{env_name} has no scripted_reference.py") from exc
            self._env_name = env_name
        return self._policy

    def select_action(self, state: Dict[str, Any], env: Any, step: int) -> Dict[str, Any]:
        return self._load(env).act(state, env, step)
