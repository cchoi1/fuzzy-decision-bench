"""Agents: the players that choose an action at each step of an episode.

There are three agents:

- `LLMPolicyAgent` (in `llm_policy.py`)
    A language model picks each action.
    Every model in the evaluation plays through this agent.

- `ScriptedReferenceAgent` (in `scripted_reference.py`)
    Runs a fixed, hand-written policy. It makes no LLM calls.
    This is the lower-bound score for an environment.
    Each environment writes its policy in
    `environments/<env>/scripted_reference.py`.

- `ActionReplayAgent` (in `action_replay.py`)
    Plays back a list of actions that you give it.
    Used to export upper-bound runs, to step through an episode by hand, and in tests.

Other parts of this folder:

- `prompts/` builds the prompt that the LLM agent sees.
  `prompts/llm_policy_system.md` is the template for the system prompt.
"""

from fuzzy_bench.agents.base import Agent
from fuzzy_bench.agents.action_replay import ActionReplayAgent
from fuzzy_bench.agents.llm_policy import LLMPolicyAgent
from fuzzy_bench.agents.scripted_reference import ScriptedReferenceAgent

__all__ = ["Agent", "ActionReplayAgent", "LLMPolicyAgent", "ScriptedReferenceAgent"]
