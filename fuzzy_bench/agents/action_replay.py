"""Action-replay agent: plays back a fixed list of actions, one per step.

The actions come from a JSON file. The file can take one of two forms.

Form 1: a plain list of actions.

    [
        {"time_allocation": {"sleep": 56, "coursework(stem)": 25, ...}, "structural_actions": []},
        ...
    ]

Form 2: a dict with an "actions" key.
The other keys are notes for people. They are optional, but helpful.

    {
        "env": "career_planning",
        "persona": "entrepreneurial_builder",
        "description": "Hand-crafted baseline: heavy startup focus",
        "actions": [
            {"time_allocation": {...}, "structural_actions": [...]},
            ...
        ]
    }

How steps map to actions:

- Steps start at 1. Step 1 uses the first action, `actions[0]`.
- If the episode has more steps than the list has actions,
  the last action is used again for every remaining step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union


from fuzzy_bench.agents.base import Agent


class ActionReplayAgent(Agent):
    """Plays back a given list of actions exactly as written."""

    def __init__(self, actions: List[Dict[str, Any]]):
        if not actions:
            raise ValueError("ActionReplayAgent requires at least one action.")
        self._actions = actions

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "ActionReplayAgent":
        """Build the agent from a JSON file.

        The file may be a plain list of actions,
        or a dict that holds the list under an "actions" key.
        """
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            actions = data
        elif isinstance(data, dict):
            if "actions" not in data:
                raise ValueError(
                    f"JSON dict missing 'actions' key. Got keys: {list(data.keys())}"
                )
            actions = data["actions"]
        else:
            raise ValueError(f"Expected a list or dict, got {type(data)}")
        if not isinstance(actions, list) or not actions:
            raise ValueError("'actions' must be a non-empty list.")
        return cls(actions)

    @property
    def name(self) -> str:
        return f"action_replay({len(self._actions)} steps)"

    def select_action(self, state: Dict[str, Any], env: Any, step: int) -> Dict[str, Any]:
        """Return the action for this step.

        Steps start at 1.
        Once the list runs out, the last action is returned again.
        """
        idx = min(step - 1, len(self._actions) - 1)
        return self._actions[idx]
