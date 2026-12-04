"""The progressive action menu: show action details only when the model asks.

Some environments have many actions, sorted into groups.
Listing every detail up front would make the prompt very long.
So, for these environments, the model first sees only the action names.
When it wants the exact fields for some actions, it asks for them by name.
This file finds those actions and writes out their details.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from fuzzy_bench.agents.prompts.action_catalog_prompt import render_grouped_action_catalog


def actions(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map each name the model can ask for to its config.

    The names are:
    - every action the agent is allowed to see, and
    - every group of the "parameter_set" kind.
    """
    indexed: dict[str, dict[str, Any]] = {}
    for group in config.get("groups") or []:
        if group.get("kind") == "parameter_set":
            indexed[group["name"]] = group
        for category in group.get("categories") or []:
            for action in category.get("actions") or []:
                if action.get("agent_visible", True):
                    indexed[action["name"]] = action
    return indexed


def catalog(
    config: dict[str, Any], names: list[str] | None = None,
) -> str:
    """Write out the details for the chosen actions.

    - If `names` is a list, only those actions are shown.
    - If `names` is None, every action the agent may see is shown.

    Hidden actions are never shown.
    """
    # Work on a copy, so the original config is not changed.
    selected = deepcopy(config)
    selected.pop("progressive_action_menu", None)
    for group in selected.get("groups") or []:
        # Empty out any "parameter_set" group that was not asked for.
        if (
            names is not None
            and group.get("kind") == "parameter_set"
            and group.get("name") not in names
        ):
            group["parameters"] = []
        # Keep only visible actions, and only the ones that were asked for.
        for category in group.get("categories") or []:
            category["actions"] = [
                action for action in category.get("actions") or []
                if action.get("agent_visible", True)
                and (names is None or action.get("name") in names)
            ]
    return render_grouped_action_catalog(selected)
