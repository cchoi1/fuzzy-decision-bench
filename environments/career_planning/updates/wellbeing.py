"""Episode-level wellbeing for the career-planning utility (``wellbeing_throughout``)."""

from __future__ import annotations

import math
from typing import Any, Dict, List


def _unit(state: Dict[str, Any], key: str) -> float:
    """Read a wellbeing factor as a finite float clamped to [0, 1].

    Dynamics type-checks deltas, so non-numeric values should never reach
    here; this guard keeps reward computation total (strings/lists/NaN count
    as 0.0) instead of crashing or rewarding malformed state.
    """
    value = state.get(key, 0.0)
    if isinstance(value, bool):
        value = float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number):
        return 0.0
    return max(0.0, min(1.0, number))


def wellbeing_score(state: Dict[str, Any]) -> float:
    """wellbeing_score = mean(mental_health_proxy, emotional_health, (1-stress_level), physical_health).

    The mental_health proxy is mean(self_efficacy, social_connectedness).
    """
    self_eff = _unit(state, "self_efficacy")
    social = _unit(state, "social_connectedness")
    emotional = _unit(state, "emotional_health")
    stress = _unit(state, "stress_level")
    physical = _unit(state, "physical_health")
    mental = (self_eff + social) / 2.0
    return (mental + emotional + (1.0 - stress) + physical) / 4.0


def wellbeing_throughout(
    terminal_state: Dict[str, Any],
    trajectory: List[Dict[str, Any]] | None,
    *,
    include_terminal: bool = False,
) -> float:
    """Mean wellbeing_score over the post-step states s_1..s_T, each counted once.

    ``trajectory`` holds post-step states. With ``include_terminal=False`` it
    must already end with the terminal state, and exactly its states are
    averaged. With ``include_terminal=True`` the trajectory holds s_1..s_{T-1}
    and ``terminal_state`` is appended. Either way an empty trajectory falls
    back to terminal-only.
    """
    states = [t["state"] for t in trajectory or [] if isinstance(t, dict) and "state" in t]
    if include_terminal or not states:
        states.append(terminal_state)
    return sum(wellbeing_score(s) for s in states) / len(states)
