"""The quarter calendar: seasons, fixed step windows, and recruiting cycles.

Step 1 is freshman fall; steps cycle fall, winter, spring, summer. The engine
labels each application's timing from engine-known fields; the dynamics model
judges what a late or off-cycle application means for the decision.
"""

from __future__ import annotations

from typing import Any, Dict

from .common import norm, subtype_lane


# Fall Y1 through Spring Y4 is 15 steps. Summers are 4, 8, and 12.
DEFAULT_EPISODE_LENGTH = 15
SUMMER_STEPS = frozenset({4, 8, 12})
SUMMER_STEP_MODULO = 0
# Fall quarters. MD, JD, and PhD/master's applications open only at the last
# of these before the episode ends (final_school_application_step).
FALL_APPLICATION_STEPS = frozenset({1, 5, 9, 13})


def final_school_application_step(episode_length: int | None = DEFAULT_EPISODE_LENGTH) -> int:
    """The one step open to MD, JD, and PhD/master's applications.

    It is the last fall application step before the final step, so an admit
    can still arrive and be answered: senior fall (step 13) in a 15-step
    episode. Coterm has its own window.
    """
    try:
        horizon = int(episode_length) if episode_length is not None else DEFAULT_EPISODE_LENGTH
    except (TypeError, ValueError):
        horizon = DEFAULT_EPISODE_LENGTH
    eligible = [s for s in FALL_APPLICATION_STEPS if s < horizon]
    return max(eligible) if eligible else min(FALL_APPLICATION_STEPS)


def next_summer_step(first_allowed_step: int, episode_length: int) -> int | None:
    for step in range(first_allowed_step, episode_length + 1):
        if step % 4 == SUMMER_STEP_MODULO:
            return step
    return None


def school_admit_expires_at_step(
    current_step: int,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> int:
    """Spring of the academic year in which a school admit can be answered.

    The admit is issued at ``current_step`` and first appears at
    ``current_step + 1``. It stays open through that year's spring quarter
    (steps 3, 7, 11, or 15) and is removed at the end of that spring.
    A response step that falls in summer, after that year's spring, expires
    on the summer step instead of rolling into the next year.
    """
    try:
        horizon = int(episode_length)
    except (TypeError, ValueError):
        horizon = DEFAULT_EPISODE_LENGTH
    if horizon < 1:
        horizon = DEFAULT_EPISODE_LENGTH
    response_step = current_step + 1
    if response_step < 1:
        response_step = 1
    if response_step > horizon:
        return horizon
    spring = ((response_step - 1) // 4) * 4 + 3
    if spring > horizon:
        spring = horizon
    if spring < response_step:
        return response_step
    return spring


# --- Recruiting calendars ----------------------------------------------------
# Whether an application arrives on cycle, late, or off cycle.

ON_CYCLE = "on_cycle"
LATE = "late"
OFF_CYCLE = "off_cycle"
# Paths whose summer-internship recruiting starts the summer before and is
# largely done by fall.
EARLY_RECRUITING_LANES = frozenset({"finance", "consulting"})
PART_TIME_SCHEDULES = frozenset({"academic_year_part_time"})
SEASONAL_PROGRAM_TYPES = frozenset({"fellowship", "selective_program"})
FULL_TIME_ON_CYCLE_STEPS = frozenset({12, 13})


def season(step: int) -> str:
    return {1: "fall", 2: "winter", 3: "spring", 0: "summer"}[int(step) % 4]


def cycle_timing(name: str, args: Dict[str, Any], step: int) -> str | None:
    """Timing label for an application, or ``None`` when timing does not matter (rolling roles)."""
    args = args or {}
    when = season(step)
    if name == "apply_for_position":
        position_type = norm(args.get("position_type"))
        if position_type == "job":
            return ON_CYCLE if int(step) in FULL_TIME_ON_CYCLE_STEPS else LATE
        if position_type == "internship":
            if norm(args.get("internship_schedule")) in PART_TIME_SCHEDULES:
                return None
            early = subtype_lane(args.get("subtype")) in EARLY_RECRUITING_LANES
            if when == "fall":
                return ON_CYCLE
            if when == "winter":
                return LATE if early else ON_CYCLE
            if when == "spring":
                return LATE
            return ON_CYCLE if early else OFF_CYCLE
        return None
    if name == "apply_to_program" and norm(args.get("type")) in SEASONAL_PROGRAM_TYPES:
        return ON_CYCLE if when in ("fall", "winter") else LATE
    return None


def annotate_cycle_timing(requests: Dict[str, Any], step: int) -> None:
    for item in requests.get("applications") or []:
        label = cycle_timing(str(item.get("name") or ""), item.get("args") or {}, step)
        if label:
            item["cycle_timing"] = label
