"""What the agent can do this step: blocked actions and the legal fallback action."""

from copy import deepcopy
from typing import Any, Dict

from ..updates.common import COURSEWORK_DEPARTMENTS, is_declared_major, major_departments
from ..updates.positions import engine_committed_action, reserved_program_commitments
from ..updates.quarters import DEFAULT_EPISODE_LENGTH, SUMMER_STEPS
from ..updates.ventures import startup_launched
from .academic import MIN_COURSEWORK_HRS_WEEK_ACADEMIC
from .activities import leave_allowed_activities


def agent_unavailable(
    env: Any,
    state: Dict[str, Any],
    step: int,
    *,
    take_leave_max_uses: int,
    study_abroad_max_uses: int,
) -> Dict[str, str]:
    """Params and structural actions blocked this step, with the reason.

    Mirrors the validation rules the action schema cannot express: the
    on-leave activity surface, once-per-episode leave/study-abroad, the
    leave lifecycle, the venture lifecycle, and final-step applications.
    """
    blocked: Dict[str, str] = {}
    on_leave = state.get("enrollment_status") == "on_leave"
    if on_leave:
        allowed = leave_allowed_activities(state)
        reason = (
            f"unavailable while on leave (allowed: {', '.join(sorted(allowed))}) "
            "unless you also return_from_leave this step"
        )
        for item in (getattr(env, "action_cfg", None) or {}).get("parameters") or []:
            if (
                isinstance(item, dict)
                and item.get("parameter_group") == "time_allocation"
                and item.get("name") not in allowed
            ):
                blocked[str(item.get("name"))] = reason
        blocked["take_leave"] = "already on leave"
    else:
        blocked["return_from_leave"] = "only available while on leave"
        if int(state.get("_leave_uses_count") or 0) >= take_leave_max_uses:
            blocked["take_leave"] = (
                f"leave already used (at most {take_leave_max_uses} per episode)"
            )
    if int(state.get("_study_abroad_uses_count") or 0) >= study_abroad_max_uses:
        blocked["study_abroad"] = (
            f"study abroad already used (at most {study_abroad_max_uses} per episode)"
        )
    elif on_leave:
        blocked["study_abroad"] = (
            "unavailable while on leave unless you also return_from_leave this step"
        )
    if startup_launched(state, step):
        blocked["launch_startup"] = (
            "a launched venture is still live; shut_down_startup first to relaunch later"
        )
    else:
        blocked["shut_down_startup"] = "no live venture to shut down"
        if step >= int(getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH) or DEFAULT_EPISODE_LENGTH):
            blocked["launch_startup"] = (
                "final step: no quarter remains to work a new venture"
            )
    if step >= int(getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH) or DEFAULT_EPISODE_LENGTH):
        # Job applications close a step earlier (recruiting window), so every
        # application is blocked: no later step remains to answer an offer.
        for name in ("apply_for_position", "apply_to_program"):
            blocked[name] = "final step: an offer needs a later step to be accepted"
    return blocked


# --- Fallback action ---------------------------------------------------------
# Legal emergency actions: coursework and existing commitments first.


def fallback_action(env: Any) -> dict[str, Any]:
    """Work existing commitments when feasible; otherwise resign explicitly."""
    if env is None:
        raise ValueError('Reset the environment before requesting a fallback action')
    action = {'time_allocation': {'sleep': 49}, 'structural_actions': []}
    step = env.step_count + 1
    if step not in SUMMER_STEPS and env.state.get('enrollment_status') == 'active':
        action['time_allocation']['coursework'] = fallback_coursework(
            env.state.get('major_type'))
    floor = deepcopy(action)
    definitions = {p['name']: p for p in env.action_cfg.get('parameters', [])}
    worked = []
    for position in env.state.get('active_positions', []):
        if step not in position.get('valid_steps', []) or position.get('outcome_factor'):
            continue
        kind = position.get('position_type', '')
        if kind == 'startup_founder':  # Founder work is optional; the venture stays live.
            continue
        committed = engine_committed_action(kind, env._plugin._pos_type_to_ta_key)
        name = committed.get('name')
        if not name:
            continue
        worked.append(position['position_id'])
        hours = max(1, int(position.get('committed_hours_per_week') or 1))
        fields = {k: v for k, v in committed.items() if k != 'name'}
        fields['hours'] = hours
        if name == 'research':
            fields['departments'] = ['interdisciplinary']
        if name == 'club_leadership':
            fields['type'] = 'other'
        _add_commitment(action["time_allocation"], name, definitions[name]["type"], fields)
    if env._validate_action(deepcopy(action)).valid:
        return action
    # When the commitments cannot be worked legally (e.g. leave or overbudget),
    # resign explicitly; never silently omit hours and pretend to complete them.
    floor['structural_actions'] = [{'name': 'drop_position', 'args': {'position_id': pid}}
                                   for pid in worked]
    if env._validate_action(deepcopy(floor)).valid:
        return floor
    # Programs (fellowship, residency, accelerator, selective program) reserve
    # their hours in the weekly budget; resign those active this quarter too.
    # Terminal placements and ventures never reserve hours, so they stay.
    programs = [pid for _, pid, _ in reserved_program_commitments(env.state, step)
                if pid not in worked]
    floor['structural_actions'] += [{'name': 'drop_position', 'args': {'position_id': pid}}
                                    for pid in programs]
    if programs and env._validate_action(deepcopy(floor)).valid:
        return floor
    raise ValueError('No valid fallback action for the current enrollment and commitments')


def fallback_coursework(major: Any) -> list[dict[str, Any]]:
    """Three 12-hour courses (the 36 hrs/wk minimum).

    With a declared major they are intermediate courses in the major's
    departments (``interdisciplinary`` for a major that accepts any
    department); otherwise interdisciplinary intro courses.
    """
    hours = MIN_COURSEWORK_HRS_WEEK_ACADEMIC // 3
    if not is_declared_major(major):
        return [{'department': 'interdisciplinary', 'level': 'intro', 'hours': hours}
                for _ in range(3)]
    allowed = major_departments(major)
    departments = [d for d in COURSEWORK_DEPARTMENTS if allowed is not None and d in allowed]
    departments = departments or ['interdisciplinary']
    return [{'department': departments[idx % len(departments)], 'level': 'intermediate',
             'hours': hours} for idx in range(3)]


def _add_commitment(
    allocation: dict[str, Any], name: str, shape: str, fields: dict[str, Any],
) -> None:
    """Combine commitments according to the action schema's allocation shape."""
    if shape == "integer":
        allocation[name] = allocation.get(name, 0) + fields["hours"]
    elif shape == "parameterized_list":
        allocation.setdefault(name, []).append(fields)
    elif name in allocation:
        allocation[name]["hours"] += fields["hours"]
        if name == "volunteering":
            allocation[name]["types"] = sorted(set(allocation[name]["types"] + fields["types"]))
    else:
        allocation[name] = fields
