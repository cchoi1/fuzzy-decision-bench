"""Startup lifecycle ownership: preparation, resolution, accepted launch effects,
and the engine-owned live-venture flag."""

from typing import Any, Dict

from .common import structural_args, structural_items
from .positions import active_positions_name
from .quarters import DEFAULT_EPISODE_LENGTH


def reset_venture_for_launch(state: Dict[str, Any], action: Dict[str, Any]) -> None:
    """Start a fresh venture when ``launch_startup`` fires.

    Present a clean venture to dynamics for either an initial launch or a
    relaunch. Resolution restores the previous factors if the attempt fails.
    """
    if not structural_args(action, "launch_startup"):
        return
    if "funding_stage" in state:
        state["funding_stage"] = "bootstrapped"
    if "mvp_status" in state:
        state["mvp_status"] = "none"
    if "product_market_fit" in state:
        state["product_market_fit"] = 0.0


def sync_startup_position(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
    state_cfg: Dict[str, Any] | None = None,
    *,
    launch_succeeded: bool,
) -> None:
    """Update the startup-founder active position from startup actions."""
    active_name = active_positions_name(state_cfg)
    structural = {
        item.get("name") for item in structural_items(action)
        if item.get("name") != "launch_startup" or launch_succeeded
    }
    # Engine-owned launch flag: the only record startup gates and reviews read.
    if "shut_down_startup" in structural:
        state["_startup_launched"] = False
    elif "launch_startup" in structural:
        state["_startup_launched"] = True
        history = state.get("_startup_launch_steps")
        state["_startup_launch_steps"] = [
            *(history if isinstance(history, list) else []), int(step),
        ]
    active_positions = state.get(active_name)
    if not isinstance(active_positions, list):
        active_positions = []
        state[active_name] = active_positions
    if not structural.intersection({"shut_down_startup", "launch_startup"}):
        return
    state[active_name] = [
        row for row in active_positions
        if not (isinstance(row, dict) and row.get("position_type") == "startup_founder")
    ]
    if "shut_down_startup" in structural:
        return
    valid_steps = list(range(step + 1, episode_length + 1))
    if valid_steps:
        state[active_name].append({
            "position_id": f"startup_founder_{step}",
            "position_type": "startup_founder",
            "accepted_at_step": step,
            "valid_steps": valid_steps,
        })


def enforce_venture_state(
    state: Dict[str, Any], old: Dict[str, Any], action: Dict[str, Any],
    *, launch_succeeded: bool,
) -> None:
    """Enforce declared lifecycle ownership, without judging venture quality."""
    if structural_args(action, "shut_down_startup"):
        state["funding_stage"] = "shut_down"
        return
    if not launch_succeeded:
        if state.get("funding_stage") == "shut_down":
            state["funding_stage"] = old.get("funding_stage", "bootstrapped")
        if state.get("_startup_launched"):
            stages = ["none", "prototype", "alpha", "shipped"]
            before, after = old.get("mvp_status"), state.get("mvp_status")
            if before in stages and after in stages and stages.index(after) < stages.index(before):
                state["mvp_status"] = before
        else:
            for key in ("mvp_status", "product_market_fit", "funding_stage"):
                if key in old:
                    state[key] = old[key]
    elif state.get("funding_stage") == "shut_down":
        state["funding_stage"] = "bootstrapped"


def resolve_venture_transition(
    state: Dict[str, Any],
    before: Dict[str, Any],
    action: Dict[str, Any],
    resolved: Dict[str, Any],
) -> bool:
    """Commit only a successful launch; failed attempts preserve the prior venture.

    The result controls both scores and founder-position materialization.
    """
    succeeded = _launch_succeeded(resolved)
    if structural_args(action, "launch_startup") and not succeeded:
        resolved["terminal_scores"] = _without_startup_scores(resolved)
        state.update(before)
    enforce_venture_state(state, before, action, launch_succeeded=succeeded)
    return succeeded


def _launch_succeeded(resolved: Dict[str, Any]) -> bool:
    return any(
        row.get("name") == "launch_startup" and row.get("outcome") in {"direct", "offered"}
        for row in resolved.get("evaluations", [])
    )


def fallback_score_requests(
    action: Dict[str, Any],
    resolved: Dict[str, Any],
    requests: Dict[str, Any],
) -> Dict[str, Any]:
    """Terminal-score requests the engine may fill by fallback.

    A launch that did not succeed (rejected or missing) has its startup score
    discarded by ``resolve_venture_transition``, so its launch request gets no
    fallback score (and no fallback warning).
    """
    if not structural_args(action, "launch_startup") or _launch_succeeded(resolved):
        return requests
    return dict(requests, terminal_scores=[
        row for row in requests.get("terminal_scores", [])
        if not (isinstance(row, dict) and row.get("trigger_kind") == "launch_startup")
    ])


def _without_startup_scores(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    return [
        row for row in payload.get("terminal_scores", [])
        if row.get("outcome_factor") != "startup_outcome"
    ]


def effective_launch_requests(
    payload: Dict[str, Any], requests: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """A rejected launch has no terminal-score obligation or terminal score.

    Keep original model output intact for trace inspection; filter working copies
    for both retry validation and final resolution.
    """
    launch_indices = {
        row.get("action_index") for row in requests.get("evaluations", [])
        if row.get("name") == "launch_startup"
    }
    rejected = any(
        row.get("action_index") in launch_indices and row.get("outcome") == "rejected"
        for row in payload.get("evaluations", [])
    )
    if not rejected:
        return payload, requests
    return (
        dict(payload, terminal_scores=_without_startup_scores(payload)),
        dict(requests, terminal_scores=[
            row for row in requests.get("terminal_scores", [])
            if row.get("trigger_kind") != "launch_startup"
        ]),
    )


# --- Live-venture flag -------------------------------------------------------


def _active_startup_founder_position(state: dict, step: int) -> bool:
    positions = state.get("active_positions")
    if not isinstance(positions, list):
        return False
    for pos in positions:
        if not isinstance(pos, dict):
            continue
        if str(pos.get("position_type") or "") != "startup_founder":
            continue
        valid_steps = pos.get("valid_steps")
        if not isinstance(valid_steps, list) or step in valid_steps:
            return True
    return False


def startup_launched(state: dict, step: int) -> bool:
    """True while a launched venture is live (launched and not shut down).

    Reads only engine-owned records: the ``_startup_launched`` flag that
    ``launch_startup`` sets and ``shut_down_startup`` clears, or a held
    ``startup_founder`` position (older states without the flag). Factors the
    dynamics model writes (``mvp_status``, ``funding_stage``,
    ``startup_outcome``) never decide it, so a gate decision reveals nothing
    about hidden startup outcomes.
    """
    flag = state.get("_startup_launched")
    if isinstance(flag, bool):
        return flag
    return _active_startup_founder_position(state, step)
