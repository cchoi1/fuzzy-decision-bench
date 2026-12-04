"""Scripted reference (lower bound) for the NFL head-coach benchmark, run by fuzzy_bench.agents.ScriptedReferenceAgent.

Every season it spends nothing on free agents, trades or extensions, keeps every star and coordinator, uses balanced
schemes, tells the owner it is building trust, always tries to win, and drafts the best player available. The same
action is taken every season, so the policy ignores the state.
"""
from copy import deepcopy

ACTION = {
    "cap_budget": {
        "fa_push": "none",
        "extension_spend": 0,
        "trade_push": "none"
    },
    "offseason_settings": {
        "draft_strategy": "bpa",
        "fa_target_position": "auto",
        "set_offensive_scheme": "balanced",
        "set_defensive_scheme": "balanced",
        "set_posture": "build_trust",
        "set_tank_stance": "compete"
    },
    "trade_priorities": {
        "trade_target_positions": {
            "priorities": []
        }
    },
    "star_moves": [],
    "coordinator_moves": []
}


def act(state, env, step):
    """The same no-spend, compete-every-season action each season."""
    return deepcopy(ACTION)
